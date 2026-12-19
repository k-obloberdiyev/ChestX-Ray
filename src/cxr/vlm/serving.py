"""Run the VLM here or on another machine, behind one interface.

LocalVLM holds the model. create_app() puts it behind a small HTTP server for the GPU machine, and
RemoteVLM talks to that server. Both have info(), stream() and yes_probability(), so the web app does not
care which it has.

The server's reply is one JSON object per line: {"text": piece}, then {"done": true} or {"error": why}.
The last line matters: an answer cut off by a lost connection can read as a complete one ("No effusion"
without the "but ..."), so an answer without "done" is an error.
"""
import base64
import contextlib
import io
import json
import threading
from collections.abc import Iterator, Sequence

import httpx
from fastapi import FastAPI
from fastapi.concurrency import iterate_in_threadpool
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel

from cxr.vlm.chat import stream_chat, yes_probability


class VLMUnavailable(RuntimeError):
    """The model server cannot be reached, or the connection was lost mid-answer."""


def _map_images(messages: list[dict], change) -> list[dict]:
    return [{**m, "content": [{**p, "image": change(p["image"])} if p["type"] == "image" else p
                              for p in m["content"]]} for m in messages]


def _to_base64(image: Image.Image) -> str:
    image = image.convert("RGB")
    image.info = {}  # pixels only: no EXIF or other metadata from the original file
    buf = io.BytesIO()
    image.save(buf, format="PNG")  # lossless, so the remote model sees exactly what a local one would
    return base64.b64encode(buf.getvalue()).decode()


def encode_messages(messages: list[dict]) -> list[dict]:
    """Chat messages with PIL images -> JSON-ready messages."""
    return _map_images(messages, _to_base64)


def decode_messages(messages: list[dict]) -> list[dict]:
    return _map_images(messages, lambda b64: Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


class LocalVLM:
    def __init__(self, model, processor, model_id: str, adapter: str | None = None):
        self.model, self.processor, self.model_id, self.adapter = model, processor, model_id, adapter
        self._lock = threading.Lock()  # one answer at a time: there is one model in memory

    def info(self) -> dict:
        return {"model": self.model_id, "adapter": self.adapter}

    def _adapter(self, use: bool):
        return self.model.disable_adapter() if self.adapter and not use else contextlib.nullcontext()

    def stream(self, messages: list[dict], max_new_tokens: int, thinking: Sequence[Sequence[str]] = (),
               use_adapter: bool = False) -> Iterator[str]:
        """use_adapter: the LoRA adapter only learned to write reports, so chat leaves it off."""
        with self._lock, self._adapter(use_adapter), contextlib.closing(
                stream_chat(self.model, self.processor, messages, max_new_tokens, thinking=thinking)) as pieces:
            yield from pieces

    def yes_probability(self, messages: list[dict], yes_words: Sequence[str], no_words: Sequence[str]) -> float:
        with self._lock, self._adapter(False):
            return yes_probability(self.model, self.processor, messages, yes_words, no_words)


class RemoteVLM:
    def __init__(self, url: str, connect_timeout: float, read_timeout: float,
                 transport: httpx.BaseTransport | None = None):
        # read_timeout is the longest silence allowed, not the length of the whole answer.
        # trust_env=False: X-rays must not take a detour through a proxy set in the environment.
        self.client = httpx.Client(base_url=url, timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
                                   transport=transport, trust_env=False)
        self.connect_timeout = connect_timeout

    def info(self) -> dict:
        try:
            return self.client.get("/health", timeout=self.connect_timeout).raise_for_status().json()
        except (httpx.HTTPError, ValueError) as e:
            raise VLMUnavailable(f"model server not reachable ({type(e).__name__})") from e

    def stream(self, messages: list[dict], max_new_tokens: int, thinking: Sequence[Sequence[str]] = (),
               use_adapter: bool = False) -> Iterator[str]:
        body = {"messages": encode_messages(messages), "max_new_tokens": max_new_tokens,
                "thinking": [list(pair) for pair in thinking], "use_adapter": use_adapter}
        try:
            with self.client.stream("POST", "/generate", json=body) as res:
                res.raise_for_status()
                for line in res.iter_lines():
                    event = json.loads(line)
                    if "error" in event:
                        raise RuntimeError(event["error"])
                    if event.get("done"):
                        return
                    yield event["text"]
        except (httpx.HTTPError, json.JSONDecodeError) as e:
            raise VLMUnavailable(f"model server failed ({type(e).__name__})") from e
        raise VLMUnavailable("the connection ended before the answer was complete")

    def yes_probability(self, messages: list[dict], yes_words: Sequence[str], no_words: Sequence[str]) -> float:
        body = {"messages": encode_messages(messages), "yes_words": list(yes_words), "no_words": list(no_words)}
        try:
            return float(self.client.post("/yes-probability", json=body).raise_for_status().json()["p_yes"])
        except (httpx.HTTPError, ValueError, KeyError) as e:
            raise VLMUnavailable(f"model server failed ({type(e).__name__})") from e


class GenerateRequest(BaseModel):
    messages: list[dict]
    max_new_tokens: int
    thinking: list[list[str]] = []
    use_adapter: bool = False


class YesNoRequest(BaseModel):
    messages: list[dict]
    yes_words: list[str]
    no_words: list[str]


def create_app(vlm) -> FastAPI:
    """The server for the GPU machine. No login: it must only listen on localhost, behind an SSH tunnel."""
    app = FastAPI(title="AvicennaX model server")

    @app.get("/health")
    def health() -> dict:
        return vlm.info()

    @app.post("/generate")
    def generate(req: GenerateRequest) -> StreamingResponse:
        pieces = vlm.stream(decode_messages(req.messages), req.max_new_tokens, req.thinking, req.use_adapter)

        def lines() -> Iterator[str]:
            try:
                for piece in pieces:
                    yield json.dumps({"text": piece}) + "\n"
                yield json.dumps({"done": True}) + "\n"
            except Exception as e:  # noqa: BLE001 -- the 200 status is already sent, so report it in the stream
                yield json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n"

        return StreamingResponse(closing_stream(lines(), pieces), media_type="application/x-ndjson")

    @app.post("/yes-probability")
    def yes_no(req: YesNoRequest) -> dict:
        return {"p_yes": vlm.yes_probability(decode_messages(req.messages), req.yes_words, req.no_words)}

    return app


async def closing_stream(lines: Iterator[str], *sources: Iterator):
    """Send a blocking generator as a response, and close it when the reader goes away.

    Without this the model would keep generating an answer nobody is waiting for.
    """
    try:
        async for line in iterate_in_threadpool(lines):
            yield line
    finally:
        for source in (lines, *sources):
            source.close()
