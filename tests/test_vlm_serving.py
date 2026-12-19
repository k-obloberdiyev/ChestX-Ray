"""Model server and its client: same answers as running the model here, and no half answer passed off as whole."""
import importlib.util
import json
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from PIL import Image

pytest.importorskip("transformers")

from cxr.vlm.chat import build_chat_messages
from cxr.vlm.infer import load_vlm
from cxr.vlm.serving import LocalVLM, RemoteVLM, VLMUnavailable, create_app, decode_messages, encode_messages

ROOT = Path(__file__).resolve().parent.parent
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
TIMEOUTS = {"connect_timeout": 2, "read_timeout": 30}


def messages(question="Is the heart enlarged?", name="synthetic_0.png"):
    image = Image.open(ROOT / "tests" / "fixtures" / name)
    return build_chat_messages([{"role": "user", "text": question}], [("X-ray:", image)], "Be brief.", 2)


@pytest.fixture(scope="module")
def local():
    model, processor = load_vlm(TINY, dtype="float32", device="cpu")
    return LocalVLM(model, processor, TINY)


def serve(app):
    """Run an app on a free port in a thread; returns (url, stop)."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)

    def stop():
        server.should_exit = True
        thread.join(timeout=10)

    return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", stop


@pytest.fixture(scope="module")
def remote(local):
    url, stop = serve(create_app(local))
    yield RemoteVLM(url, **TIMEOUTS)
    stop()


def test_messages_survive_the_trip_and_carry_only_pixels():
    image = Image.open(ROOT / "tests" / "fixtures" / "synthetic_0.png").convert("RGB")
    image.info["patient"] = "Karimov"  # metadata a file can carry along
    sent = encode_messages([{"role": "user", "content": [{"type": "image", "image": image},
                                                         {"type": "text", "text": "Hi"}]}])
    back = decode_messages(json.loads(json.dumps(sent)))[0]["content"]
    assert back[1] == {"type": "text", "text": "Hi"}
    assert back[0]["image"].tobytes() == image.tobytes()
    assert "patient" not in back[0]["image"].info


def test_remote_gives_the_same_answer_as_local(local, remote):
    assert remote.info()["model"] == TINY
    here = "".join(local.stream(messages(), 12))
    assert here and "".join(remote.stream(messages(), 12)) == here


def test_remote_gives_the_same_yes_probability_as_local(local, remote):
    here = local.yes_probability(messages(), ["Yes", "yes"], ["No", "no"])
    assert 0 <= here <= 1 and remote.yes_probability(messages(), ["Yes", "yes"], ["No", "no"]) == here


@pytest.mark.parametrize("reply", [httpx.Response(404), httpx.Response(500), httpx.Response(200, text="?"),
                                   httpx.Response(200, json={})])
def test_failed_yes_probability_is_reported(reply):
    """404: a model server older than this feature."""
    vlm = RemoteVLM("http://gpu", **TIMEOUTS, transport=httpx.MockTransport(lambda request: reply))
    with pytest.raises(VLMUnavailable):
        vlm.yes_probability(messages(), ["Yes"], ["No"])


def test_server_that_is_off_is_reported():
    vlm = RemoteVLM("http://127.0.0.1:9", **TIMEOUTS)
    with pytest.raises(VLMUnavailable):
        vlm.info()
    with pytest.raises(VLMUnavailable):
        next(vlm.stream(messages(), 4))


class FakeVLM:
    """A model that yields fixed pieces, then optionally fails, and records being stopped."""

    def __init__(self, pieces, error=None, delay=0.0):
        self.pieces, self.error, self.delay, self.closed = pieces, error, delay, threading.Event()

    def info(self):
        return {"model": "fake", "adapter": None}

    def stream(self, messages, max_new_tokens, thinking=(), use_adapter=False):
        try:
            for piece in self.pieces:
                time.sleep(self.delay)
                yield piece
            if self.error:
                raise self.error
        finally:
            self.closed.set()


def test_failure_on_the_server_reaches_the_caller():
    url, stop = serve(create_app(FakeVLM(["The lungs "], RuntimeError("out of memory"))))
    stream = RemoteVLM(url, **TIMEOUTS).stream(messages(), 4)
    assert next(stream) == "The lungs "
    with pytest.raises(RuntimeError, match="out of memory"):
        next(stream)
    stop()


def test_connection_lost_mid_answer_is_an_error_not_a_short_answer():
    """The stream must end with "done": without it the text may be cut off before a "but ..."."""
    def handler(request):
        return httpx.Response(200, text=json.dumps({"text": "No effusion"}) + "\n")

    vlm = RemoteVLM("http://gpu", **TIMEOUTS, transport=httpx.MockTransport(handler))
    with pytest.raises(VLMUnavailable, match="before the answer was complete"):
        list(vlm.stream(messages(), 4))


def test_closing_the_client_stops_the_model():
    fake = FakeVLM(["word "] * 1000, delay=0.02)
    url, stop = serve(create_app(fake))
    stream = RemoteVLM(url, **TIMEOUTS).stream(messages(), 4)
    next(stream)
    stream.close()
    assert fake.closed.wait(5)
    stop()


def test_adapter_is_used_only_when_asked(local):
    """The LoRA adapter was trained to write reports, so chat must run on the base model."""
    import contextlib

    state = []

    class Adapted:
        def __getattr__(self, name):
            return getattr(local.model, name)

        def __call__(self, **inputs):
            return local.model(**inputs)

        @contextlib.contextmanager
        def disable_adapter(self):
            state.append("off")
            yield
            state.append("on")

    vlm = LocalVLM(Adapted(), local.processor, TINY, adapter="lora")
    list(vlm.stream(messages(), 2))
    assert state == ["off", "on"]
    list(vlm.stream(messages(), 2, use_adapter=True))
    assert state == ["off", "on"]
    vlm.yes_probability(messages(), ["Yes"], ["No"])  # the cut-offs were fitted on the base model
    assert state == ["off", "on"] * 2


def test_serve_script_debug_and_local_only(monkeypatch):
    spec = importlib.util.spec_from_file_location("serve_vlm", ROOT / "scripts" / "serve_vlm.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    started = {}
    monkeypatch.setattr(script.uvicorn, "run", lambda app, host, port: started.update(app=app, host=host, port=port))
    monkeypatch.setattr("sys.argv", ["serve_vlm.py", "--debug"])
    script.main()
    assert started["host"] == "127.0.0.1"  # reached through an SSH tunnel, never public
