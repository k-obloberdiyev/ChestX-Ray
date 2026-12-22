"""Does the web app work with the real model? Upload, draft report and X-ray chat, end to end, on a GPU.

    python scripts/app_gpu_check.py --data-root <IU X-ray folder> --out <dir> [--mode local|remote|both] [--n 5]
    ... --studies <demo studies>                           # also the CT/MRI pages: upload, detector, study chat
    python scripts/app_gpu_check.py --debug --out <dir>    # tiny random model on the CPU, test fixtures

The app runs in this process under FastAPI's TestClient, startup included, so the model loads exactly as it does
under uvicorn. It gets a throwaway database and upload folder, and logs in as the seeded admin.
  local:  the model in this process (AVICENNA_VLM=1).
  remote: scripts/serve_vlm.py in a subprocess on 127.0.0.1, the app pointed at it with AVICENNA_VLM_URL: the
          setup of the demo, where the GPU is another machine reached through an SSH tunnel.
Per X-ray: two uploads (prior, then current), a draft without and with the prior, and the ready-made chat
questions of configs/app_gpu_check.yaml in every language. Public IU X-ray images only, never MIMIC.
Writes results.json (every call, answer texts included) and summary.md.
"""
import argparse
import gc
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "src"):  # backend/ and cxr/, also without PYTHONPATH
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import httpx
import pandas as pd

from cxr.data.build import iu_xray_studies, pick_frontal
from cxr.vlm.infer import load_config

FIXTURES = ROOT / "tests" / "fixtures"
ADMIN_EMAIL = "admin@avicennaai.uz"  # seeded by backend/init_db.py


# ---------------------------------------------------------------- what to send

def iu_cases(root: Path, n: int, split: str, seed: int, with_prior_report: bool) -> list[dict]:
    """n (current, prior) pairs of frontal IU X-rays from different studies. IU X-ray has no follow-ups."""
    data = load_config(ROOT / "configs" / "data.yaml")["iu_xray"]
    cols = {k: data[k] for k in ("reports_csv", "projections_csv", "images_dir")}
    df = pick_frontal(iu_xray_studies(root, **cols, split_fractions=data["split"], seed=data["seed"]))
    df = df[df["split"] == split].sort_values("study_id")
    if len(df) < 2 * n:
        raise SystemExit(f"only {len(df)} frontal X-rays in split {split!r}: check --data-root")
    mesh = pd.read_csv(root / data["reports_csv"], dtype={"uid": str}).fillna("").set_index("uid")["MeSH"]
    rows = df.sample(n=2 * n, random_state=seed).to_dict("records")

    def report(row: dict) -> str | None:
        text = " ".join(f"{k.upper()}: {row[k]}" for k in ("findings", "impression") if row[k])
        return (text or None) if with_prior_report else None

    return [{"study_id": cur["study_id"], "mesh": mesh.get(cur["study_id"], ""), "image": root / cur["image"],
             "prior_study_id": prior["study_id"], "prior_image": root / prior["image"], "prior_report": report(prior)}
            for cur, prior in zip(rows[::2], rows[1::2], strict=True)]


def debug_cases(n: int) -> list[dict]:
    """Synthetic fixtures that pass the app's picture checks (the tests upload them too)."""
    pairs = [("synthetic_1.png", "synthetic_0.png"), ("synthetic_3.png", "synthetic_2.png")]
    return [{"study_id": cur, "mesh": "", "image": FIXTURES / cur, "prior_study_id": prior,
             "prior_image": FIXTURES / prior, "prior_report": "FINDINGS: Small left effusion."}
            for cur, prior in pairs[:n]]


# ---------------------------------------------------------------- measuring

class GpuSampler(threading.Thread):
    """Peak memory.used per GPU from nvidia-smi: unlike torch's counters it also sees the model server process."""

    def __init__(self, every: float):
        super().__init__(daemon=True)
        self.every, self.peak_mib, self._stop = every, {}, threading.Event()
        self.available = shutil.which("nvidia-smi") is not None

    def run(self) -> None:
        while self.available and not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                     check=False, capture_output=True, text=True, timeout=10).stdout
                for line in out.strip().splitlines():
                    idx, used = (int(x) for x in line.split(","))
                    self.peak_mib[idx] = max(self.peak_mib.get(idx, 0), used)
            except (subprocess.SubprocessError, ValueError, OSError):
                pass
            self._stop.wait(self.every)

    def stop(self) -> dict:
        self._stop.set()
        return {"nvidia_smi": self.available, "peak_used_mib": {str(k): v for k, v in sorted(self.peak_mib.items())}}


class TimedVLM:
    """Wraps the app's model (local or remote) to time each model call. Passes everything through unchanged."""

    def __init__(self, vlm):
        self.vlm, self.calls = vlm, []

    def __getattr__(self, name):
        return getattr(self.vlm, name)

    def info(self) -> dict:
        return self.vlm.info()

    def stream(self, messages, max_new_tokens, thinking=(), use_adapter=False):
        t0, first, pieces = time.perf_counter(), None, 0
        images = sum(p["type"] == "image" for m in messages for p in m["content"])
        try:
            for piece in self.vlm.stream(messages, max_new_tokens, thinking, use_adapter):
                first = time.perf_counter() - t0 if first is None else first
                pieces += 1
                yield piece
        finally:
            self.calls.append({"kind": "stream", "images": images, "use_adapter": use_adapter, "pieces": pieces,
                               "first_piece_s": round(first, 3) if first is not None else None,
                               "total_s": round(time.perf_counter() - t0, 3)})

    def yes_probability(self, messages, yes_words, no_words):
        t0 = time.perf_counter()
        try:
            return self.vlm.yes_probability(messages, yes_words, no_words)
        finally:
            self.calls.append({"kind": "yes_probability", "total_s": round(time.perf_counter() - t0, 3)})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def torch_peak(reset: bool = False) -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    if reset:
        torch.cuda.reset_peak_memory_stats()
        return None
    return round(max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30, 2)


# ---------------------------------------------------------------- one mode

def start_server(port: int, debug: bool, timeout: float, log_path: Path) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")])}
    cmd = [sys.executable, str(ROOT / "scripts" / "serve_vlm.py"), "--port", str(port)] + (["--debug"] if debug else [])
    log = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"serve_vlm.py exited with {proc.returncode}; see {log_path}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2, trust_env=False).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(2)
    proc.terminate()
    raise RuntimeError(f"serve_vlm.py did not answer within {timeout:.0f} s; see {log_path}")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_mode(mode: str, cfg: dict, cases: list[dict], args, work: Path) -> dict:
    from fastapi.testclient import TestClient

    from backend.init_db import DEFAULT_ADMIN_PASSWORD
    from backend.main import app
    from backend.services.draft_service import DRAFTER
    from backend.services.xray_chat import CHAT

    os.environ.pop("AVICENNA_VLM_URL", None)
    os.environ.pop("AVICENNA_VLM", None)
    server, result = None, {"mode": mode, "calls": [], "error": None}
    sampler = GpuSampler(cfg["gpu_poll_seconds"])
    sampler.start()
    torch_peak(reset=True)
    try:
        if mode == "remote":
            port = args.port or (free_port() if args.debug else cfg["server"]["port"])
            t0 = time.perf_counter()
            server = start_server(port, args.debug, cfg["server"]["start_timeout"], args.out / "serve_vlm.log")
            result["server_start_s"] = round(time.perf_counter() - t0, 1)
            os.environ["AVICENNA_VLM_URL"] = f"http://127.0.0.1:{port}"
        else:
            os.environ["AVICENNA_VLM"] = "1"
        DRAFTER.vlm, DRAFTER.labeler, DRAFTER.remote = None, None, False
        DRAFTER.cfg["flags_enabled"] = cfg["chexbert"]
        if args.debug:
            os.environ["AVICENNA_VLM_MODEL"] = DRAFTER.vlm_cfg["debug_model_id"]
            DRAFTER.vlm_cfg["dtype"] = "float32"  # what the CPU tests use
            DRAFTER.cfg["adapter"] = str(work / "no-adapter")  # never a real adapter on the tiny model
            from backend.services.study_chat import STUDY_CHAT

            DRAFTER.vlm_cfg["max_new_tokens"] = CHAT.cfg["max_new_tokens"] = cfg["max_new_tokens"]
            STUDY_CHAT.cfg["max_new_tokens"], STUDY_CHAT.cfg["max_slices"] = cfg["max_new_tokens"], 2
            CHAT.cfg["yes_cutoffs"] = str(debug_cutoffs(work, DRAFTER.vlm_cfg["debug_model_id"], CHAT.prompt_hash))

        t0 = time.perf_counter()
        with TestClient(app) as client:  # runs the app's startup: init_db, the classifier, DRAFTER.load()
            result["startup_s"] = round(time.perf_counter() - t0, 1)
            if DRAFTER.vlm is not None:
                DRAFTER.vlm = TimedVLM(DRAFTER.vlm)
            res = client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": DEFAULT_ADMIN_PASSWORD})
            result["login_status"] = res.status_code
            if res.status_code != 200:
                raise RuntimeError(f"login failed with {res.status_code}")
            client.headers["Authorization"] = f"Bearer {res.json()['token']}"
            result["draft_status"] = client.get("/api/draft/status").json()
            chat_status = client.get("/api/xray-chat/status").json()
            result["chat_status"] = {k: chat_status.get(k) for k in
                                     ("available", "reason", "remote", "check_available", "check_reason", "languages")}
            for i, case in enumerate(cases):
                run_case(client, i, case, cfg, CHAT, result["calls"])
            for study in cfg["studies"] if args.studies else []:
                if (args.studies / study["name"]).is_dir():
                    run_study(client, args.studies / study["name"], study, cfg, CHAT.drafter.vlm, result["calls"])
    except Exception as e:  # noqa: BLE001 -- recorded: a failed mode must not hide the other mode's results
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        stop_server(server)
        result["gpu"] = {"torch_peak_allocated_gib": torch_peak(), **sampler.stop()}
        DRAFTER.vlm, DRAFTER.labeler = None, None  # free the GPU for the next mode
        gc.collect()
        import torch

        torch.cuda.empty_cache()  # does nothing without CUDA
        if torch.cuda.is_available():  # should be near 0: else the next mode shares the GPU with a stale model
            result["gpu"]["allocated_after_cleanup_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    return result


def debug_cutoffs(work: Path, model: str, prompt_hash: str) -> Path:
    """A made-up cut-off for the tiny model, so --debug also runs the tuned yes/no path. Not a real cut-off."""
    path = work / "debug_cutoffs.json"
    row = {"question": "Is the heart enlarged?", "cutoff": 0.5, "sensitivity": 0.0, "specificity": 0.0, "n": 0}
    path.write_text(json.dumps({"model": model, "system_prompt_sha256": prompt_hash, "findings": {"Cardiomegaly": row}}))
    return path


def run_case(client, i: int, case: dict, cfg: dict, chat, calls: list[dict]) -> None:
    vlm = chat.drafter.vlm
    model_calls = vlm.calls if isinstance(vlm, TimedVLM) else []

    def record(kind: str, fn, **meta) -> dict:
        start, t0 = len(model_calls), time.perf_counter()
        row = {"case": i, "kind": kind, **meta}
        try:
            row.update(fn())
        except Exception as e:  # noqa: BLE001
            row.update(status=None, error=f"{type(e).__name__}: {e}")
        row["latency_s"] = round(time.perf_counter() - t0, 3)
        row["model_calls"] = model_calls[start:]
        calls.append(row)
        return row

    def upload(path: Path, patient_id: str | None) -> dict:
        data = {"existing_patient_id": patient_id} if patient_id else {
            "first_name": "IU", "last_name": f"Case {i + 1}", **{k: str(v) for k, v in cfg["patient"].items()}}
        res = client.post("/api/upload", files={"file": (path.name, path.read_bytes(), "image/png")}, data=data)
        body = res.json() if res.status_code == 200 else {}
        return {"status": res.status_code, "patient_id": body.get("id"),
                "scan_id": (body.get("scans") or [{}])[0].get("scan_id"),
                "detail": None if res.status_code == 200 else res.text[:300]}

    prior = record("upload", lambda: upload(case["prior_image"], None), image="prior")
    current = record("upload", lambda: upload(case["image"], prior["patient_id"]), image="current")
    if current["status"] != 200:
        return

    def draft(with_prior: bool) -> dict:
        files = {"file": ("current.png", case["image"].read_bytes(), "image/png")}
        data = {"indication": cfg["indication"], "remote_ok": "true"}
        if with_prior:
            files["prior"] = ("prior.png", case["prior_image"].read_bytes(), "image/png")
            if case["prior_report"]:
                data["prior_report"] = case["prior_report"]
        res = client.post("/api/draft", files=files, data=data)
        if res.status_code != 200:
            return {"status": res.status_code, "detail": res.text[:300]}
        body = res.json()
        report = body.get("report") or {}
        return {"status": 200, "vlm_available": body["vlm_available"], "vlm_reason": body["vlm_reason"],
                "remote": body["remote"], "adapter": body["adapter"], "findings": report.get("findings"),
                "impression": report.get("impression"), "boxes": len(report.get("boxes") or []),
                "flags": body.get("flags")}

    record("draft", lambda: draft(False), prior=False)
    record("draft", lambda: draft(True), prior=True)

    for q in cfg["questions"]:
        for lang in cfg["languages"]:
            text = chat.questions[q["id"]]["text"][lang]
            body = {"patient_id": current["patient_id"], "scan_id": current["scan_id"], "lang": lang,
                    "compare": q["compare"], "remote_ok": True,
                    "history": [{"role": "user", "text": text, "question_id": q["id"]}]}
            record("chat", lambda body=body: ask(client, body), question=q["id"], lang=lang, compare=q["compare"])


def run_study(client, folder: Path, study: dict, cfg: dict, vlm, calls: list[dict]) -> None:
    """One CT or MRI demo study: upload, the detector in the background, then the study chat."""
    from backend.services.study_chat import STUDY_CHAT

    paths = [p for p in sorted(folder.rglob("*")) if p.name.lower().endswith((".dcm", ".nii", ".nii.gz", ".zip"))]
    data = {"first_name": "Demo", "last_name": study["name"], "modality": study["modality"],
            **{k: str(v) for k, v in cfg["patient"].items()}}
    t0 = time.perf_counter()
    res = client.post("/api/studies", files=[("files", (p.name, p.read_bytes())) for p in paths], data=data)
    body = res.json() if res.status_code == 200 else {}
    calls.append({"case": study["name"], "kind": "study_upload", "status": res.status_code, "model_calls": [],
                  "latency_s": round(time.perf_counter() - t0, 3), "detail": None if body else res.text[:300]})
    if not body:
        return
    t0, found = time.perf_counter(), {"status": "pending"}
    while found["status"] == "pending" and time.perf_counter() - t0 < cfg["findings_timeout"]:
        found = client.get(f"/api/studies/{body['study_id']}/findings").json()
        time.sleep(0.5)
    calls.append({"case": study["name"], "kind": "findings", "status": 200, "model_calls": [],
                  "latency_s": round(time.perf_counter() - t0, 3), "findings": found})
    for question in study["questions"]:
        for lang in cfg["languages"]:
            start, t0 = len(vlm.calls), time.perf_counter()
            row = ask(client, {"patient_id": body["patient_id"], "study_id": body["study_id"], "lang": lang, "remote_ok": True,
                               "history": [{"role": "user", "text": STUDY_CHAT.questions[question]["text"][lang],
                                            "question_id": question}]}, "/api/study-chat")
            calls.append({"case": study["name"], "kind": "study_chat", "question": question, "lang": lang, **row,
                          "latency_s": round(time.perf_counter() - t0, 3), "model_calls": vlm.calls[start:]})


def ask(client, body: dict, route: str = "/api/xray-chat") -> dict:
    with client.stream("POST", route, json=body) as res:
        if res.status_code != 200:
            res.read()
            return {"status": res.status_code, "detail": res.text[:300]}
        events = [json.loads(line) for line in res.iter_lines() if line.strip()]
    joined = {kind: "".join(e["text"] for e in events if e["type"] == kind).strip() for kind in ("text", "translation")}
    first = {e["type"]: e for e in reversed(events)}  # one of each kind (check and yes_no come once)
    return {"status": 200, "events": [e["type"] for e in events if e["type"] != "text"],
            "text_events": sum(e["type"] == "text" for e in events), "answer": joined["text"],
            "translation": joined["translation"] or None,
            "check": {k: v for k, v in first["check"].items() if k != "type"} if "check" in first else None,
            "detector": {k: v for k, v in first["detector"].items() if k != "type"} if "detector" in first else None,
            "yes_no": {k: v for k, v in first["yes_no"].items() if k != "type"} if "yes_no" in first else None,
            "error": first["error"]["message"] if "error" in first else None}


# ---------------------------------------------------------------- report

KINDS = ("upload", "draft", "chat", "study_upload", "findings", "study_chat")


def summarize(result: dict) -> dict:
    calls = result["calls"]
    out = {}
    for kind in KINDS:
        rows = [c for c in calls if c["kind"] == kind]
        lat = [c["latency_s"] for c in rows if c.get("status") == 200]
        out[kind] = {"n": len(rows), "status": dict(Counter(str(c.get("status")) for c in rows)),
                     "latency_median_s": round(statistics.median(lat), 2) if lat else None,
                     "latency_max_s": round(max(lat), 2) if lat else None}
    drafts = [c for c in calls if c["kind"] == "draft" and c.get("status") == 200]
    out["draft"]["with_report"] = sum(bool(c.get("findings") or c.get("impression")) for c in drafts)
    out["draft"]["with_boxes"] = sum(c.get("boxes", 0) > 0 for c in drafts)
    out["draft"]["with_flags"] = sum(c.get("flags") is not None for c in drafts)
    chats = [c for c in calls if c["kind"] == "chat" and c.get("status") == 200]

    def has(c: dict, kind: str) -> bool:
        return kind in c.get("events", [])

    out["chat"].update({
        "done": sum(has(c, "done") for c in chats), "error": sum(has(c, "error") for c in chats),
        "check": sum(has(c, "check") for c in chats),
        "check_status": dict(Counter(c["check"]["status"] for c in chats if c.get("check"))),
        "yes_no": f"{sum(has(c, 'yes_no') for c in chats if c['question'] == 'cardiomegaly')}"
                  f"/{sum(c['question'] == 'cardiomegaly' for c in chats)} cardiomegaly questions",
        "translation": f"{sum(has(c, 'translation') for c in chats if c['lang'] != 'en')}"
                       f"/{sum(c['lang'] != 'en' for c in chats)} non-English questions",
        "errors": sorted({c["error"] for c in chats if c.get("error")}),
    })
    streams = [m for c in calls for m in c["model_calls"] if m["kind"] == "stream" and m["first_piece_s"] is not None]
    out["model"] = {"stream_calls": len(streams),
                    "first_piece_median_s": round(statistics.median(m["first_piece_s"] for m in streams), 2)
                    if streams else None}
    return out


def write_summary(path: Path, results: dict) -> None:
    lines = ["# AvicennaX app check with the real model", "",
             (f"Model: `{results['model_id']}`. Images: {results['images']}. Research only, not for clinical use: "
              "every answer below is AI output on public images, not a diagnosis."), ""]
    for mode in results["modes"]:
        s, st, gpu = mode["summary"], mode.get("chat_status", {}), mode["gpu"]
        server = f", model server start {mode['server_start_s']} s" if "server_start_s" in mode else ""
        c, d = s["chat"], s["draft"]
        lines += [
            f"## {mode['mode']}", "",
            f"- error: {mode['error'] or 'none'}; app startup {mode.get('startup_s')} s{server}",
            (f"- model available: {st.get('available')}, remote: {st.get('remote')}, "
            f"check available: {st.get('check_available')} ({st.get('check_reason')})"),
            (f"- GPU: torch peak {gpu['torch_peak_allocated_gib']} GiB in the app process; "
            f"nvidia-smi peak {gpu['peak_used_mib']} MiB"),
            "", "| call | n | status | median s | max s |", "|---|---|---|---|---|",
            *[f"| {k} | {s[k]['n']} | {s[k]['status']} | {s[k]['latency_median_s']} | {s[k]['latency_max_s']} |"
              for k in KINDS if s[k]["n"]],
            "", f"- drafts: {d['with_report']} with a report, {d['with_boxes']} with boxes, {d['with_flags']} with flags",
            (f"- chat events: done {c['done']}, error {c['error']}, check {c['check']} {c['check_status']}, "
            f"yes_no {c['yes_no']}, translation {c['translation']}"),
            f"- first piece of text (model side), median: {s['model']['first_piece_median_s']} s",
            f"- errors: {c['errors'] or 'none'}", "",
        ]
        samples = [r for r in mode["calls"] if r["kind"] == "chat" and r.get("answer") and r["case"] == 0][:4]
        for r in samples:
            lines.append(f"**{r['question']} ({r['lang']})** {r['answer'][:500]}")
            if r.get("translation"):
                lines.append(f"  - ru: {r['translation'][:500]}")
            if r.get("yes_no"):
                lines.append(f"  - tuned yes/no: {r['yes_no']}")
            lines.append("")
        for r in mode["calls"]:
            if r["kind"] == "findings":
                marks = [f"slice {i['slice'] + 1}, {i['size_mm']} mm" for i in r["findings"].get("items", [])]
                lines += [f"### {r['case']}: detector {r['findings']['status']} in {r['latency_s']} s", f"{marks}", ""]
            elif r["kind"] == "study_chat":
                lines += [f"**{r['question']} ({r['lang']}, {r['latency_s']} s)** {r.get('answer') or r.get('detail')}"]
                lines += [f"  - ru: {r['translation']}"] if r.get("translation") else []
                lines += [f"  - detector check: {r['detector']}"] if r.get("detector") else []
                lines += [f"  - error: {r['error']}"] if r.get("error") else []
                lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "app_gpu_check.yaml")
    ap.add_argument("--data-root", type=Path, help="IU X-ray folder with indiana_reports.csv (default: configs/data.yaml)")
    ap.add_argument("--studies", type=Path, help="folder of scripts/fetch_demo_studies.py: also check the CT/MRI pages")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["local", "remote", "both"], default="both")
    ap.add_argument("--n", type=int, help="override n_images")
    ap.add_argument("--port", type=int, help="model server port in remote mode")
    ap.add_argument("--debug", action="store_true", help="tiny random model on the CPU, test fixtures")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.debug:
        cfg.update(cfg.pop("debug"))
    n = args.n or cfg["n_images"]
    if args.debug:
        cases = debug_cases(n)
    else:
        data_cfg = load_config(ROOT / "configs" / "data.yaml")["iu_xray"]
        root = args.data_root or Path(data_cfg["root"]).expanduser()
        cases = iu_cases(root, n, cfg["split"], cfg["seed"], cfg["prior_report_from_dataset"])
    args.out.mkdir(parents=True, exist_ok=True)

    # A throwaway database and upload folder, set BEFORE the backend is imported (it reads them on import)
    work = Path(tempfile.mkdtemp(prefix="avicenna_app_check_"))
    os.environ["AVICENNA_DB_PATH"] = str(work / "app.db")
    os.environ["AVICENNA_UPLOAD_DIR"] = str(work / "uploads")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from backend.database.connection import DB_PATH

    assert DB_PATH.startswith(str(work)), "the check must never use the real database"
    vlm_cfg = load_config(ROOT / "configs" / "vlm.yaml")
    results = {"model_id": vlm_cfg["debug_model_id"] if args.debug else os.environ.get("AVICENNA_VLM_MODEL")
               or vlm_cfg["model_id"], "images": "test fixtures" if args.debug else f"IU X-ray {cfg['split']} split",
               "cases": [{k: str(v) for k, v in c.items()} for c in cases], "modes": []}
    for mode in ["local", "remote"] if args.mode == "both" else [args.mode]:
        print(f"== {mode} mode", flush=True)
        result = run_mode(mode, cfg, cases, args, work)
        result["summary"] = summarize(result)
        results["modes"].append(result)
        print(json.dumps({"mode": mode, "error": result["error"], **result["summary"]}, ensure_ascii=False, indent=1),
              flush=True)
        (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    write_summary(args.out / "summary.md", results)
    shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {args.out / 'results.json'} and {args.out / 'summary.md'}")


if __name__ == "__main__":
    main()
