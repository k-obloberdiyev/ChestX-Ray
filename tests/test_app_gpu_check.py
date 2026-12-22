"""scripts/app_gpu_check.py --debug: the whole app path, local and through serve_vlm.py, with the tiny model."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_volume_load import write_ct

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    pytest.importorskip("transformers")
    out, studies = tmp_path_factory.mktemp("app_check"), tmp_path_factory.mktemp("studies")
    write_ct(studies / "chest_ct_normal")
    for f in (studies / "chest_ct_normal").iterdir():
        f.rename(f.with_name(f.name + ".dcm"))  # as scripts/fetch_demo_studies.py names them
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
    for name in ("AVICENNA_VLM", "AVICENNA_VLM_URL", "AVICENNA_VLM_MODEL", "AVICENNA_DB_PATH", "AVICENNA_UPLOAD_DIR"):
        env.pop(name, None)  # the script must make its own throwaway database, whatever the caller set
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "app_gpu_check.py"), "--debug", "--out", str(out),
                          "--studies", str(studies)],
                         check=False, cwd=ROOT, env=env, capture_output=True, text=True, timeout=170)
    assert run.returncode == 0, run.stderr[-3000:]
    assert (out / "summary.md").read_text().startswith("# AvicennaX app check")
    return json.loads((out / "results.json").read_text())


def test_both_modes_run_every_call(results):
    assert [m["mode"] for m in results["modes"]] == ["local", "remote"]
    for mode in results["modes"]:
        assert mode["error"] is None and mode["login_status"] == 200
        assert mode["chat_status"]["available"] is True
        assert mode["chat_status"]["remote"] is (mode["mode"] == "remote")
        kinds = [c["kind"] for c in mode["calls"]]
        assert kinds.count("upload") == 2 and kinds.count("draft") == 2 and kinds.count("chat") == 6
        assert kinds.count("study_upload") == 1 and kinds.count("findings") == 1 and kinds.count("study_chat") == 2
        assert all(c["status"] == 200 for c in mode["calls"]), [c for c in mode["calls"] if c["status"] != 200]


def test_chat_events_arrive_in_order(results):
    for mode in results["modes"]:
        chats = [c for c in mode["calls"] if c["kind"] == "chat"]
        for c in chats:
            assert c["events"][0] == "check" and c["events"][-1] == "done", c["events"]
            assert ("yes_no" in c["events"]) is (c["question"] == "cardiomegaly")
            assert ("translation" in c["events"]) is (c["lang"] == "ru")
            assert c["model_calls"] and c["model_calls"][0]["images"] == (2 if c["compare"] else 1)


def test_drafts_use_the_prior_and_the_timings_are_recorded(results):
    for mode in results["modes"]:
        drafts = [c for c in mode["calls"] if c["kind"] == "draft"]
        assert [d["prior"] for d in drafts] == [False, True] and all(d["vlm_available"] for d in drafts)
        # The tiny model draws no boxes, so each draft is two model calls: the report, then the boxes pass,
        # which looks at the current X-ray only.
        assert [[m["images"] for m in d["model_calls"]] for d in drafts] == [[1, 1], [2, 1]]
        assert mode["summary"]["chat"]["done"] == 6 and mode["summary"]["model"]["first_piece_median_s"] is not None


def test_a_ct_study_goes_through_the_detector_and_the_study_chat(results):
    for mode in results["modes"]:
        found = next(c for c in mode["calls"] if c["kind"] == "findings")["findings"]
        assert found["status"] == "unavailable"  # conftest: no detector weights here
        for c in (c for c in mode["calls"] if c["kind"] == "study_chat"):
            assert c["events"][0] == "slices" and c["events"][-1] == "done" and c["detector"] is None, c
            assert c["model_calls"][0]["images"] == 2
