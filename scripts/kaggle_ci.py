"""Run the tests, lint and frontend build on a Kaggle CPU machine instead of this laptop.

    python scripts/kaggle_ci.py [--tests tests/test_regions.py ...] [--ref HEAD] [--debug] [--config CFG]

1. The commit is packed with `git archive` (tracked files only, so nothing git-ignored is ever sent: no uploads,
   outputs, database, model weights or keys) and uploaded as a private Kaggle dataset.
2. A private CPU script notebook installs the project in Python 3.11, as the GitHub CI does, runs the steps from
   configs/kaggle_ci.yaml and saves a log and a summary.
3. This script waits for it, downloads the log and prints the summary. Exit code 1 if a step failed.

--debug builds everything and prints what would be sent, without uploading.
Needs the kaggle CLI logged in (~/.kaggle). No token or password is printed or sent anywhere but Kaggle.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# The program that runs on Kaggle. Values in {braces} are filled in by kernel_source().
RUNNER = r'''
import glob, json, os, shutil, subprocess, zipfile

STEPS, PYTHON, FRONTEND, EXPECTED = {steps}, {python!r}, {frontend}, {commit!r}
OUT = "/kaggle/working"
log = open(f"{{OUT}}/ci_log.txt", "w")
env = {{**os.environ, "PATH": "/tmp/venv/bin:" + os.environ["PATH"]}}


def sh(cmd, cwd="/tmp/repo", extra=None):
    log.write(f"\n$ {{cmd}}\n"); log.flush()
    r = subprocess.run(cmd, shell=True, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env={{**env, **(extra or {{}})}})
    log.write(f"[exit {{r.returncode}}]\n"); log.flush()
    return r.returncode


# Kaggle may or may not unpack the uploaded zip: handle both.
found = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
if found:
    shutil.copytree(os.path.dirname(found[0]), "/tmp/repo")
else:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/repo.zip", recursive=True)[0]).extractall("/tmp/repo")
commit = open("/tmp/repo/.ci_commit").read().strip()

summary = {{"commit": commit, "expected_commit": EXPECTED, "steps": {{}}}}
V = "/tmp/venv/bin/python"
install = [
    "pip install -q uv",
    f"uv venv -q -p {{PYTHON}} /tmp/venv",
    # CPU torch: PyPI's Linux build brings several GB of CUDA libraries this run does not need
    f"uv pip install -q --python {{V}} torch torchvision --index-url https://download.pytorch.org/whl/cpu",
    f"uv pip install -q --python {{V}} -e '.[dev]' peft trl accelerate",
    f"{{V}} -c \"from huggingface_hub import snapshot_download; from cxr.classifier import load_config, load_model; "
    f"from cxr.vlm.infer import load_config as v; load_model(load_config()['weights']); "
    f"snapshot_download(v('configs/vlm.yaml')['debug_model_id'])\"",
]
ok = all(sh(c) == 0 for c in install)
summary["steps"]["install"] = 0 if ok else 1
if ok:
    for step in STEPS:
        summary["steps"][step] = sh(step, extra={{"HF_HUB_OFFLINE": "1"}})
    if FRONTEND:
        summary["steps"]["frontend build"] = (sh("npm ci --no-audit --no-fund && npm run build", cwd="/tmp/repo/frontend")
                                              if shutil.which("npm") else "skipped: no node on this image")
        if summary["steps"]["frontend build"] == 0:  # sent back, so the built frontend never has to be built locally
            shutil.make_archive(f"{{OUT}}/dist", "zip", "/tmp/repo/frontend/dist")
json.dump(summary, open(f"{{OUT}}/summary.json", "w"), indent=1)
log.close()
'''


def kaggle_cli() -> str:
    found = shutil.which("kaggle") or str(Path.home() / ".local/bin/kaggle")
    if not Path(found).exists():
        sys.exit("The kaggle CLI is not installed or not on PATH.")
    return found


def run(*args: str, check: bool = True) -> str:
    res = subprocess.run(args, check=False, capture_output=True, text=True)
    if check and res.returncode != 0:
        sys.exit(f"Failed: {' '.join(args[:3])}...\n{res.stdout[-2000:]}{res.stderr[-2000:]}")
    return res.stdout + res.stderr


def username(cli: str) -> str:
    for line in run(cli, "config", "view").splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    sys.exit("No Kaggle username configured (kaggle config view).")


def pack(ref: str, folder: Path, exclude: tuple[str, ...] = ()) -> str:
    """repo.zip of the commit (tracked files only) plus its id, so the log can prove which code ran."""
    commit = run("git", "-C", str(ROOT), "rev-parse", ref).strip()
    zip_path = folder / "repo.zip"
    run("git", "-C", str(ROOT), "archive", "--format=zip", "-o", str(zip_path), commit, "--", ".",
        *(f":(exclude){pattern}" for pattern in exclude))
    # Add the commit id inside the archive, so the run reports exactly which code it tested
    import zipfile
    with zipfile.ZipFile(zip_path, "a") as z:
        z.writestr(".ci_commit", commit + "\n")
    return commit


def kernel_source(cfg: dict, commit: str, tests: list[str]) -> str:
    steps = [s.replace("{tests}", " ".join(tests)).strip() for s in cfg["steps"]]
    return RUNNER.format(steps=json.dumps(steps), python=cfg["python"], frontend=bool(cfg["frontend_build"]),
                         commit=commit)


def write_metadata(cfg: dict, user: str, data_dir: Path, kernel_dir: Path) -> tuple[str, str]:
    dataset, kernel = f"{user}/{cfg['dataset_slug']}", f"{user}/{cfg['kernel_slug']}"
    (data_dir / "dataset-metadata.json").write_text(json.dumps(
        {"title": cfg["dataset_slug"], "id": dataset, "licenses": [{"name": "other"}]}))
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel, "title": cfg["kernel_title"], "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [dataset], "competition_sources": [], "kernel_sources": []}))
    return dataset, kernel


def wait(cli: str, args: list[str], done: tuple[str, ...], failed: tuple[str, ...], cfg: dict) -> str:
    deadline = time.time() + cfg["timeout_minutes"] * 60
    while time.time() < deadline:
        status = run(cli, *args, check=False).lower()
        if any(word in status for word in failed):
            sys.exit(f"Kaggle reports: {status.strip()}")
        if any(word in status for word in done):
            return status
        time.sleep(cfg["poll_seconds"])
    sys.exit(f"Timed out after {cfg['timeout_minutes']} minutes; the run may still finish on Kaggle.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(ROOT / "configs/kaggle_ci.yaml"))
    ap.add_argument("--tests", nargs="*", default=[], help="test files or node ids; default: the whole suite")
    ap.add_argument("--ref", default="HEAD", help="git commit to test (uncommitted changes are not sent)")
    ap.add_argument("--debug", action="store_true", help="build the upload and the notebook, send nothing")
    ap.add_argument("--out", default=None, help="where to save the log (default: a temporary folder)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())

    work = Path(tempfile.mkdtemp(prefix="kaggle-ci-"))
    data_dir, kernel_dir = work / "data", work / "kernel"
    data_dir.mkdir()
    kernel_dir.mkdir()
    commit = pack(a.ref, data_dir, tuple(cfg.get("exclude", ())))
    (kernel_dir / "run.py").write_text(kernel_source(cfg, commit, a.tests))
    compile((kernel_dir / "run.py").read_text(), "run.py", "exec")  # fail here, not after a 10-minute queue

    cli = kaggle_cli() if not a.debug else "kaggle"
    user = username(cli) if not a.debug else "USER"
    dataset, kernel = write_metadata(cfg, user, data_dir, kernel_dir)
    size_kb = (data_dir / "repo.zip").stat().st_size // 1024
    print(f"commit {commit[:10]}  repo.zip {size_kb} KB  -> dataset {cfg['dataset_slug']}, notebook {cfg['kernel_slug']}")
    if a.debug:
        print(f"debug: nothing sent. Files in {work}")
        return 0

    exists = run(cli, "datasets", "status", dataset, check=False)
    if "ready" in exists.lower():
        run(cli, "datasets", "version", "-p", str(data_dir), "-m", f"commit {commit[:10]}")
    else:
        run(cli, "datasets", "create", "-p", str(data_dir))  # private unless --public is given
    wait(cli, ["datasets", "status", dataset], ("ready",), ("error",), cfg)
    # "ready" can still mean the previous upload: a notebook started now would test the old code
    deadline = time.time() + cfg["timeout_minutes"] * 60
    while True:
        run(cli, "datasets", "download", dataset, "-f", ".ci_commit", "-p", str(work), "--force", check=False)
        if (work / ".ci_commit").exists() and (work / ".ci_commit").read_text().strip() == commit:
            break
        if time.time() > deadline:
            sys.exit(f"Kaggle never showed commit {commit[:10]} in the dataset; nothing was run.")
        time.sleep(10)
    run(cli, "kernels", "push", "-p", str(kernel_dir))
    print("pushed; waiting for Kaggle...")
    time.sleep(cfg["poll_seconds"])
    wait(cli, ["kernels", "status", kernel], ("complete",), ("error", "cancel"), cfg)

    out = Path(a.out) if a.out else work / "output"
    out.mkdir(parents=True, exist_ok=True)
    run(cli, "kernels", "output", kernel, "-p", str(out))
    summary = json.loads((out / "summary.json").read_text())
    log = (out / "ci_log.txt").read_text().splitlines()
    print("\n".join(log[-40:]))
    print(f"\nlog: {out / 'ci_log.txt'}")
    if (out / "dist.zip").exists():
        print(f"built frontend: {out / 'dist.zip'} (unzip into frontend/dist to commit it)")
    if summary["commit"] != commit:
        print(f"WARNING: Kaggle ran commit {summary['commit'][:10]}, not {commit[:10]} (dataset not updated yet).")
    failed = {k: v for k, v in summary["steps"].items() if v not in (0, ) and not str(v).startswith("skipped")}
    for step, code in summary["steps"].items():
        print(f"  {'ok ' if step not in failed else 'FAIL'} {step}: {code}")
    return 1 if failed or summary["commit"] != commit else 0


if __name__ == "__main__":
    sys.exit(main())
