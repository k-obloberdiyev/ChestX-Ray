"""Download the specialist detector weights for the experimental CT/MRI findings (research only).

    python scripts/fetch_models.py                  # every finder in configs/volume.yaml -> <main checkout>/models/
    python scripts/fetch_models.py --debug          # check the config and print what would be fetched; no download
    python scripts/fetch_models.py --only CT --out /tmp/models --config my_volume.yaml

The sources are pinned in the `findings:` section of configs/volume.yaml: a fixed revision, and the size and sha256
of every file. A file is written into place only after both match, and a file already present with the right
sha256 is skipped, so the script can be run again safely. Nothing downloaded is executed: the weights are read later
with torch.load(weights_only=True), which refuses pickled code. models/ is git-ignored (GitHub refuses files over
100 MB and the weights are not ours to redistribute).

Today: the MONAI lung_nodule_ct_detection bundle (Apache-2.0, ~84 MB), see docs/NODULE_DETECTOR.md.
"""
import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "volume.yaml"
TIMEOUT_S = 120
CHUNK = 1 << 20


def main_checkout() -> Path:
    """The main checkout, also when this script runs from a git worktree (the app runs from the main checkout)."""
    git = ROOT / ".git"
    if git.is_file():  # a worktree: ".git" is a file "gitdir: <main>/.git/worktrees/<name>"
        gitdir = Path(git.read_text().split("gitdir:", 1)[1].strip())
        common = gitdir / "commondir"
        main_git = (gitdir / common.read_text().strip()).resolve() if common.exists() else gitdir.parent.parent
        return main_git.parent
    return ROOT


def finders(cfg: dict, only: list[str] | None = None) -> dict[str, dict]:
    """The finder sections (CT, MR, ...) that have a pinned source, checked for the fields this script needs."""
    sec = cfg.get("findings") or {}
    out = {}
    for name, f in sec.items():
        if not isinstance(f, dict) or "source" not in f or (only and name not in only):
            continue
        src = f["source"]
        for key in ("url", "revision", "files"):
            if key not in src:
                raise ValueError(f"findings.{name}.source has no {key}")
        if not f.get("bundle_dir") or "/" in f["bundle_dir"] or f["bundle_dir"].startswith("."):
            raise ValueError(f"findings.{name}.bundle_dir must be a plain folder name")
        for item in src["files"]:
            p = Path(item["path"])
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"findings.{name}: unsafe path {item['path']}")
            if len(str(item["sha256"])) != 64 or int(item["bytes"]) <= 0:
                raise ValueError(f"findings.{name}: {item['path']} needs a sha256 and a size")
        if f.get("weights") not in {i["path"] for i in src["files"]}:
            raise ValueError(f"findings.{name}.weights is not one of the pinned files")
        out[name] = f
    if only and set(only) - set(out):
        raise ValueError(f"no pinned finder named {', '.join(sorted(set(only) - set(out)))}")
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, cap: int) -> int:
    """Stream url to dest, refusing anything larger than cap bytes."""
    n = 0
    req = urllib.request.Request(url, headers={"User-Agent": "avicennax-model-fetch/1"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, dest.open("wb") as f:
        while chunk := r.read(CHUNK):
            n += len(chunk)
            if n > cap:
                raise ValueError(f"{url}: more than {cap} bytes, stopped")
            f.write(chunk)
    return n


def fetch_file(url: str, dest: Path, size: int, digest: str) -> str:
    """'ok' if dest already holds the pinned file, else download, check and move it into place ('fetched')."""
    if dest.is_file() and dest.stat().st_size == size and sha256(dest) == digest:
        return "ok"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".part-", dir=dest.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        n = download(url, tmp, cap=size)
        if n != size:
            raise ValueError(f"{url}: {n} bytes, expected {size}")
        got = sha256(tmp)
        if got != digest:
            raise ValueError(f"{url}: sha256 {got}, expected {digest}")
        os.replace(tmp, dest)  # a half-written file is never at the final path
    finally:
        tmp.unlink(missing_ok=True)
    return "fetched"


def plan(finder: dict, out: Path) -> list[tuple[str, Path, int, str]]:
    src = finder["source"]
    folder = out / finder["bundle_dir"]
    return [(src["url"].format(revision=src["revision"], path=i["path"]), folder / i["path"], int(i["bytes"]),
             i["sha256"]) for i in src["files"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="volume config with a findings: section")
    ap.add_argument("--out", type=Path, help="target folder (default: $AVICENNA_MODELS_DIR or <main checkout>/models)")
    ap.add_argument("--only", nargs="+", help="finder names (CT, MR)")
    ap.add_argument("--debug", action="store_true", help="check the config and print the plan; no download")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    todo = finders(cfg, args.only)
    # The same folder the app reads: AVICENNA_MODELS_DIR if set, else findings.models_dir in the main checkout
    out = args.out or Path(os.environ.get("AVICENNA_MODELS_DIR")
                           or main_checkout() / (cfg.get("findings") or {}).get("models_dir", "models"))
    total = 0
    for name, finder in todo.items():
        for url, dest, size, digest in plan(finder, out):
            total += size
            if args.debug:
                print(f"[{name}] {size / 1e6:8.2f} MB  {url}\n{'':14}-> {dest}  sha256 {digest[:12]}...")
                continue
            print(f"[{name}] {dest.relative_to(out)} ({size / 1e6:.1f} MB) ...", end=" ", flush=True)
            print(fetch_file(url, dest, size, digest))
    print(f"{'Would fetch' if args.debug else 'Checked'} {total / 1e6:.1f} MB into {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
