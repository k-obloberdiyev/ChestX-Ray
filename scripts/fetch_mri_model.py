"""Download the brain MRI tumour-check weights (Raidionics, BSD-2-Clause) into models/raidionics/.

    python scripts/fetch_mri_model.py                 # every model in the tumour: section of configs/volume.yaml
    python scripts/fetch_mri_model.py --only FLAIR    # one sequence's model
    python scripts/fetch_mri_model.py --debug         # list the remote zip and check the pinned size; no download
    python scripts/fetch_mri_model.py --config my_volume.yaml --out /tmp/models

Each Raidionics release zip holds five folds (436 MB for FLAIR). We need one: the script reads the zip's table of
contents with HTTP range requests and downloads only that member (94 MB), so nothing over 100 MB is fetched. The
file must have the pinned size and sha256 (and the zip's own CRC), else it is deleted. ONNX files are data, never
executed as code. Research only: see docs/MRI_CHECKER.md for the licence and the honesty rules.

Part N writes scripts/fetch_models.py for the CT detector in parallel; this script can be folded into it.
"""
import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "volume.yaml"
TIMEOUT_S = 120
BUFFER = 8 << 20  # bytes per range request while streaming a member
USER_AGENT = "avicennax-model-fetch"


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, so zipfile can read one member of a remote zip."""

    def __init__(self, url: str, opener=urllib.request.urlopen):
        self._open = opener
        with self._open(urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT}),
                        timeout=TIMEOUT_S) as r:
            self.url = r.geturl()  # GitHub redirects to its object store; range requests go there
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}",
                                                        "User-Agent": USER_AGENT})
        with self._open(req, timeout=TIMEOUT_S) as r:
            data = r.read(n + 1)
        if len(data) != n:  # a server that ignores Range sends the whole file: refuse rather than read garbage
            raise OSError(f"range request returned {len(data)} bytes, expected {n}")
        b[:n] = data
        self.pos += n
        return n


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_zip(url: str, opener=urllib.request.urlopen) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, opener), buffer_size=BUFFER))


def check_remote(model: dict, opener=urllib.request.urlopen) -> None:
    info = open_zip(model["url"], opener).getinfo(model["member"])
    if info.file_size != model["bytes"]:
        raise SystemExit(f"{model['member']}: {info.file_size} bytes remote, {model['bytes']} pinned")
    print(f"ok {model['member']}: {info.file_size:,} bytes ({info.compress_size:,} compressed)")


def fetch(model: dict, out: Path, opener=urllib.request.urlopen) -> Path:
    dest = out / model["file"]
    pinned = model.get("sha256")
    if dest.exists() and dest.stat().st_size == model["bytes"] and sha256(dest) == pinned:
        print(f"have {dest}")
        return dest
    z = open_zip(model["url"], opener)
    info = z.getinfo(model["member"])
    if info.file_size != model["bytes"]:
        raise SystemExit(f"{model['member']}: {info.file_size} bytes remote, {model['bytes']} pinned")
    tmp = dest.with_suffix(".part")
    with z.open(info) as src, tmp.open("wb") as dst:  # zipfile checks the member's CRC at the end
        shutil.copyfileobj(src, dst, BUFFER)
    got = sha256(tmp)
    if pinned and pinned != "PENDING" and got != pinned:
        tmp.unlink()
        raise SystemExit(f"{model['member']}: sha256 {got} does not match the pinned {pinned}")
    tmp.replace(dest)
    if not pinned or pinned == "PENDING":
        print(f"NOT PINNED: put sha256: {got} in the config for {model['file']}")
    print(f"done {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=CONFIG, help="YAML with a tumour: section (default volume.yaml)")
    ap.add_argument("--out", type=Path, help="target folder (default: tumour.models_dir under the repo root)")
    ap.add_argument("--only", nargs="+", help="sequences to fetch, e.g. FLAIR T1C (default: tumour.sequences)")
    ap.add_argument("--debug", action="store_true", help="only list the remote member and check its size")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())["tumour"]
    models = cfg["models"]
    if args.only:
        unknown = set(args.only) - set(models)
        if unknown:
            sys.exit(f"unknown sequence: {', '.join(sorted(unknown))}; have {', '.join(models)}")
        models = {k: v for k, v in models.items() if k in args.only}
    else:  # what the app runs
        models = {k: models[k] for k in cfg["sequences"]}
    if args.debug:
        for m in models.values():
            check_remote(m)
        return
    out = args.out or (ROOT / cfg["models_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for m in models.values():
        fetch(m, out)


if __name__ == "__main__":
    main()
