"""Download the public CT and MRI studies used in the AvicennaX demo (experimental, research only).

    python scripts/fetch_demo_studies.py                 # all studies into <main checkout>/demo/studies/
    python scripts/fetch_demo_studies.py --only chest_ct_nodule
    python scripts/fetch_demo_studies.py --debug         # check every source answers and has the pinned size; no download
    python scripts/fetch_demo_studies.py --out /tmp/studies --config my_studies.yaml

Every study is openly licensed, already de-identified, and needs no account (TCIA public collections through the
NBIA REST API, OpenNeuro through its public S3 bucket). The brain MRI studies are defaced. Each study lands in its own
folder, demo/studies/<name>/, which holds only image files (.dcm or .nii.gz); demo/studies/SOURCES.md records the
source, licence and required citation of each one. demo/studies/ is git-ignored.

Checks: every download is capped in size; a DICOM series must have the pinned number of files and total bytes, and
a fingerprint (sha256 of the sorted per-file sha256s, so file names do not matter) equal to the pinned one; a single
file must match its pinned sha256. A study that is already complete (its .fetched.json matches) is skipped, so the
script can be run again safely. Nothing from the downloads is ever executed; zip members other than plain *.dcm
files are skipped.

--config takes a YAML file with `out_dir` and/or `studies` (a list shaped like STUDIES below) to replace the defaults.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
TIMEOUT_S = 120
CHUNK = 1 << 20
DCM_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}\.dcm$")

CC_BY_3 = ("CC BY 3.0", "https://creativecommons.org/licenses/by/3.0/")
CC_BY_4 = ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
CC0 = ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/")

LIDC_CITATION = (
    "Armato III SG, McLennan G, Bidaut L, et al. Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive, 2015. "
    "https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX. Publication: Armato SG 3rd et al. The Lung Image Database "
    "Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules "
    "on CT scans. Medical Physics 38: 915-931, 2011. https://doi.org/10.1118/1.3528204. TCIA: Clark K et al. "
    "J Digit Imaging 26: 1045-1057, 2013. https://doi.org/10.1007/s10278-013-9622-7"
)
UPENN_CITATION = (
    "Bakas S, Sako C, Akbari H, et al. Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo "
    "Glioblastoma (GBM) patients from the University of Pennsylvania Health System (UPENN-GBM) (Version 2) "
    "[Data set]. The Cancer Imaging Archive, 2021. https://doi.org/10.7937/TCIA.709X-DN49. Publication: Bakas S et "
    "al. The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & "
    "radiomics. Scientific Data 9: 453, 2022. https://doi.org/10.1038/s41597-022-01560-7. TCIA: Clark K et al. "
    "J Digit Imaging 26: 1045-1057, 2013. https://doi.org/10.1007/s10278-013-9622-7"
)
AOMIC_CITATION = (
    "Snoek L, van der Miesen MM, Beemsterboer T, van der Leij A, Eigenhuis A, Scholte HS. The Amsterdam Open MRI "
    "Collection, a set of multimodal MRI datasets for individual difference analyses. Scientific Data 8: 85, 2021. "
    "https://doi.org/10.1038/s41597-021-00870-6. Data: AOMIC-ID1000, OpenNeuro ds003097 v1.2.1, "
    "https://doi.org/10.18112/openneuro.ds003097.v1.2.1"
)

# Pinned sources. `files`/`bytes` are what TCIA reports for the series (getSeriesSize); `fingerprint` and `sha256`
# were computed on the first download (2026-12-22). Slice numbers in `finding` count from 1 at the feet end
# (inferior), after sorting by slice position, which is how the volume loader orders them.
STUDIES = [
    {
        "name": "chest_ct_nodule",
        "kind": "tcia_series",
        "collection": "LIDC-IDRI",
        "subject": "LIDC-IDRI-0001",
        "series_uid": "1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192",
        "files": 133,
        "bytes": 70018838,
        "fingerprint": "74f6a4c70060107d4db337dd5032539afde91b3c9d53658fd82f2444b5f763d1",
        "modality": "CT",
        "what": "Chest CT, one lung nodule marked by all 4 LIDC readers",
        "finding": ("Solid nodule about 24 mm across in the posterior left lung at about the level of the carina, on slices "
                   "87-95 of 133 (clearest around 91); image right, lower half (patient left, posterior). Location from "
                   "the 4 readers' LIDC DICOM-SEG annotations."),
        "page": "https://www.cancerimagingarchive.net/collection/lidc-idri/",
        "licence": CC_BY_3,
        "citation": LIDC_CITATION,
    },
    {
        "name": "chest_ct_normal",
        "kind": "tcia_series",
        "collection": "LIDC-IDRI",
        "subject": "LIDC-IDRI-0189",
        "series_uid": "1.3.6.1.4.1.14519.5.2.1.6279.6001.278660284797073139172446973682",
        "files": 117,
        "bytes": 61617852,
        "fingerprint": "cfd688ac363c2135645f7cf805dfc55c83bf27d02cee73f3bb617af0cb5668d8",
        "modality": "CT",
        "what": "Chest CT, near-normal: no nodule of 3 mm or more marked by any LIDC reader",
        "finding": ("Lungs largely clear on review of every 7th slice; 81-year-old, chest and upper abdomen. LIDC readers "
                   "look only for nodules, so other findings (e.g. slight dependent change at the lung bases) were not "
                   "graded. Not radiologist-confirmed as normal: call it near-normal."),
        "page": "https://www.cancerimagingarchive.net/collection/lidc-idri/",
        "licence": CC_BY_3,
        "citation": LIDC_CITATION,
    },
    {
        "name": "brain_mri_tumour",
        "kind": "tcia_series",
        "collection": "UPENN-GBM",
        "subject": "UPENN-GBM-00002",
        "series_uid": "1.3.6.1.4.1.14519.5.2.1.308898184688192356793390586849973896265",
        "files": 192,
        "bytes": 19440654,
        "fingerprint": "bd67fe11e4f26b6599d79a29ef3a1c979502e979a081208222cd8967464400a7",
        "modality": "MR",
        "what": "Brain MRI, T1 post-contrast, glioblastoma (defaced)",
        "finding": ("Ring-enhancing mass with a necrotic centre in the right temporal lobe extending up to the right "
                   "basal ganglia, compressing the right lateral ventricle; enhancement on slices about 85-123 of 192 "
                   "(largest around 100-111), oedema up to about 135. Image left is patient right."),
        "page": "https://www.cancerimagingarchive.net/collection/upenn-gbm/",
        "licence": CC_BY_4,
        "citation": UPENN_CITATION,
    },
    {
        "name": "brain_mri_tumour_flair",
        "kind": "tcia_series",
        "collection": "UPENN-GBM",
        "subject": "UPENN-GBM-00002",
        "series_uid": "1.3.6.1.4.1.14519.5.2.1.74959210626421264963078150067043317963",
        "files": 60,
        "bytes": 6073008,
        "fingerprint": "852a2ba1da0f6a8a133cdeeef1168e1cd9deabe6b6190243ca4a08387615b3e5",
        "modality": "MR",
        "what": "Brain MRI, FLAIR, same patient and visit as brain_mri_tumour (defaced)",
        "finding": ("Bright FLAIR signal (tumour and oedema) in the right temporal lobe and right deep white matter on "
                   "slices about 24-48 of 60 (largest around 36-46). Same tumour as brain_mri_tumour."),
        "page": "https://www.cancerimagingarchive.net/collection/upenn-gbm/",
        "licence": CC_BY_4,
        "citation": UPENN_CITATION,
    },
    {
        "name": "brain_mri_normal",
        "kind": "file",
        "collection": "OpenNeuro ds003097 (AOMIC-ID1000)",
        "subject": "sub-0001",
        "url": "https://s3.amazonaws.com/openneuro.org/ds003097/sub-0001/anat/sub-0001_run-1_T1w.nii.gz",
        "filename": "sub-0001_run-1_T1w.nii.gz",
        "bytes": 6076303,
        "sha256": "e9d16f1c58d38ce1695873ad855a05299a0502184d98187ce28ef8a433d12ec0",
        "modality": "MR",
        "what": "Brain MRI, T1-weighted 3D, healthy volunteer (defaced with pydeface), NIfTI",
        "finding": ("No known abnormality (healthy volunteer). 160 x 256 x 256 voxels of 1 mm, stored L-A-S, so 256 "
                   "axial slices after reorientation. Nose and mouth removed by pydeface."),
        "page": "https://openneuro.org/datasets/ds003097",
        "licence": CC0,
        "citation": AOMIC_CITATION,
    },
]


def default_out() -> Path:
    """<main checkout>/demo/studies, also when this script runs from a git worktree of the repo."""
    git = ROOT / ".git"
    if git.is_file():  # a worktree: ".git" is a file "gitdir: <main>/.git/worktrees/<name>"
        gitdir = Path(git.read_text().split("gitdir:", 1)[1].strip())
        common = gitdir / "commondir"
        main_git = (gitdir / common.read_text().strip()).resolve() if common.exists() else gitdir.parent.parent
        return main_git.parent / "demo" / "studies"
    return ROOT / "demo" / "studies"


def open_url(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "avicennax-demo-fetch/1"})
    return urllib.request.urlopen(req, timeout=TIMEOUT_S)


def download(url: str, dest: Path, cap: int) -> int:
    """Stream url to dest, refusing anything larger than cap bytes."""
    n = 0
    with open_url(url) as r, dest.open("wb") as f:
        while chunk := r.read(CHUNK):
            n += len(chunk)
            if n > cap:
                raise ValueError(f"{url}: more than {cap} bytes, stopped")
            f.write(chunk)
            print(f"\r  {n / 1e6:7.1f} MB", end="", flush=True)
    print()
    return n


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(folder: Path) -> tuple[int, int, str]:
    """(files, bytes, sha256 of the sorted per-file sha256s) over the .dcm files of a folder."""
    files = sorted(folder.glob("*.dcm"))
    digests = sorted(sha256(f) for f in files)
    return len(files), sum(f.stat().st_size for f in files), hashlib.sha256("\n".join(digests).encode()).hexdigest()


def safe_extract_dcm(zip_path: Path, dest: Path, max_bytes: int) -> None:
    """Extract only plain *.dcm members with simple names; refuse paths, links and oversize archives."""
    total = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not DCM_NAME.match(name):
                continue  # e.g. TCIA's LICENSE text file; its terms are recorded in SOURCES.md
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"{zip_path.name}: symlink member {name!r}")
            total += info.file_size
            if total > max_bytes:
                raise ValueError(f"{zip_path.name}: unpacks to more than {max_bytes} bytes")
            with z.open(info) as src, (dest / name).open("xb") as out:
                shutil.copyfileobj(src, out, CHUNK)


def marker(folder: Path) -> dict | None:
    m = folder / ".fetched.json"
    return json.loads(m.read_text()) if m.exists() else None


def expected_digest(study: dict) -> str | None:
    return study.get("fingerprint") if study["kind"] == "tcia_series" else study.get("sha256")


def fetch(study: dict, out: Path) -> dict:
    """Download one study into out/<name>/ unless it is already there; returns what was checked."""
    folder = out / study["name"]
    done = marker(folder)
    want = expected_digest(study)
    if done and (want is None or done.get("digest") == want):
        print(f"{study['name']}: already here, skipped")
        return done
    if folder.exists():
        shutil.rmtree(folder)  # an incomplete or outdated earlier attempt

    with tempfile.TemporaryDirectory(dir=out, prefix=".tmp-") as tmp:
        tmp = Path(tmp)
        staged = tmp / study["name"]
        staged.mkdir()
        if study["kind"] == "tcia_series":
            url = f"{NBIA}/getImage?" + urllib.parse.urlencode({"SeriesInstanceUID": study["series_uid"]})
            print(f"{study['name']}: {study['collection']} {study['subject']}, {study['bytes'] / 1e6:.1f} MB")
            zip_path = tmp / "series.zip"
            # A zip of DICOM is never larger than its contents by more than headers; 10% + 1 MB is ample.
            download(url, zip_path, int(study["bytes"] * 1.1) + CHUNK)
            safe_extract_dcm(zip_path, staged, study["bytes"])
            files, nbytes, digest = fingerprint(staged)
            if (files, nbytes) != (study["files"], study["bytes"]):
                raise ValueError(f"{study['name']}: got {files} files / {nbytes} bytes, "
                                 f"expected {study['files']} / {study['bytes']}")
        elif study["kind"] == "file":
            print(f"{study['name']}: {study['collection']} {study['subject']}, {study['bytes'] / 1e6:.1f} MB")
            path = staged / study["filename"]
            nbytes = download(study["url"], path, study["bytes"])
            if nbytes != study["bytes"]:
                raise ValueError(f"{study['name']}: got {nbytes} bytes, expected {study['bytes']}")
            files, digest = 1, sha256(path)
        else:
            raise ValueError(f"{study['name']}: unknown kind {study['kind']!r}")

        if want is None:
            print(f"  NOT PINNED: digest {digest} (pin it in STUDIES)")
        elif digest != want:
            raise ValueError(f"{study['name']}: digest {digest} does not match the pinned {want}")
        info = {"name": study["name"], "files": files, "bytes": nbytes, "digest": digest,
                "source": study.get("url") or study["series_uid"]}
        (staged / ".fetched.json").write_text(json.dumps(info, indent=2) + "\n")
        staged.rename(folder)  # appears only when complete and checked
    print(f"  ok: {files} file(s), {nbytes / 1e6:.1f} MB, checked")
    return info


def check_remote(study: dict) -> None:
    """--debug: ask the source for the size without downloading the images."""
    if study["kind"] == "tcia_series":
        url = f"{NBIA}/getSeriesSize?" + urllib.parse.urlencode({"SeriesInstanceUID": study["series_uid"]})
        with open_url(url) as r:
            got = json.loads(r.read(1 << 16))[0]
        files, nbytes = int(got["ObjectCount"]), int(float(got["TotalSizeInBytes"]))
        ok = (files, nbytes) == (study["files"], study["bytes"])
        print(f"{study['name']}: remote {files} files / {nbytes} bytes -> {'ok' if ok else 'CHANGED'}")
    else:
        req = urllib.request.Request(study["url"], method="HEAD", headers={"User-Agent": "avicennax-demo-fetch/1"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            nbytes = int(r.headers["Content-Length"])
        print(f"{study['name']}: remote {nbytes} bytes -> {'ok' if nbytes == study['bytes'] else 'CHANGED'}")


def sources_md(studies: list[dict]) -> str:
    total = sum(s["bytes"] for s in studies)
    lines = [
        "# Demo CT and MRI studies",
        "",
        "Public, de-identified studies for showing the experimental CT/MRI feature of AvicennaX. Research only:",
        "not for clinical use, and nothing the app says about them is a diagnosis. Re-create this folder with",
        "`python scripts/fetch_demo_studies.py` (it is git-ignored). Slice numbers count from 1 at the feet end",
        "(inferior), after sorting by slice position. Image left is patient right (radiological convention).",
        "",
        f"Total: {total / 1e6:.0f} MB in {len(studies)} studies. No account, login or click-through agreement is",
        "needed for any of them; TCIA asks users to follow its Data Usage Policy",
        "(https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/), which for these collections",
        "means the CC licence below and citing the data.",
        "",
        "Privacy, checked on 2026-12-22 with pydicom/nibabel header reads: every DICOM has PatientIdentityRemoved =",
        "YES, an empty birth date, institution, referring physician and accession number; PatientName is empty",
        "(LIDC) or the same public research code as PatientID (UPENN-GBM); study dates are shifted. Sex and age are",
        "kept in some files (the app must not store them anyway). Faces: the UPENN-GBM DICOM series have the face",
        "region blanked to zero (seen on the images and on a depth map from the front; the TCIA page does not say",
        "so in words), and AOMIC was defaced with pydeface (nose and mouth removed, Snoek et al. 2021). Chest CT",
        "includes no face.",
        "",
    ]
    for s in studies:
        src = s.get("url") or f"TCIA NBIA API, SeriesInstanceUID {s['series_uid']}"
        lines += [
            f"## {s['name']}",
            "",
            f"- What: {s['what']}",
            f"- Finding: {s['finding'] or 'see report'}",
            f"- Modality: {s['modality']}; size {s['bytes'] / 1e6:.1f} MB",
            f"- Source: {s['collection']}, subject {s['subject']}; {src}",
            f"- Collection page: {s['page']}",
            f"- Licence: {s['licence'][0]} ({s['licence'][1]})",
            f"- Cite: {s['citation']}",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="YAML with out_dir and/or studies, replacing the defaults")
    ap.add_argument("--out", type=Path, help="target folder (default: <main checkout>/demo/studies)")
    ap.add_argument("--only", nargs="+", help="names of the studies to fetch")
    ap.add_argument("--debug", action="store_true", help="only check that each source answers with the pinned size")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text()) if args.config else {}
    studies = cfg.get("studies", STUDIES)
    out = args.out or (Path(cfg["out_dir"]).expanduser() if cfg.get("out_dir") else default_out())
    if args.only:
        unknown = set(args.only) - {s["name"] for s in studies}
        if unknown:
            sys.exit(f"unknown study: {', '.join(sorted(unknown))}")
        studies = [s for s in studies if s["name"] in args.only]

    if args.debug:
        for s in studies:
            check_remote(s)
        return

    out.mkdir(parents=True, exist_ok=True)
    for s in studies:
        fetch(s, out)
    (out / "SOURCES.md").write_text(sources_md(cfg.get("studies", STUDIES)))
    print(f"done: {out} (licences and citations in {out / 'SOURCES.md'})")


if __name__ == "__main__":
    main()
