# Brain MRI tumour check: model verdict (Part M, 2026-12-22)

What we need: an independent tumour finder for one uploaded brain MRI series (usually FLAIR or T1 with contrast),
on a laptop CPU in a few minutes, weights under 100 MB, licence fine for a non-commercial research demo shown to
investors. Research only: its output is a hint for MedGemma and the doctor, never a diagnosis.

## Verdict table

| Model | Input sequences | Weights licence | Size (weights) | CPU time (estimate, then measured) | Training data | Verdict |
|---|---|---|---|---|---|---|
| **Raidionics MRI_FLAIRChanges v1.3, one fold** ([paper](https://arxiv.org/abs/2512.17566)) | **FLAIR only** | **BSD-2-Clause** (Raidionics-models repo, which hosts the weights) | 94 MB per fold (ONNX); the release zip holds 5 folds, 436 MB, we fetch one member | 40-100 s wall, 2-4.5 min CPU (measured below) | about 5000 FLAIR: private glioma sets (Brigham, St. Olavs, LGG STAR) + **BraTS 2023/2024** (glioma, meningioma, metastasis, post-op) | **Use** (fold 0) |
| **Raidionics MRI_TumorCore v1.3, one fold** ([paper](https://arxiv.org/abs/2508.08916)) | **T1 with contrast only** | BSD-2-Clause (same repo) | 94 MB (one fold in the zip) | as above | 7171 T1c from 17 sources, incl. **BraTS 2023/2024**; patient-wise specificity only 39% in the paper | **Use** for T1c uploads |
| Raidionics MRI_LGGlioma / MRI_GBM v1.2 | FLAIR / T1c | BSD-2-Clause | 69 MB each, + 69 MB brain model (they crop to a brain mask) | similar | older, per-tumour-type models (2022) | Fallback only: older, need the brain model |
| Raidionics MRI_Brain v1.3 (brain mask for the official pipeline) | any one | BSD-2-Clause | 87 MB | ~20 s | - | Not fetched: our total would pass 100 MB per sequence; a cheap head mask stands in |
| MONAI brats_mri_segmentation | **4 aligned** (T1c, T1, T2, FLAIR) | Apache 2.0 (bundle), "an example, not to be used for diagnostic purposes" | not checked (one SegResNet) | not checked | BraTS 2018 (285 cases) | **No**: no supported 1-sequence path; zero-filling 3 channels is off-distribution |
| HD-GLIO / HD-GLIO-AUTO | 4 (T1, T1c, T2, FLAIR) | Apache 2.0 (code; weights not checked) | not checked | not checked | Heidelberg + EORTC-26101 | **No**: 4 sequences |
| nnU-Net BraTS models, BraTS orchestrator (BrainLes) | 4 | per algorithm | Docker images, not checked | GPU advised | BraTS | **No**: 4 sequences, Docker/GPU |
| TotalSegmentator MR | any | Apache 2.0, some tasks need a licence | - | - | - | **No**: no tumour class |

### Licence, plainly
- The Raidionics weights are published under **BSD-2-Clause** (copyright David Bouget, 2023). BSD-2 itself
  **allows commercial use**, keeping the copyright notice. A research demo to investors is fine; we must reproduce
  the licence notice where the weights are redistributed (we do not redistribute: `scripts/fetch_mri_model.py`
  downloads them from GitHub).
- Caveat for any future commercial product: part of the training data is BraTS 2023/2024, whose data terms are
  research-oriented, and Raidionics is not a certified medical device. Ask a lawyer before selling anything built on
  it. Not a blocker for this demo.

## Honesty rules for this checker
- **Our demo tumour (UPENN-GBM-00002) is very likely in BraTS 2021, and so in the BraTS 2023 glioma set these
  models trained on.** A hit on it is a sanity check that the wiring works, **never an accuracy number.** Never score
  a BraTS-trained model on BraTS (or UPENN-GBM, UCSF-PDGM or other BraTS sources).
- The paper reports 57 false positives in 81 tumour-free post-op FLAIR scans, and the T1c model 39% patient-wise
  specificity: **these models over-call.** Always report a normal-brain result next to a tumour result.
- Our normal demo (AOMIC sub-0001) is a T1w without contrast, neither FLAIR nor T1c: running either model on it is
  off-distribution, a smoke test only. A fair specificity check needs normal FLAIR / T1c brains outside BraTS
  (for example IXI has T2/PD, not FLAIR). For FLAIR it is measured below, on OpenNeuro ds004199; for T1c it is not.
- We run one fold, not the five-fold ensemble, and replace Raidionics' brain-mask model with a cheap head mask:
  our numbers are below the paper's.

## What is built

- `src/cxr/volume/tumour.py`: `find(series) -> list[dict]` in the contract shape (`kind: "tumour"`, `slice` = 0-based
  z of the largest-area slice, `slices` = [first, last], `center` [z, y, x] on that slice, `size_mm` = largest 3D
  diameter, `score` = mean probability inside the component, plus `volume_ml`). Largest first, at most 3.
  - Model chosen from the series description (FLAIR keywords first, then T1 post-contrast). Anything else (T2, DWI,
    plain T1, a NIfTI with no description) raises `TumourUnavailable`: **unknown, never "no tumour".** The same for
    a switched-off config, missing weights or missing onnxruntime.
  - Preprocessing follows the models' `pre_processing.ini`: crop the dark background, RAS layout, 1 mm, clip
    0-99.5th percentile, z-score of non-zero voxels; 160^3 patches, overlap 0.25 (8 patches for a head), maximum
    over overlaps, sigmoid, back to the series grid. Components under 1 ml (0.05 until it was scored on healthy people), on one slice, or wholly within 8 mm
    of the head surface are dropped.
  - A fresh ONNX session per call: onnxruntime keeps about 2-3 GB for a 160^3 patch while a session lives.
- `scripts/fetch_mri_model.py` (`--debug`, `--config`, `--only`, `--out`): downloads one 94 MB member of each
  release zip with HTTP range requests, checks the size, the zip CRC and the pinned sha256.
- `configs/volume.yaml` `tumour:` section; `onnxruntime` as a dependency (MIT, 22 MB wheel).
- Tests: `tests/test_volume_tumour.py`, a fake model and an in-memory zip, under 2 s, no weights or network.

## Demo run (sanity only, see the rules above)

Apple M5 laptop CPU, 16 GB, while other jobs loaded the machine (load average about 10), so times are pessimistic.
Slices are 0-based here (the viewer counts from 1).

| Study | Model | Items | Wall / CPU time | Peak RAM |
|---|---|---|---|---|
| brain_mri_tumour_flair (60 slices) | FLAIR | 1: slices 21-48, largest 34, centre on the patient's right, 106 mm, 195 ml, score 0.97 | 42 s / 130 s | 3.2 GB |
| brain_mri_tumour (T1c, 192 slices) | T1c | 1: slices 81-123, largest 102, patient's right, 61 mm, 40 ml, score 0.98 | 81 s / 255 s | 3.1 GB |
| brain_mri_normal (T1w, no description) | none | `TumourUnavailable` (not FLAIR or T1c), as intended | 0 s | 0.2 GB |
| brain_mri_normal, T1c model forced | T1c | none | 80 s / 256 s | 3.2 GB |
| brain_mri_normal, FLAIR model forced | FLAIR | 1 huge false positive: all white matter (bright on T1w), 509 ml | 100 s / 268 s | 3.3 GB |

The contact sheets show both tumour outlines on the known lesion (right temporal lobe and deep white matter;
SOURCES.md gives slices 24-48 of 60 for FLAIR and 85-123 of 192 for T1c, 1-based), with no other outline on the
sampled slices. **This is not accuracy:** the patient is very likely in the training data (BraTS). The forced FLAIR
run shows why the sequence gate matters: on the wrong sequence the model marks normal tissue.

## Scores of the check as the app runs it (2026-12-22)

`scripts/score_tumour_app.py`, rule fixed beforehand in `configs/mri_seg.yaml`: whole heads, our rim filter, marks of 1 ml
or more, at most 3. FLAIR model only.

| | Result |
|---|---|
| Healthy people with a false mark, tuning (Bonn ds004199) | 2 of 25 |
| Healthy people with a false mark, test, scored once | **4 of 60** (limit 6) |
| Patients of another hospital with the tumour marked (ReMIND, centre in it or within 10 mm) | **17 of 18** |
| Wrong marks in those patients | 1 in all 18 |

- The 18 were chosen because doctors had drawn a tumour on their FLAIR scan; the model may have seen patients of this hospital.
- A mark shows where to look. The size and volume are rough: on these patients the outline matched the doctors' only
  moderately (Dice 0.64, measured with a separate brain mask, `PROGRESS.md` Phase 14).
- **The T1C model is switched off** (`tumour.sequences`): its false alarms on healthy brains have not been measured.

## Not checked
- Small lesions (metastases under 1 cm), post-operative scans, non-axial or very thick-slice series.
- Whether series descriptions in real uploads name the sequence (Raidionics has a 42 MB sequence classifier we
  did not add).
- The five-fold ensemble and Raidionics' brain mask (both left out to stay under 100 MB per sequence).
