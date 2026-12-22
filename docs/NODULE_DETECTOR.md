# CT lung nodule detector (experimental)

AvicennaX runs the MONAI `lung_nodule_ct_detection` bundle on every uploaded chest CT, in the background, and shows
its candidates beside the viewer ("Detector, experimental: can miss or over-call"). The study chat gets the
candidate slices as focus slices. It finds **candidates**: it is not a diagnosis and nothing it says has been
validated for clinical use.

- Code: `src/cxr/volume/nodules.py` (model + preprocessing), `backend/services/study_findings.py` (background run,
  `findings.json`, `get_findings`), `GET /api/studies/{study_id}/findings`, the findings panel in
  `frontend/src/components/StudyView.jsx`. Contract: `docs/ACCURACY_PLAN.md`.
- Settings: `findings:` in `configs/volume.yaml` (switch, pinned files, preprocessing, score threshold).
- Weights: `python scripts/fetch_models.py` (84 MB into the git-ignored `models/`; `--debug` shows the plan). Without
  them, or without `monai`, the panel is hidden and the API answers `unavailable`. `AVICENNA_MODELS_DIR` moves the
  folder (the tests point it at an empty one).

## Licence (checked 2026-12-22)

| What | Licence | Source |
|---|---|---|
| Bundle code, configs and weights (`models/model.pt`), v0.6.11, Hugging Face revision `5d768f48` | Apache-2.0, "Copyright (c) MONAI Consortium" | `LICENSE` and `docs/README.md` in https://huggingface.co/MONAI/lung_nodule_ct_detection (also in the MONAI model zoo, https://github.com/Project-MONAI/model-zoo) |
| Training data: LUNA16 | CC BY 4.0 | bundle `docs/data_license.txt`; https://luna16.grand-challenge.org/ |
| LUNA16's source: LIDC-IDRI | CC BY 3.0 | bundle `docs/data_license.txt`; https://www.cancerimagingarchive.net/collection/lidc-idri/ |
| `monai` package | Apache-2.0 | https://github.com/Project-MONAI/MONAI |

Verdict: **allowed** for this research demo. Apache-2.0 permits use, also commercial, with the licence and notices
kept; we do not redistribute the weights (they are downloaded from the source, `LICENSE` and `data_license.txt` come
with them). The CC BY data licences ask for attribution of LUNA16 and LIDC-IDRI (the citations are in
`docs/DEMO_STUDIES.md`). The bundle's metadata states its intended use as "an example, not to be used for diagnostic
purposes", which is how the app shows it.

## What runs (copied from the bundle's `configs/inference.json`)

1. Our volume is (z, y, x) = (feet to head, anterior to posterior, patient right to left). It is transposed to
   (x, y, z) and x and y are flipped, which is RAS, the bundle's `Orientationd(axcodes="RAS")`.
2. `Spacingd` to 0.703125 x 0.703125 x 1.25 mm (bilinear), the voxel size every LUNA16 scan was resampled to for
   training: the anchors are in voxels, so a nodule must be its training size in voxels.
3. `ScaleIntensityRanged` -1024..300 HU to 0..1, clipped.
4. RetinaNet (3D ResNet-50 + FPN, 3 anchor shapes), box selector score 0.02, NMS 0.22, at most 300 boxes, sliding
   window with 25 % overlap when the scan is larger than one patch. Float32 on the CPU; mixed precision on CUDA
   as in the bundle.
5. Boxes are clipped to the image, mapped back through both affines to our voxel grid, and kept when their score is
   at least `min_score` (0.5), at most `max_items` (5), best first. The size is the mean box side in mm (LUNA16
   boxes are cubes whose side is the nodule diameter).

Patch size: the bundle's own 512 x 512 x 192. A smaller patch would need less memory; whether it gives the same boxes
has not been measured.

## Speed

Not measured on a laptop CPU. The bundle's own figure is about 7 s per scan with mixed precision on an A100 GPU. The run
never blocks anything: the upload returns at once, the panel says "pending" and polls every 4 s, and at most one
detector runs at a time (`max_concurrent_runs`).

## Accuracy

Scored once, on 2026-12-22, on the LIDC-IDRI scans that LUNA16, the training data, left out: 125 scans of 118 patients,
202 nodules (3 mm or more, marked by at least 3 of the 4 radiologists). Nothing was tuned on them. Code:
`scripts/score_nodules.py`, rules: `configs/nodule_score.yaml`.

| As the app shows it (score 0.5 or more, at most 5) | Result | 95% interval |
|---|---|---|
| Nodules found | 88% (177 of 202) | 83-92% |
| Wrong marks per scan | 0.60 | 0.45-0.77 |
| LUNA16's average over the whole curve (CPM) | 0.925 | 0.887-0.955 |

- Of the 28 scans without such a nodule, 12 still got a wrong mark. A mark is a place to look, not a finding.
- The app refused 5 more scans ("several slices at the same position"), so those got no answer at all.
- **New patients, but the same hospitals as the training data.** Another hospital's scans may score lower: our MRI models
  dropped a lot there. Most of these scans have 3 mm slices.

Finding the nodule on our demo CTs would prove nothing: LIDC-IDRI-0001 is in LUNA16, the detector's training data, and
LIDC-IDRI-0189 very likely is too (not checked against the LUNA16 list).

## What is not checked

- Scans from other hospitals; contrast CT, low-dose screening CT and slices thicker than 3 mm on their own; children, or CTs that are not of the chest (the detector runs on every CT and may flag things outside
  the lungs).
- Coronal or sagittal uploads: the loader stores the series as uploaded; the detector assumes axial (z, y, x).
- The 0.5 display threshold was not tuned (tuning it on the demo scans would be tuning on training data).
