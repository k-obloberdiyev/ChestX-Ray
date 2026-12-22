# CT lung nodule detector (experimental)

AvicennaX runs the MONAI `lung_nodule_ct_detection` bundle on every uploaded chest CT, in the background, and shows
its candidates beside the viewer ("Detector, experimental: can miss or over-call"). The study chat gets the
candidate slices as focus slices, and shows the detector's result beside MedGemma's answer to "Is there a lung nodule?", in
red when the two disagree. It finds **candidates**: it is not a diagnosis and nothing it says has been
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
   at least `min_score` (0.9), at most `max_items` (5), best first. The size is the mean box side in mm (LUNA16
   boxes are cubes whose side is the nodule diameter).

Before step 1 the scan is cut to the box around both lungs plus 15 mm (`lung_margin_mm`), under half of our demo CTs. When no
lungs are found the whole scan is searched. Patch size: the bundle's own 512 x 512 x 192.

`monai` must stay below 1.6: from 1.6 on it places the anchors differently, and every mark lands beside its nodule
(`tests/test_nodules.py` checks this).

## Speed

On a Kaggle CPU, inside the app: 6-8 minutes and 7-8 GB at the peak per demo CT (the whole scan took about 17 minutes and
12 GB). Not measured on a laptop. The run never blocks anything: the upload returns at once, the panel says "pending" and
polls every 4 s, and one detector runs at a time (`max_concurrent_runs`), so an MRI uploaded after a CT waits for it.
Results are saved with the study: **upload the demo scans beforehand.**

If memory runs out, `patch_size: [256, 256, 128]` needs under 4 GB but took 13-20 minutes. On the two demo CTs it gave the
same marks above the cut-off; it has not been scored, so the app keeps the bundle's size.

## Accuracy

Scored on the LIDC-IDRI scans that LUNA16, the training data, left out: 125 scans of 118 patients, 202 nodules (3 mm or
more, marked by at least 3 of the 4 radiologists). Code: `scripts/score_nodules.py`, rules: `configs/nodule_score.yaml`.
**The app runs the row in bold.** At most 5 marks per scan; 95% intervals by patient.

| Version | Nodules found | Wrong marks per scan | CPM (LUNA16's average over the whole curve) |
|---|---|---|---|
| First score, 2026-12-22, marks shifted by monai 1.6 | 87.6% (83.0-92.4) | 0.60 (0.45-0.77) | 0.925 (0.887-0.955) |
| Shift fixed, whole scan searched | 87.6% (82.8-92.6) | 0.54 (0.40-0.70) | 0.937 (0.902-0.963) |
| Shift fixed, only the box around the lungs searched | 87.6% (82.4-92.7) | 0.43 (0.31-0.57) | 0.943 (0.915-0.966) |
| **The same with a stricter cut-off, 0.9 instead of 0.5** | **87.1% (81.9-92.3)** | **0.23 (0.14-0.33)** | the same |

- **Why these scans were scored more than once.** The plan was once. Then the screenshots showed marks beside the nodules:
  monai 1.6 puts the anchors half a step further than the version the weights were trained with. That is a bug, so it was
  fixed (`monai<1.6`) and scored again. The lung box was added for speed and memory, before its score was
  known: it finds as many nodules as the whole scan with fewer wrong marks, though 12 instead of 10 of the 28 nodule-free scans
  get one (both at 0.5).
- **The stricter cut-off breaks a rule of the plan** ("the threshold stays 0.5 whatever the result"); the user
  approved it on 2026-12-23, after seeing both rows. How it was chosen (`scripts/fit_nodule_cutoff.py`): the highest one that keeps 99% of the nodules found at
  0.5. Each half of the patients is measured with the cut-off chosen on the other half (0.9 and 0.75), and the row above is
  that sum. Chosen on everybody it is 0.9, which the app uses. The rule was written after the first score had been
  seen, so the row may still be a little too good.
- Of the 28 scans without such a nodule, 7 still got a wrong mark (12 at 0.5). A mark is a place to look, not a finding.
- The app refused 5 more scans ("several slices at the same position"), so those got no answer at all.
- **New patients, but the same hospitals as the training data.** Another hospital's scans may score lower: our MRI models
  dropped a lot there, and a strict cut-off loses more nodules if the scores drop. Most of these scans have 3 mm slices.

Finding the nodule on our demo CTs would prove nothing: LIDC-IDRI-0001 is in LUNA16, the detector's training data, and
LIDC-IDRI-0189 very likely is too (not checked against the LUNA16 list).

## What is not checked

- Scans from other hospitals; contrast CT, low-dose screening CT and slices thicker than 3 mm on their own; children, or CTs that are not of the chest (the detector runs on every CT and may flag things outside
  the lungs).
- Coronal or sagittal uploads: the loader stores the series as uploaded; the detector assumes axial (z, y, x).
- Collapsed, fluid-filled or removed lungs: they are not air, so the lung box can leave part of them out. The scored scans
  were not checked for this.
