# Should AvicennaX add CT?

Research only, not for clinical use. Written 2026-12-21 from web sources; every claim links its source, and the
"Not verified" list at the end says what we could not check. Companion to `docs/MRI_PLAN.md`.

## 1. Recommendation

**Do not add CT to the app now.** Finish the X-ray work first: the real MedGemma has still not run inside the app
(PROGRESS.md, Phases 9 to 11). If you want CT later, start with **one free Kaggle test** and the same rule as MRI:
**no measured checker, no CT in the app.**

| First target | Open data | Labels | Licence and access | Fit |
|---|---|---|---|---|
| **Chest: lung nodule 3 mm or larger** (chosen) | [LUNA16](https://zenodo.org/records/3723295): 888 chest CTs from LIDC-IDRI with thin slices (2.5 mm or less), in 10 parts; part 0 is 6.8 GB | Nodule positions from 4 thoracic radiologists ([LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/)) | **CC BY 4.0**, free download from Zenodo, private Kaggle upload allowed | The only pairing we found where data and checker both allow commercial use. Chest, like the rest of AvicennaX. "Lung nodule" is one of Google's tested CT findings |
| Chest: 18 findings with reports | [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE): 25,692 scans with reports, 21.3 TB | 18 yes/no findings, read from the reports by a text model trained on 1,000 hand-labelled reports | CC BY-NC-SA 4.0 (non-commercial), gated, no redistribution | The best fit for report drafting, with a ready checker (CT-CLIP). Too big to copy; a subset can be streamed |
| Chest: pulmonary embolism | [RSNA PE](https://www.rsna.org/rsnai/ai-image-challenge/rsna-pe-detection-challenge-2020): more than 12,000 CT angiograms | Per exam, from more than 80 thoracic radiologists | Non-commercial, no sharing; use in place on Kaggle | A clear yes/no, but a contrast study our users may rarely have, and no ready checker found |
| Head: bleeding | [RSNA Intracranial Hemorrhage](https://atlas.rsna.org/cards/bd41bbe2-f161-4c19-841c-85d8b645e306): more than 25,000 exams | 5 bleed types, from more than 60 radiologists | Research-use agreement, non-commercial; use in place on Kaggle | A clear yes/no and on Google's tested list, but head CT shows the face, and no licensed ready checker found |

Why the nodule: it is one yes/no per study, the labels come from four specialists, the data is free to use, and a
ready-made checker was trained on the same data (section 2). The weakness: MedGemma sees at most 85 slices, so a
small nodule can fall between them. Stage 1 measures exactly that.

## 2. Why CT is not "X-ray with another model"

- **A study is hundreds of files.** A chest CT has one DICOM file per slice, often several series (thin and thick,
  lung and soft-tissue kernels), and 100 to 600 slices each. The upload must group files by series and sort them by
  position (`ImagePositionPatient`), not by file name.
- **Brightness does have units, but needs a window.** CT pixels convert to Hounsfield units (HU = raw x slope +
  intercept). A doctor looks through a window: lung, soft tissue, bone, brain. Our loader today stretches each image
  from darkest to brightest, which is right for X-rays and wrong for CT.
- **Reading differs.** The doctor scrolls through slices; findings are 3D (a nodule's size in mm, which lobe). Our 18
  chest X-ray findings, CheXbert and the Grad-CAM heatmap do not apply.
- **Size.** A study is tens to hundreds of MB. The app caps a file at 50 MB and reads it whole into memory.

**What MedGemma 1.5 supports.** From the [technical report](https://arxiv.org/html/2604.05081v2) (section 2.3.1):
- Up to **85 axial slices** per question, each resized to 896 x 896 and labelled "SLICE n". Longer studies are sampled
  at equal steps along the body, so on a 300-slice study it sees fewer than one slice in three.
- **Three windows packed into the colour channels:** red -1024 to 1024 HU (everything), green -135 to 215 HU (soft
  tissue), blue 0 to 80 HU (brain and blood). There is no lung window, which matters for small lung nodules.
- Slices are used only if they are axial, at most 512 x 512, evenly spaced, and at least 5.
- Google's notebook `notebooks/1.5/high_dimensional_ct_hugging_face.ipynb` in
  [google-health/medgemma](https://github.com/google-health/medgemma/tree/main/notebooks) shows the code. We could not
  open it (17 MB), so our preprocessing must be checked against it before any test.

**How well was it measured? Weakly.**
- **Google, private CT data:** 1,229 balanced yes/no questions on 7 findings (heart calcification, lung nodule, aortic
  aneurysm, kidney stone, tumour, appendicitis, bleeding). MedGemma 1.5 4B: **61.1%** accuracy; a coin gives 50%. The
  prompt included the patient's history, which may give part of the answer away.
- **Google, CT-RATE (chest, 18 findings):** macro F1 **27.0** (precision 34.2, recall 42.0). Google credits part of it
  to a "medical prior", that is, guessing what is common.
- **Independent, [CT-SpatialVQA](https://arxiv.org/html/2605.08787):** 38.2% on spatial questions ("which side?",
  "which lobe?"), below CT-CHAT's 43.7%. No text-only baseline.
- **No one reports a blank-image result for CT.** So we do not know how much of the 61% comes from the picture. Our
  X-ray test showed this matters: MedGemma described a normal chest for a blank image (PROGRESS.md).
- **No CT report-writing results are published.**
- [MedGemma 2](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) (December 2026) takes
  more slices per question (70 or 140 tokens per slice, against 256), but publishes **no CT numbers** and needs
  transformers 5.10 or later, which breaks our report scorers. Not an option until that is solved.

**Memory and time on a T4.** No one reports them. 85 slices are about 21,760 image tokens, against 256 for one X-ray.
Our X-ray chat already needed one image per batch to fit a T4 (`configs/chat.yaml`). Expect minutes per question,
and fewer slices than 85, on Kaggle's free GPUs. Stage 1 must measure this before anything else.

**Who checks it?** For X-rays, DenseNet does. For CT we found these, none yet run by us:
- **[MONAI lung nodule detector](https://github.com/Project-MONAI/model-zoo/tree/dev/models/lung_nodule_ct_detection)**
  (chosen): a 3D detector trained on LUNA16, mAP 0.852 on its held-out part 0. It outputs boxes with scores; the
  highest score gives a "nodule in this study?" probability. Code Apache 2.0; **the weights' licence is not stated**,
  so ask before any commercial use. It reads the whole 3D scan, not 85 slices, which makes it a real second opinion.
- **[CT-CLIP](https://github.com/ibrahimethemhamamci/CT-CLIP):** a score for each of CT-RATE's 18 findings, mean AUC
  about 0.73 zero-shot (secondary tables). Non-commercial. The natural checker if we ever draft full CT reports.
- **[TotalSegmentator](https://github.com/wasserth/TotalSegmentator):** organ outlines (Apache 2.0); its nodule, effusion
  and bleed tasks are called "less robust" and have no published scores. Useful for "which lobe?", not as a checker.
- Head bleeding: the strong RSNA competition solutions publish code but, as far as we found, no licensed weights.

## 3. What this means for our code

Surveyed 2026-12-21; line numbers will drift.

**Reuse as is:** `build_chat_messages` and `yes_probability` (`src/cxr/vlm/chat.py`) already take a list of captioned
images, so "SLICE 120, soft-tissue window" works; `youden_threshold` (`src/cxr/hybrid/consistency.py`); the model
server's interface (`src/cxr/vlm/serving.py`); login; the Kaggle notebook's design.

**Already safe:** `backend/utils.py` refuses any DICOM whose Modality is not plain X-ray, any multi-frame DICOM, and
(since 21 Dec 2026) any multi-page TIFF, on every upload route. CT support would widen that on purpose, never by accident.

**Must change:**
- **Upload:** one file per request (`DashboardView.jsx`, `/api/upload`), 50 MB cap checked after the whole body
  arrives (`backend/config/__init__.py`), no request-size limit in front of the app. CT needs a folder or zip upload
  streamed to disk, a per-study limit, and processing in a background job, not in the request.
- **Loading:** `_load_dicom` ignores `RescaleSlope`/`RescaleIntercept` and stretches min to max. CT needs HU and fixed
  windows.
- **Database:** `Scan` (`backend/database/models.py`) holds one image, one heatmap, one diagnosis. CT needs study and
  series records with modality, body part, slice count and spacing.
- **Models:** the classifier, heatmap and orchestrator are chest X-ray only (DenseNet at 224 x 224, 18 findings, text
  that says "18 patologiya").
- **Report and checks:** prompts, `configs/vlm.yaml` and `configs/hybrid.yaml` are tied to chest X-rays and CheXbert's
  14 labels. CT needs its own finding list or no flags at all.
- **Pages:** `ResultView.jsx`, `ArchiveView.jsx`, `DraftView.jsx` show one picture with an overlay. CT needs a slice
  viewer with a scroll bar, window presets and a series picker (for example [cornerstone3D](https://www.cornerstonejs.org/)).

**Privacy.** Today the app stores only pixels as PNG and reads no patient field from DICOM, which is good. A CT viewer
needs header fields (position, spacing, series), so keep a short allow-list and drop the rest, following the DICOM
de-identification profile (PS3.15). Text burned into images (scout views, dose pages) survives that and must be
removed or refused. **Head CT can show the face:** a 3D rebuild of the skin is recognisable, so head CT needs the face
removed too, not just the name. Another reason to start with chest.

## 4. Plan: each stage ends in a number and a decision

Fix the thresholds before each run. They are our proposals, not published standards.

| Stage | Work | Go | Stop |
|---|---|---|---|
| **0. Does it fit?** Free, Kaggle | Load MedGemma 1.5 on a T4; one LUNA16 scan with 85, 40 and 20 slices; Google's three windows, checked against its notebook | One question in under 3 minutes without running out of memory | It does not fit at 20 slices |
| **1. Can it see?** Free, Kaggle, public data, app untouched | MedGemma 1.5 as it is. "Is there a lung nodule?" on up to 100 scans with a nodule and 100 without; prompt and slice count chosen on part 1, scored once on part 0; forced-choice scoring as for X-rays. The same questions with a blank image and with another patient's scan | **AUC 0.75 or more**, and clearly above both blank and swapped | Below 0.65, or no better than blank. In between: one more try with other slices, on new scans |
| **2. Can we check it?** Kaggle | MONAI detector on the same part 0 scans (held out from its training), highest box score per study | AUC 0.85 or more | Below 0.80 |
| **3. Do they help each other?** | Run both; a chest radiologist reads 30 studies | Checker flags at least 60% of MedGemma's wrong answers and at most 30% of its right ones | Otherwise |
| **4. App, behind a switch** | Study upload, viewer, "chest CT only" guard, chat with the checker | Slice order and left/right right on every test study; every non-chest or non-CT file refused | Any mix-up |

AUC is the chance that a positive study scores higher than a negative one; 0.50 is a coin. Our X-ray chat averaged
0.78 on this kind of test. Google's 61% on balanced CT questions is roughly an AUC of 0.65 (our estimate), so **expect
Stage 1 to fail or be borderline.** That is still a useful, free answer.

## 5. Risks

- **A fluent wrong answer**, as with X-rays and MRI. Worse for CT, because the doctor cannot glance at 300 slices to
  check a sentence.
- **Unseen slices.** With 85 of 300 slices, a 5 mm nodule can fall between them. A "no nodule" answer means "none in
  the slices it saw".
- **Left and right.** Spatial questions score lowest in independent tests (above).
- **Licences.** LUNA16 is free to use, but CT-RATE, RSNA and CQ500 are non-commercial, while the app has a pricing
  page. The MONAI weights' licence is not stated.
- **Regulation.** MedGemma's [terms](https://developers.google.com/health-ai-developer-foundations/terms) require
  regulatory approval where it applies.

## 6. Decisions only you can make

1. Yes or no to Stage 1, and before or after finishing the X-ray work (we suggest after)?
2. Will AvicennaX stay non-commercial? If not, only LUNA16 (and the MONAI detector, once its weights' licence is confirmed) stays usable;
   CT-RATE, RSNA and CQ500 are out.
3. Which body part first: chest (fits AvicennaX) or head (bleeding; clearer yes/no, but faces)?
4. Can you find a radiologist to read 30 studies for Stage 3? If not, stop after Stage 2.
5. Do you accept the go/stop numbers above? Change them now, not after seeing results.

**Not verified:** the code of Google's CT notebook; memory and time on a T4; any blank-image CT result for MedGemma;
how many LUNA16 scans have no nodule (if part 0 has too few, take them from other parts); the MONAI weights' licence;
CQ500's licence on its own page; whether a private Kaggle upload counts as "redistribution" under CT-RATE and RSNA
terms; CT-CLIP's numbers in its original paper; Kaggle's current GPU and dataset limits.
