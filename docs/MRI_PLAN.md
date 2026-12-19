# Should AvicennaX add MRI?

Research only, not for clinical use. Every linked source was checked on 2026-12-19.

## 1. Recommendation

**Do not add MRI to the app now. Run one free Kaggle experiment: can MedGemma 1.5 tell from a knee MRI whether the
meniscus is torn?** Finish the X-ray work first: the real MedGemma has not yet run inside the app and the
classifier cut-offs are not fitted (PROGRESS.md, Phase 9).

| First target | Open data | Labels | Licence and access | Fit |
|---|---|---|---|---|
| **Knee: meniscal tear** (chosen) | [MRNet](https://stanfordmlgroup.github.io/competitions/mrnet/): 1,370 exams, 508 with a meniscal tear, 3 series each; 120 of them are a hidden test set | Yes/no per exam, from clinical reports; 3 radiologists for the hidden set only | Non-commercial; [apply for access](https://stanford.redivis.com/datasets/4a2c-4cpkzrn2c) | MedGemma was trained and tested on knees. No face in the image |
| Lumbar spine: narrowing | [RSNA LumbarDISC](https://arxiv.org/abs/2506.09162): 2,697 patients | Best: graded per disc level by specialists, but only once each in the training set | Non-commercial; on Kaggle | Spine is not among MedGemma's MRI training regions; two of three gradings use sagittal (side-view) images |
| Brain tumour | [Decathlon](https://ar5iv.labs.arxiv.org/html/1902.09063): 750 scans | Tumour outlines | CC BY-SA 4.0, the freest | Every patient has a tumour, so "is there a tumour?" cannot be tested without mixing in another source. Faces |

Why the meniscus: it is on Google's own list of tested MRI findings, and MedGemma was trained on **axial** (cross-section)
slices only. In the [MRNet paper](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699) the axial
series was the most useful of the three for meniscal tears. One yes/no per exam fits our Kaggle test.

## 2. Why MRI is not "X-ray with another model"

- **A study is a stack of stacks.** MRNet has 3 series per exam with 17 to 61 slices each (mean 31). A tear may show on
  only a few of them.
- **Brightness has no fixed meaning.** It changes with scanner and sequence, so each series must be normalised.
- **DICOM arrives as a folder.** Slices must be grouped by series and sorted by position, not by file name.
- **Reading differs.** The doctor scrolls and compares sequences, and reports go structure by structure. CheXbert and
  our 18 chest findings do not apply.

**What MedGemma 1.5 supports.** The [model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1.5)
lists 3D MRI as a feature. The [technical report](https://arxiv.org/html/2604.05081v2) shows it is not truly 3D: the
model gets up to 85 separate axial slices, each with its number. Training covered head, abdomen and knee.

**How well was it measured? Thinly.**
- Google reports 64.7% accuracy on balanced yes/no questions (a coin gives 50%). The data is private, the prompt
  included the patient's history, and there is no result per finding. The card says understanding of several images
  has not been evaluated.
- An [independent brain-tumour test](https://arxiv.org/html/2605.17140) gave MedGemma 1.5 63.6% with several slices and
  55.4% with one, against 43.4% with a black image. The
  authors warn that such models lean on the text instead of the picture.
- We found no public knee result. The [MedGemma 2 card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) gives no MRI result.

**Who checks it?** For X-rays, DenseNet does, ready-made. For knees we found code and published scores but no
official ready-made model, so we would train one. Until it exists and is measured, nothing can catch a wrong MRI answer,
so **no checker means no MRI chat in the app**. Brain has a ready-made
[tumour outliner](https://github.com/Project-MONAI/model-zoo/tree/dev/models/brats_mri_segmentation) (Apache 2.0), but it
learned only from tumour patients and needs four aligned sequences.

## 3. What this means for our code

**Reuse as is:** `build_chat_messages` and `yes_probability` in `src/cxr/vlm/chat.py` (they take any number of captioned
images, so "SLICE 5" works), `youden_threshold` in `src/cxr/hybrid/consistency.py`, the model server's interface
(`src/cxr/vlm/serving.py`), login, and the design of the Kaggle notebook.

**Must change:**
- `backend/utils.py`: reads one 2D image. **Gap today:** it ignores the DICOM "Modality" field. A synthetic one-slice MRI
  passed both upload checks, so the app would give it chest X-ray scores. Worth fixing even if MRI is never added.
- `backend/database/models.py`: `Scan` holds one image and one heatmap, with no modality, series or body part.
- `backend/services/inference_orchestrator.py`, `backend/core/ml/*`: every upload goes to the chest classifier.
- `src/cxr/vlm/infer.py`, `configs/vlm.yaml`, `configs/prompts/`: one current and one prior chest X-ray.
- `src/cxr/hybrid/consistency.py`, `configs/hybrid.yaml`: findings are tied to CheXbert, which reads chest reports.
- `ResultView.jsx`, `DashboardView.jsx`: one picture with a heatmap; no scrolling through slices.
- GPU memory: about 1 GB per image on a T4 (`configs/chat.yaml`), so slices must be encoded in small groups.

**New:** a series loader, per-series normalisation, slice selection, a knee checker, a slice viewer.

**Privacy.** DICOM headers carry names, IDs and dates. Today the app stores only the pixels as PNG, which is good, but
text burned into an image survives that. MRI needs some header fields (position, spacing, sequence), so keep a short
allow-list and drop the rest. Head MRI is harder: software matched
[70 of 84 people (83%)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7091256/) to their photos from the scan alone. There the face
must be removed too, not just the name. Another reason to start with knees.

## 4. Plan: each stage ends in a number and a decision

Fix the thresholds before each run. They are our proposals, not published standards.

| Stage | Work | Go | Stop |
|---|---|---|---|
| **1. Can it see?** Free, Kaggle, public data, app untouched | MedGemma 1.5 as it is. "Is there a meniscal tear?" on 100 exams with and 100 without, from MRNet's training split; axial series; scored by forced choice as for X-rays. A model that ignores the image scores 0.50 | **AUC 0.75 or more** (margin about +/-0.07) | Below 0.65. In between: one more try with other slices, on new exams |
| **2. Can we check it?** Kaggle | Train a small MRNet-style network; choose settings inside the training split; score once on the 120 public validation exams | AUC 0.80 or more (published: 0.847, range 0.780 to 0.914, on the hidden set) | Below 0.80 |
| **3. Do they help each other?** | Run both on those 120 exams; a knee radiologist reads 30 | Checker flags at least 60% of MedGemma's wrong answers and at most 30% of its right ones | Otherwise |
| **4. App, behind a switch** | Series upload, viewer, "knee MRI only" guard, chat with the checker | Slice order and left/right correct on every test study; every non-knee test file refused | Any mix-up |

AUC is the chance that an exam with a tear scores higher than one without. X-ray chat averaged 0.78 on this kind of test.
Google's 64.7% is roughly an AUC of 0.70 (our estimate), so **expect Stage 1 to be borderline or fail**. That is
still a useful, free answer.

**Before Stage 1:** apply for MRNet and read its agreement. [One paper](https://arxiv.org/abs/2508.14151) says it forbids
commercial use and redistribution; we could not read it, so check that a *private* Kaggle upload is allowed. If not, use
[KneeMRI](https://zenodo.org/records/14789903) (917 exams, 3.7 GB, CC BY-NC-ND 4.0). That would be a weaker test: a
different finding (ACL tear) on sagittal images, which MedGemma was not trained on.

## 5. Risks

- **A fluent wrong answer.** MedGemma 1.5 already described a normal chest for a blank image (PROGRESS.md).
- **Old, narrow data.** MRNet is one US hospital, 2001 to 2012. The published ACL model fell from 0.965 to 0.824 on
  Croatian scans (it used only one series there). Expect a drop on Uzbek scanners too.
- **Shared blind spots.** Report-based labels contain mistakes, and the checker would learn them.
- **Licences.** All three knee and spine datasets are non-commercial, while the app has a pricing page. MedGemma's
  [terms](https://developers.google.com/health-ai-developer-foundations/terms) require regulatory approval where it applies.

## 6. Decisions only you can make

1. Yes or no to Stage 1, and before or after finishing the X-ray work?
2. Will AvicennaX stay non-commercial? If not, these knee and spine datasets are out.
3. Will you apply for MRNet in your own name and accept its agreement?
4. Can you find a knee (musculoskeletal) radiologist for Stage 3? If not, stop after Stage 2.
5. Do you accept the go/stop numbers above? Change them now, not after seeing results.
6. Should the app refuse non-X-ray DICOM files now? We suggest yes.

**Not verified:** MRNet's agreement text and file size; the RSNA data's size and Kaggle rules; Kaggle's current GPU limits
(its pages did not load for us); how long Stages 1 and 2 take.
