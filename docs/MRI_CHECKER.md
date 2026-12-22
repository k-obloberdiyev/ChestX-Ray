# Brain MRI tumour check: model verdict (Part M, 2026-12-22)

What we need: an independent tumour finder for one uploaded brain MRI series (usually FLAIR or T1 with contrast),
on a laptop CPU in a few minutes, weights under 100 MB, licence fine for a non-commercial research demo shown to
investors. Research only: its output is a hint for MedGemma and the doctor, never a diagnosis.

## Verdict table

| Model | Input sequences | Weights licence | Size (weights) | CPU time (estimate, then measured) | Training data | Verdict |
|---|---|---|---|---|---|---|
| **Raidionics MRI_FLAIRChanges v1.3, one fold** ([paper](https://arxiv.org/abs/2512.17566)) | **FLAIR only** | **BSD-2-Clause** (Raidionics-models repo, which hosts the weights) | 94 MB per fold (ONNX); the release zip holds 5 folds, 436 MB, we fetch one member | about 1-3 min (measured below) | about 5000 FLAIR: private glioma sets (Brigham, St. Olavs, LGG STAR) + **BraTS 2023/2024** (glioma, meningioma, metastasis, post-op) | **Use** (fold 0) |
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
  (for example IXI has T2/PD, not FLAIR; OpenNeuro FLAIR sets exist): **not measured yet.**
- We run one fold, not the five-fold ensemble, and replace Raidionics' brain-mask model with a cheap head mask:
  our numbers are below the paper's.

## Demo run (sanity only, see the rules above)

Filled in after Phase 2 (below).
