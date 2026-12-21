# Which models for chest CT and brain MRI?

Web research only, 2026-12-22; nothing was run. Most 2026 papers below are unreviewed preprints with their own
protocols. Companion to `docs/CT_PLAN.md`, `docs/MRI_PLAN.md` and `docs/VOLUME_DESIGN.md`.

## Decision for the demo (3 days, one 24 GB GPU)

| | Model that answers | Independent check | Shown as |
|---|---|---|---|
| **Chest CT** | MedGemma 1.5 4B, the model the app already uses: up to 85 axial slices, 3 windows in the colour channels | none ready; the MONAI nodule detector is the candidate (`docs/CT_PLAN.md`) | "Experimental - not validated" |
| **Brain MRI** | MedGemma 1.5 4B, axial FLAIR (or T2), about 20-32 slices | none ready; the Raidionics FLAIR tumour model is the candidate | "Experimental - not validated" |

Why not a newer model now: MedGemma 1.5 needs no new framework, server or download, and it is the only one with an
independent brain MRI result. Stretch goal, only if a pod test passes: NV-Reason-CT as a second CT engine.
**Do not claim CT report quality**: an independent study scored MedGemma 1.5's CT reports below a report taken from
the wrong patient (below).

## Chest CT models

| Model | Input | Published results | Licence | Fits 24 GB? |
|---|---|---|---|---|
| **MedGemma 1.5 4B** | up to 85 axial 2D slices, 896 px, R -1024..1024 / G -135..215 / B 0..80 HU ([report](https://arxiv.org/html/2604.05081v2)) | CT-RATE macro F1 27.0; 61.1 macro accuracy on 7 conditions, private data ([card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1.5)); reports macro F1 17.8, below a wrong-patient report at 19.0 ([independent](https://arxiv.org/html/2612.18892v1)); CT-SpatialVQA 38.2 ([paper](https://arxiv.org/html/2605.08787)) | HAI-DEF terms | yes, in use |
| **NV-Reason-CT** (NVIDIA, Sept 2026) | true 3D: NIfTI in HU, chest or abdomen, 2 mm, 192 cube crop | CT-RATE macro F1 0.614, AUROC 0.871 ([card](https://huggingface.co/nvidia/NV-Reason-CT)); 60.0, best of 11 in the independent study, but never gives sizes | OpenMDW-1.1 (permissive), card says research and education only | probably (4.7B, bf16); not verified; needs `trust_remote_code` |
| **MedGemma 2** E4B / 26B-A4B (Dec 2026) | ordered slices, 3 windows, 70 or 140 tokens per slice | no CT results published ([card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card)) | HAI-DEF | E4B yes (about 16-18 GB, estimated); needs transformers 5.10+, so a separate server venv |
| CT-CHAT | 3D CT-CLIP + Llama 3.1 | CT-SpatialVQA 43.7 (best there); reports 17.3 | CC BY-NC-SA | no (A100) |
| M3D-LaMed, RadFM, Merlin | 3D | CT-SpatialVQA 28.9-31.5 | mixed | - |

Also of note: the independent study found a fixed template with no language model (53.0) beats 9 of 11 published
systems ([2612.18892](https://arxiv.org/html/2612.18892v1)). Only NV-Reason-CT and FORA beat it; FORA has no public
weights we could confirm.

## Brain MRI models

- **MedGemma 1.5 4B:** 64.7 macro accuracy on 10 unnamed head, abdomen and knee conditions (private data, card).
  Independent glioma test ([UCSF-PDGM-VQA](https://arxiv.org/html/2605.17140)): 63.6% with up to 23 slices, 55.4%
  with one, 43.4% on a black image; best model tested; a neuroradiology fellow scored about 88%. The right answer was
  option A 84.7% of the time, which flatters models that favour A.
- **[BrainTRACE v2](https://arxiv.org/html/2612.27086)** (2026 benchmark): 36.7-61.6% on fixed slices. The strongest
  models flagged 87-98% of abnormal studies but called only 7-30% of normal studies normal: **they over-call disease.**
  Adding tools (segmentation, measurement) raised report pass rates to 58-74%, which supports a VLM plus checker.
- **MedGemma 2 E4B:** lists volumes as input, no MRI results, transformers 5.15+.
- BrainGPT is for brain CT; RadFM and M3D publish no brain MRI scores we could find.

## Brain MRI checkers and tools

| Tool | Input | Output | Accuracy | Licence |
|---|---|---|---|---|
| **Raidionics FLAIR tumour model** ([paper](https://arxiv.org/html/2512.17566v1)) | FLAIR only | mask, so a lesion volume | Dice 0.91 glioma, 0.89 meningioma, 0.80 metastasis; finds tumour in 91-100% of tumour scans; 57 false positives in 81 tumour-free post-op scans | weights licence not stated |
| MONAI brats_mri_segmentation ([NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/monaitoolkit/models/monai_brats_mri_segmentation)) | 4 aligned sequences | mask | Dice 0.90 whole tumour | Apache 2.0 |
| WMH-SynthSeg ([FreeSurfer](https://www.freesurfer.net/fswiki/WMH-SynthSeg)) | any contrast | white-matter lesion map and volume | - | FreeSurfer dev build |
| DeepISLES ([NITRC](https://www.nitrc.org/projects/deepisles/)) | DWI + ADC | stroke mask | - | Apache 2.0; 17 GB Docker |
| HD-BET ([GitHub](https://github.com/MIC-DKFZ/HD-BET)) | any sequence | skull stripping, under 5 s on GPU | - | Apache 2.0, weights CC BY 4.0 |
| SynthStrip ([docs](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/)) | any contrast | skull stripping, under 1 min on CPU | - | MIT / CC BY 4.0 |

No ready-made model for bleeding on MRI was found.

## Pipeline rules that follow

- **Brain MRI privacy:** faces in MRI were matched to photos for 70 of 84 people
  ([Mayo Clinic, NEJM 2019](https://newsnetwork.mayoclinic.org/discussion/mayo-clinic-studies-patient-privacy-in-mri-research/)).
  Skull-strip (HD-BET or SynthStrip) before display, storage or the model. Until that is built, the demo uses only
  public studies that are already skull-stripped or defaced.
- **Brain MRI series:** axial FLAIR first, then T1 with contrast; percentile stretch (0.5-99.5); about 20-32 slices.
- **Test traps:** UCSF-PDGM is skull-stripped and IXI normals are not, so a model can tell them apart by
  preprocessing alone: process both the same way. The popular Kaggle 2D brain tumour set takes all its normal images
  from one other source and has near-duplicates between train and test: a smoke test only.
- **Always report** the black-image result and the normal-study result (specificity), because these models over-call.

## Longer term

1. NV-Reason-CT for chest CT reports; fine-tune it and add size measurement.
2. MedGemma 2 once Google publishes CT/MRI numbers (fewer tokens per slice, so more slices).
3. Raidionics (FLAIR) as the brain MRI checker, after its weights' licence is confirmed and its specificity measured
   on normal brains.

**Not verified:** MedGemma 2 memory and slice limits; NV-Reason-CT memory, speed and whether research-only wording
limits commercial use; the Raidionics, UCSF-PDGM, RadFM and BrainTRACE licences; IXI's CC BY-SA and the Kaggle
set's CC0 (secondary sources only); Google's MRI preprocessing (it publishes notebooks for CT only).
