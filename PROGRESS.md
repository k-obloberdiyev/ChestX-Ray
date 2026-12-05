# Progress

Roadmap: Chest X-ray VLM Roadmap (Phases 0-8), built inside AvicennaX.

## Phase 0: Setup (done 2026-12-05)
- Python 3.11 env, `pyproject.toml` (replaces requirements.txt), ruff config
- `src/cxr/` package skeleton, `configs/classifier.yaml`
- `.claude/settings.json` blocks MIMIC, `outputs/`, `uploads/`, `chest_xray.db`
- Synthetic fixtures in `tests/fixtures/` and a DenseNet smoke test

### Your manual items
- [ ] CITI "Data or Specimens Only Research" course
- [ ] Request MIMIC-CXR-JPG on PhysioNet; unpack it to `~/datasets/mimic-cxr`
- [ ] Accept MedGemma terms on Hugging Face, then `hf auth login`
- [ ] Choose a GPU and test it with a 2-sample `--debug` run (Phase 4)

## Phase 1: Classifier module (done 2026-12-05)
- `src/cxr/classifier/`: `predict(image)`, `gradcam(image, pathology, out_path)`, plus the
  building blocks the web app uses (`preprocess`, `compute_cam`, `cam_to_image`, `overlay`).
- `backend/core/ml/*` are now thin adapters over `cxr.classifier`; model name and input size come
  from `configs/classifier.yaml`.
- CLI: `python scripts/classify.py --image x.png [--pathology P] [--out f.png]`, `--debug`.
- Tests: preprocessing equals torchxrayvision's reference exactly; regression against
  `tests/fixtures/expected_predictions.json` (regenerate with `tests/fixtures/make_expected.py`
  only for an intended change); Grad-CAM shape, crop and auto-selection.

**Behaviour change (intended):** the old app resized with cv2 bilinear and no center crop.
Bilinear downsampling without anti-aliasing shifted scores by up to 0.32 on the noisy fixtures
versus torchxrayvision's own pipeline (an area resize lands within 0.008), and non-square images
were squashed. The app now uses the reference pipeline, so its scores differ from before.
Grad-CAM auto-selection now follows the highest calibrated score (what the UI ranks first)
instead of the highest raw logit.

**Your check:** look at Grad-CAM overlays on a few real (IU X-ray) images and confirm they are
anatomically sensible. Synthetic fixtures cannot tell you that.

## Phase 2: Data pipeline (code done 2026-12-05; your check pending)
- `src/cxr/data/sections.py`: MIMIC report section parser (Indication / Findings / Impression,
  header aliases, trailing NOTIFICATION etc. excluded).
- `src/cxr/data/build.py`: frontal-only (PA > AP), one image per study, prior = same subject's
  latest strictly-earlier study, JSONL per split. Adapters for MIMIC-CXR-JPG (official split)
  and IU X-ray (Kaggle CSV release; seeded 70/10/20 split, no dates so no priors).
- `configs/data.yaml`; CLI `python scripts/build_dataset.py --dataset iu_xray|mimic [--debug]`.
- Tests on synthetic reports and fake metadata in `tests/fixtures/{mimic,iu_xray}`.

Notes:
- MIMIC-CXR-JPG has no reports. Download the reports zip from the MIMIC-CXR (DICOM) project
  page and unzip it into the `reports/` folder under the MIMIC root set in `configs/data.yaml`.
- A study with no usable report is dropped as a target but can still be a prior image
  (`prior_report` is then null).
- Claude's Bash is denied any command naming the real MIMIC folder or file names, so fixtures
  use generic file names (`tests/fixtures/data.yaml`). Keep it that way.

**Your checks:** download IU X-ray, run `python scripts/build_dataset.py --dataset iu_xray`, read
the counts, and look at 20 random records yourself. Do the same for MIMIC once access arrives
(run it yourself; never paste its records into Claude).

## Next
Phase 3 (evaluation harness) runs on any machine. Phases 4-5 need the MedGemma terms accepted,
`hf auth login`, and a GPU.

