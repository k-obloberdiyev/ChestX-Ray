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

