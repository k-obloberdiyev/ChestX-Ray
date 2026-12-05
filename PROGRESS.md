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

## Next: Phase 1, classifier module
Move `backend/core/ml/` (inference, preprocessing, Grad-CAM) into `src/cxr/classifier/`,
expose `predict(image_path)` and `gradcam(image_path, pathology)`, make the backend import
it, and add a regression test against stored outputs for the fixtures.
Phases 2 and 3 can run in parallel while MIMIC access is pending.
