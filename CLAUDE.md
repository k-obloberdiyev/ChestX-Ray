# AvicennaX: radiologist-assist system for chest X-rays

## What this is
A FastAPI + React web app (AvicennaX) that is growing into a draft-report system:
MedGemma 1.5 4B (LoRA fine-tuned) drafts Findings + Impression with prior-study
comparison, and a torchxrayvision DenseNet-121 classifier acts as an independent
consistency check. Research only, not for clinical use. Every output is a draft for a
radiologist to edit, never a diagnosis.

- `backend/`, `frontend/`: the web app (also the demo for the roadmap; no Gradio).
- `src/cxr/`: the ML core, imported by the backend. `classifier/` (Phase 1), `data/` (2),
  `eval/` (3), `vlm/` (4-5), `hybrid/` (6).
- `configs/`: YAML for paths, model names, hyperparameters.
- `PROGRESS.md`: what is done, what is next.

## Hard rules
- NEVER read, print, cat or open MIMIC-CXR data, `outputs/`, `uploads/` or `chest_xray.db`.
  MIMIC lives outside the repo at `~/datasets/mimic-cxr` (path set in configs, never
  hard-coded). It is credentialed data and must not leave this machine.
- Claude runs scripts only on `tests/fixtures/` or IU X-ray. Any run that touches MIMIC is
  run by the user, who pastes back only stack traces and tensor shapes, never report text.
- Never change the official MIMIC-CXR train/val/test split. The test split is only for
  final numbers; pick checkpoints, prompts and thresholds on validation.
- No hard-coded paths or hyperparameters in `src/cxr/`: everything goes in `configs/*.yaml`.
- Every new module gets pytest tests that run on CPU in under 60 seconds.
- Every script has `--debug` (20 samples, CPU-safe) and `--config` flags.
- Ask before adding a dependency over 100 MB or changing the eval code.

## Stack
Python 3.11. Base: torch, torchxrayvision, fastapi, sqlalchemy, pyyaml (see pyproject.toml).
Evaluation: the `[eval]` extra (f1chexbert, radgraph, sacrebleu, rouge-score); in `[dev]` too.
GPU machine only: the `[vlm]` extra (transformers, peft, trl, accelerate, bitsandbytes).
transformers is pinned <5 because the eval scorers break on 5.
Frontend: React + Vite. Experiments logged to `results/experiments.csv`.

## Commands
- Install: `uv pip install -e ".[dev]"` (add `vlm` on the GPU machine)
- Tests: `pytest -q`
- Lint: `ruff check src tests scripts`
- Classifier: `python scripts/classify.py --image <path> [--pathology P]`
- Dataset: `python scripts/build_dataset.py --dataset iu_xray|mimic [--debug]`
- Eval: `python scripts/evaluate.py --pred <jsonl> --ref <jsonl> --run NAME [--config CFG]`
- VLM baseline: `python scripts/run_baseline.py --prompt current|prior|boxes --data <jsonl> --dataset D [--adapter DIR]`
- Fine-tune: `python scripts/train.py --train <jsonl> --val <jsonl> --dataset D [--debug]`
- Hybrid: `scripts/score_classifier.py` (val, test --hint) -> `scripts/fit_thresholds.py` (val only)
  -> `scripts/check_consistency.py --pred <preds> --data <scored test>`
- Chat test: `python scripts/chat_eval.py --data-root <IU X-ray> --out <dir>` (on Kaggle:
  `notebooks/kaggle_chat_test.ipynb`)
- Review: `python scripts/export_review.py --data <jsonl> --dataset iu_xray --pred <a> <b>`, then
  `python scripts/review_summary.py --dir <packet>`
- App: `uvicorn main:app --reload` (serves the built frontend from `frontend/dist`);
  `AVICENNA_VLM=1` loads the model for draft reports and X-ray chat (settings in `configs/app.yaml`)
- Model on another machine: `python scripts/serve_vlm.py` there (localhost only), an SSH tunnel, then
  `AVICENNA_VLM_URL=http://127.0.0.1:8001 uvicorn main:app` here (steps in README.md)
- Frontend: `cd frontend && npm run dev` / `npm run build`

## Working style
- Start each task in plan mode and wait for my approval of the plan.
- Small commits, one feature each. Update PROGRESS.md at the end of a task.
- Explain non-obvious ML choices in a short comment. I want to learn, not just ship.
