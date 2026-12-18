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

## Phase 3: Evaluation harness (done 2026-12-05)
- `src/cxr/eval/metrics.py`: CheXbert F1 (micro/macro over 14 labels, micro/macro over the
  usual 5, per-label F1), RadGraph F1 (simple/partial/complete; partial is the headline),
  BLEU-4 and ROUGE-L as reference numbers only.
- `src/cxr/eval/results.py`: align prediction/reference JSONL by `study_id` (a mismatch is an
  error), append one row per run to `results/experiments.csv` (run, date, config hash, metrics).
- CLI: `python scripts/evaluate.py --pred p.jsonl --ref r.jsonl --run NAME --config CFG`.
- Done-when check, real models on 6 synthetic reports: identical -> every metric 1.0;
  shuffled -> CheXbert micro-14 0.0, RadGraph partial 0.0, BLEU-4 0.015, ROUGE-L 0.0.

Notes:
- `f1chexbert` 0.0.2 and `radgraph` 0.1.18 break on transformers 5 (`encode_plus` was removed),
  so the `[eval]` and `[vlm]` extras pin `transformers>=4.50,<5`. f1chexbert's own download
  passes `force_filename`, which current huggingface_hub ignores, so the weights never reach the
  path it loads from; `CheXbertLabeler` downloads them there itself. All CheXbert weights load
  (checked by hand: no missing or unexpected keys).
- PEFT 0.22 warns it will drop transformers < 5.6 in v1.0. When that lands, either keep
  PEFT < 1.0 or move the eval scorers to their own environment.
- Weights live in the user cache: ~1.2 GB CheXbert, ~0.9 GB RadGraph. The real-model test runs
  only when they are present.
- `f1chexbert` turns off Python warnings process-wide when imported; expect a quieter log.
- Macro F1 counts a label absent from both reports as agreement (zero_division=1), which
  inflates macro F1 on tiny sets; on a real test split every label has support.

## Phase 4: Zero-shot baseline (code done 2026-12-05; GPU runs pending)
- `src/cxr/vlm/infer.py`: templates -> Gemma chat messages with 1-2 images, batched greedy
  generation (left padding), bf16 or 4-bit NF4 loading, output parsing (markdown-tolerant;
  BOXES JSON validated, malformed boxes dropped).
- `configs/vlm.yaml`; prompts `configs/prompts/{current,prior,boxes}.txt` (image positions are
  the `<current_image>` / `<prior_image>` markers; no prior -> a short note instead).
- CLI: `python scripts/run_baseline.py --prompt current|prior|boxes --data <test.jsonl> --dataset mimic`;
  `--debug` runs 2 samples on CPU. Same seeded 500 studies for every prompt.
- Tests run end to end on CPU with `trl-internal-testing/tiny-Gemma3ForConditionalGeneration`.

**To finish Phase 4 (on the GPU, yourself):** accept the MedGemma 1.5 terms, `hf auth login`,
`pip install -e ".[dev,vlm]"`, then for each prompt run `run_baseline.py` and
`evaluate.py --run zs-<prompt> --config configs/vlm.yaml`, and read 20 outputs next to their
references. The box format MedGemma actually emits is unverified: if `with boxes` stays at 0,
look at a few `raw` outputs (IU X-ray only) and adjust `boxes.txt` / `_parse_boxes`.

## Phase 5: QLoRA fine-tune (code done 2026-12-05; GPU run pending)
- `src/cxr/vlm/train.py`:
  - `ReportCollator`: the same prompts as the baseline, plus the target
    "FINDINGS: ...\nIMPRESSION: ...". Labels are masked to the assistant turn, so loss is only
    on the report and on `<end_of_turn>`; prompt, image tokens and padding are -100.
  - `add_lora`: LoRA on the language model's attention and MLP projections only (the vision
    tower and projector stay frozen).
  - `ValidationCallback`: every N steps it generates on validation studies, scores CheXbert F1
    and keeps the best adapter in `<output_dir>/best`. The log goes to `val_log.jsonl`.
  - `build_trainer`: TRL `SFTTrainer` with our collator. It never truncates (that could cut
    image tokens) and saves no step checkpoints.
- `configs/train.yaml`: r 16, alpha 32, LR 2e-4 cosine, effective batch 16, 1 epoch, NF4 4-bit,
  gradient checkpointing. Each choice is explained inline.
- CLI: `python scripts/train.py --train <train.jsonl> --val <validate.jsonl> --dataset mimic`.
  `--debug` runs 2 CPU steps on the tiny model and scores by ROUGE-L.
- Tests check label masking, LoRA placement, two real optimizer steps that move the adapters,
  and best-adapter saving. On CPU, about 45 s.

**To finish Phase 5 (on the GPU, yourself):**
1. Run `train.py` with the default `max_train_samples: 2000`. Check that loss falls and
   `val_log.jsonl` shows CheXbert F1 rising above the zero-shot `prior` baseline.
2. Set `max_train_samples: null` for the full run.
3. Generate on test with the best adapter:
   `run_baseline.py --prompt prior --adapter <output_dir>/best ...`. It uses the same seeded
   500 studies as the zero-shot runs.
4. Evaluate with `--run ft-prior`.

Paste back only the loss and metric numbers or a stack trace.

## Phase 6: Hybrid consistency layer (code done 2026-12-05; your runs pending)
- `src/cxr/hybrid/consistency.py`:
  - Maps the classifier's 18 labels to the 11 CheXbert labels both models name
    (`configs/hybrid.yaml`).
  - Fits per-label thresholds with Youden's J against CheXbert labels of the reference reports,
    on validation only. A label with fewer than 10 positives keeps 0.5, torchxrayvision's own
    operating point.
  - `check()` gives flags in both directions, most confident first, each with a reason:
    "classifier sees X, draft doesn't" and "draft says X, classifier doesn't".
  - `classifier_hint()` puts the scores into the new `prior_hint` prompt.
  - `summarize()` reports flag precision (the reference sides with the classifier) and error
    recall (draft errors that got a flag).
- Scripts, each with `--debug`:
  - `score_classifier.py` adds `classifier_scores`, and with `--hint` also `classifier_hint`.
  - `fit_thresholds.py` refuses a file with "test" in its name.
  - `check_consistency.py` writes flags per study and prints the summary.

**Your runs (after Phases 2 and 4):**
1. Score validation: `score_classifier.py --data <validate.jsonl> --dataset mimic`.
2. Fit thresholds: `fit_thresholds.py --data outputs/hybrid/validate_scored.jsonl`.
3. Score test with hints: `score_classifier.py --data <test.jsonl> --dataset mimic --hint`.
4. Check a baseline: `check_consistency.py --pred <preds> --data outputs/hybrid/test_scored.jsonl`.
5. Optional, the hint ablation: `run_baseline.py --prompt prior_hint --data outputs/hybrid/test_scored.jsonl`,
   then evaluate it as `zs-prior_hint` against `zs-prior`.

Watch the share of studies flagged. Youden's J favours sensitivity on rare labels, which can mean
many flags. If most studies are flagged, raise `min_positives`, or later move to a cost-weighted
threshold set from the radiologist review.

## Phase 7: Web app integration (code done 2026-12-05)
- Backend:
  - `backend/services/draft_service.py`: `ReportDrafter` loads MedGemma (+ the Phase 5 adapter
    when `outputs/checkpoints/medgemma-lora/best` exists) and CheXbert once at startup.
  - Any load failure becomes a status reason, never a crash. Without the VLM, the endpoint
    still returns classifier scores.
  - A second zero-shot pass with the boxes prompt, adapter switched off, supplies boxes.
  - Endpoints: `POST /api/draft` (current, optional prior, indication, prior report; login
    required, nothing stored) and `GET /api/draft/status`.
- `configs/app.yaml`: `vlm_enabled` (default off), `prompt`, `box_pass`, `flags_enabled` and the
  draft notice. `AVICENNA_VLM=1` turns the VLM on for one run; `AVICENNA_VLM_MODEL` overrides the model.
- Frontend: a new "Draft report" tab (`DraftView.jsx`, uz/ru/en) with:
  - a fixed "DRAFT – not for clinical use" banner;
  - current and prior upload, indication and prior report;
  - the draft (click a sentence to highlight its box, or a box to highlight its sentences);
  - an edit/copy mode;
  - a Grad-CAM selector over all 18 pathologies;
  - consistency flags and classifier scores with threshold markers.
- Checked:
  - Tests on the tiny Gemma with a fake labeler: degraded mode, auth, bad image and failed load.
  - A live uvicorn run with the tiny VLM and real CheXbert.
  - Headless-Chrome screenshots of the page, including box and sentence highlighting with a
    stubbed report.

**Your check (GPU machine):**
1. Run `AVICENNA_VLM=1 uvicorn main:app`.
2. Open the Draft report tab with an IU X-ray pair. Expect startup to take a minute or two.
3. Confirm the draft reads sensibly and the boxes sit on the right anatomy.
4. Watch generation time with `box_pass: true`.

## Phase 8: Review packet and write-up (code done 2026-12-05; review and numbers pending)
- `scripts/export_review.py` builds a blinded packet from public data (IU X-ray only; the
  `--dataset` choice allows nothing else):
  - `index.html` with the images copied next to it;
  - each case shows one draft per system as Draft A/B in a seeded random order, plus flags;
  - `ratings.csv` for the reviewer and `key.csv` (case/draft to study and system), kept back.
- `configs/review.yaml` sets the 7-column rating scale, 50 cases and the reference report hidden.
- `scripts/review_summary.py` joins ratings with the key and reports, per system:
  - mean rating and acceptable rate;
  - significant errors;
  - missed and false findings;
  - correct prior comparison;
  - how often the flags were useful.
- README: a "Draft-Report Research Pipeline" section (architecture, pipeline, results tables to
  fill in, limitations).

**Your items:**
1. Produce IU X-ray predictions for the zero-shot and fine-tuned systems.
2. Export a packet: `--pred zs ft --flags ...`.
3. Give the reviewer `index.html`, `images/` and `ratings.csv`, but never `key.csv`.
4. Run `review_summary.py` on the returned form.
5. Fill in the README tables from `results/experiments.csv`, `check_consistency.py` and the summary.

IU X-ray has no dates, so its `prior_comparison` column will be "na". Prior comparison can only be
judged on MIMIC, and only by a reviewer with MIMIC credentials.

## Next
All roadmap phases are written and tested on CPU. What remains needs your resources: MIMIC
access, the MedGemma terms, a GPU, and a radiologist (see "Your manual items" and each phase's
checks).

## Phase 9: Real VLM chat (Stage A code done 2026-12-13; Kaggle run pending)
Goal: a chat that looks at the X-ray, instead of pasting protocol text. Test first, then connect.
- `src/cxr/vlm/chat.py`, `configs/chat.yaml`, `configs/prompts/chat.txt`: conversation with the image in
  every call, short history, streamed answers that can be stopped, English first and then translated.
- `scripts/chat_eval.py`: balanced yes/no questions on IU X-ray scored against its own labels, next to the
  DenseNet, plus a blank image and open answers in English, Uzbek and Russian.
  - The question is the same for every image and half the answers are "yes", so a model that ignores the
    picture scores 0.50. This replaces the planned image-swap test.
  - It uses the "train" split: nothing is trained on IU X-ray, and "test" stays untouched.
- `notebooks/kaggle_chat_test.ipynb`: runs it on a free Kaggle GPU with public images only. Dry-run here with
  the tiny model and a fake Kaggle folder; not yet run on Kaggle or with the real MedGemma.

**First Kaggle run (2026-12-18, MedGemma 1.5 4B zero-shot, T4, IU X-ray train split, 20 + 20 X-rays per
finding):** results in `results/chat_eval/medgemma-1.5-4b-it/`. Balanced accuracy, 0.50 = ignores the image:

| Finding | MedGemma | DenseNet* | MedGemma on a blank image |
|---|---|---|---|
| Pleural effusion | 0.90 | 0.90 | no |
| Cardiomegaly | 0.82 | 0.80 | no |
| Pneumothorax | 0.59 (finds 3 of 16) | 0.75 | no |
| Atelectasis | 0.50 (always "yes") | 0.72 | yes |
| Lung opacity | 0.53 (almost always "yes") | 0.65 | yes |
| Overall | 0.67 | 0.77 | |

*DenseNet saw this dataset in training, so its scores are optimistic. Margins are about +/-0.10.
- Open answers: fluent English but often "lungs clear" when the report has findings. It missed a moderate
  pneumothorax with rib fractures, and described a normal chest for a blank image.
- Uzbek is unusable: translation loops, and a direct Uzbek answer said fluid *is* present where its English
  answer said none. Russian through translation is readable, with some wrong anatomy terms.
- Bug to fix: a direct Russian answer leaked the model's hidden reasoning (`<unused94>thought ...`).
- Speed: about 5 s per short answer on one T4, asking one X-ray at a time (4 at once ran out of memory).

**Verdict:** good on large, obvious findings, not reliable enough to answer alone. Before Stage B, try
MedGemma 2 4B on the same test, and keep the classifier check as a hard requirement.

**Decision point:** Stage B (model server, `/api/xray-chat`, chat panel) starts only if the scores and the
answers look good enough to pay for a GPU.
