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

## Phase 9: Real VLM chat (Stage A tested on Kaggle 2026-12-19; Stage B code done 2026-12-19, GPU run pending)
Goal: a chat that looks at the X-ray, instead of pasting protocol text. Test first, then connect.
- `src/cxr/vlm/chat.py`, `configs/chat.yaml`, `configs/prompts/chat.txt`: conversation with the image in
  every call, short history, streamed answers that can be stopped, English first and then translated.
- `scripts/chat_eval.py`: balanced yes/no questions on IU X-ray scored against its own labels, next to the
  DenseNet, plus a blank image and open answers in English, Uzbek and Russian.
  - The question is the same for every image and half the answers are "yes", so a model that ignores the
    picture scores 0.50. This replaces the planned image-swap test.
  - It uses the "train" split: nothing is trained on IU X-ray, and "test" stays untouched.
- `notebooks/kaggle_chat_test.ipynb`: runs it on a free Kaggle GPU with public images only.

**Kaggle runs (2026-12-18/19, zero-shot, T4, IU X-ray train split, 20 + 20 X-rays per finding).** Results in
`results/chat_eval/`. Yes/no is scored by forced choice: is "yes" or "no" more likely as the first answer word.
Text parsing scored MedGemma 2 near 0 only because it opens every answer with "Based on the provided chest X-ray".

| Finding | MedGemma 1.5: acc / AUC | MedGemma 2 E4B: acc / AUC | DenseNet*: acc / AUC |
|---|---|---|---|
| Pleural effusion | 0.90 / 0.93 | 0.78 / 0.90 | 0.90 / 0.98 |
| Cardiomegaly | 0.82 / 0.88 | 0.60 / 0.75 | 0.80 / 0.88 |
| Atelectasis | 0.50 / 0.79 (always "yes") | 0.60 / 0.79 | 0.72 / 0.79 |
| Pneumothorax | 0.59 / 0.68 | 0.50 / 0.69 | 0.75 / 0.83 |
| Lung opacity | 0.53 / 0.79 (always "yes") | 0.60 / 0.61 | 0.65 / 0.79 |
| Overall | 0.67 / 0.78 | 0.62 / 0.69 | 0.77 / 0.85 |

*DenseNet saw this dataset in training, so its scores are optimistic. 0.50 = ignores the image; margins about +/-0.10.
- MedGemma 1.5 reads the image better (AUC 0.78 vs 0.69). Its atelectasis and opacity answers rank X-rays
  well (AUC 0.79) but sit on the wrong side of 0.5: a per-finding cut-off fitted on validation would help.
- MedGemma 2 leans to "no": it catches about 1 in 3 findings. On a blank image it says "no", where 1.5 says
  "yes" to atelectasis and opacity. It obeyed "answer with one word" in 1 of 192 answers (1.5: all 192).
- Both missed a moderate pneumothorax in open questions, invented lines or clips, and described a normal
  chest for a blank image.
- Language: MedGemma 2's English-then-translate Uzbek is fluent and mostly correct; 1.5's Uzbek is unusable
  (loops, and one answer reversed the finding). Russian is readable from both, with a few wrong terms.
- Fixed: MedGemma 1.5's hidden reasoning (`<unused94>thought ...`) no longer reaches the answer.
- Practical: MedGemma 2 E4B needs 16 GB (two T4s), 280 image tokens (1120 ran out of memory) and transformers 5.

**Verdict:** neither model is reliable enough to answer alone; the classifier matches or beats both on every
finding. MedGemma 1.5 is the better image reader, MedGemma 2 the better Uzbek writer.

**Decision (2026-12-19):** MedGemma 1.5, with the classifier checking every answer.

### Stage B: chat in the app
- `src/cxr/vlm/serving.py`, `scripts/serve_vlm.py`: the model here or on a GPU machine, same interface. The
  server listens on localhost only and is reached through an SSH tunnel. A reply without its end marker is an
  error, so a cut-off answer is never shown as complete. Chat runs without the report adapter.
- `POST /api/xray-chat` (`backend/services/xray_chat.py`): English answer, then the check, then Russian.
  The draft page uses the same server.
- `check_answer` (`src/cxr/hybrid/consistency.py`): flags contradictions, lists high scores the answer does not
  mention, says "not checked" when there is nothing to compare. CheXbert does not recognise "fluid around the
  lungs", so `answer_terms` in `configs/hybrid.yaml` maps everyday wording to report terms first.
- `ChatPanel.jsx`: "X-ray" and "Protocols" tabs, stop button, warnings, English original, remote notice.
- Differs from the plan: no Uzbek answers (1.5 reversed a finding); the previous X-ray is sent only when the
  doctor ticks "compare", because only single images were tested.

Tested here with a scripted model server and the tiny model, in the browser and through `serve_vlm.py`.
**Not yet run with the real MedGemma inside the app:** that needs a GPU machine (steps in README.md).

**Known limits**
- The check cannot catch what both models miss: on study 3378 (moderate pneumothorax) the classifier scored 0.11.
- The classifier's cut-off is 0.5 for every finding until `fit_thresholds.py` has run on validation data, so
  expect false warnings.
- Next: a cut-off for MedGemma's own yes/no on atelectasis and opacity, fitted on validation X-rays.

## Phase 10: make every page work, and get ready for GitHub (2026-12-19)
Built by six agents, each in its own git worktree, then merged and tested together.
- **Security:** an encoded path (`/..%2f..%2f`) could download any file without login, the database included.
  X-ray images were public; they now use signed links that expire. `/predict`, `/analyze`, `/gradcam` need login.
- **Wrong input:** a DICOM file that is not a plain X-ray (MRI, CT, several frames) is refused. Before, it could
  get chest X-ray scores. 16-bit PNGs are no longer clipped to white, which had changed their scores.
- **Protocol chat:** a disease named in the question selects only its own protocol. Before, word overlap could
  return another disease's drugs (pleural effusion for pneumonia). With no protocol it says so.
- **Honest records:** no invented phone number or doctor name, no AI percentage beside a doctor's own diagnosis,
  no full card numbers, no accuracy claims on the plans page, and no fake upload progress steps.
- **Chat:** 20 ready-made questions in 8 groups (`configs/chat.yaml`), in uz/ru/en; the model always gets the
  English text. Questions with a fitted cut-off also show a tuned yes/no (`scripts/fit_chat_cutoffs.py`).
- **Pages:** all translated to uz/ru/en, usable on a phone, errors shown in the page instead of pop-ups.
- **MRI:** not now. Reasons, and a free first experiment, in `docs/MRI_PLAN.md`.

**Known limits**
- The Uzbek and Russian texts, and the protocol texts themselves, need checking by a native speaker and a clinician.
- The default admin password is public. There is no limit on login attempts. Any plan can be activated unpaid.
- Uploading through the API without age or gender still stores 40 / "Erkak".

## Phase 11: account security, tuned yes/no, polish (2026-12-20, branch `overnight-polish`, not pushed)
- **Tuned yes/no:** Kaggle run 13 finished. Cut-offs fitted on IU X-ray train, checked on 153 validation X-rays.
  Balanced accuracy, written answer -> tuned: cardiomegaly 0.89 -> 0.93 (n=44, gain borderline), atelectasis 0.55 -> 0.75 (n=64),
  lung opacity 0.50 -> 0.64 (n=80, still weak). Effusion did not improve; pneumothorax had no validation cases. Both dropped.
- **Accounts:** change-password dialog (logs out other devices), warning while the public default password is in use,
  15-minute wait after 5 wrong passwords (counted in memory, per address and email).
- **`python main.py`** now accepts connections from this computer only.
- **Uploads:** a new patient needs an age and a sex. They used to be stored as a 40-year-old man when missing, and the forms
  preselected "Male".
- **Pages:** file buttons follow the app's language, guide explains the X-ray chat.
- **Checked:** all tests, ruff, oxlint, build; pages in the browser with a stand-in model on synthetic X-rays.
- **Not checked:** the real MedGemma inside the app, a native speaker on the new Uzbek and Russian texts.

## Phase 12: close the other-scan gaps, CT plan (2026-12-21, branch `fix-modality-guard`)
- **Already done on 19 Dec:** DICOM files that are not plain X-ray (MRI, CT and others) or have several frames were refused.
  Now a test checks this on every upload route, not just the patient upload.
- **Fixed:** the draft report refused a CT or MRI as the current image but took one as the prior while the model was off.
  The prior is now checked first.
- **Fixed:** `/predict`, `/analyze` and `/gradcam` skipped the picture checks, so a photo or a blank page got chest scores.
- **Fixed:** a multi-page TIFF (a CT or MRI stack saved as one file) was read as its first page; now refused.
- **CT:** not now. Reasons and a free first test (lung nodule on LUNA16, checked by MONAI's detector) in `docs/CT_PLAN.md`.
- **Checked:** all tests, ruff. **Not checked:** anything in the CT plan was run; it is web research only.

## Phase 13, Part D: study chat about CT and MRI (2026-12-22, branch `ct-mri-study-chat`, experimental)
- **Built:** `src/cxr/vlm/volume_chat.py` (up to `chat.max_slices` = 24 slices, each image followed by
  "SLICE n of N" as in Google's CT notebook; CT in MedGemma's three HU windows, MR grey), the `chat:` section of
  `configs/volume.yaml` (CT and MRI questions in uz/ru/en), `configs/prompts/ct_chat.txt` and `mri_chat.txt`
  (cite "slice N", say what cannot be judged, no "abnormal" without a visible reason), and
  `GET /api/study-chat/status`, `POST /api/study-chat` (`backend/services/study_chat.py`).
- **Tuned yes/no:** only when `configs/volume_cutoffs.json` has an entry for the same modality, model, request
  fingerprint, `max_slices` and question; no such file exists yet (Part E fits it).
- **Checked:** tests with a fake model and a stand-in Study table, full suite, ruff. **Not checked:** the real
  MedGemma on CT or MRI slices, speed and memory at 24 slices.
### CT/MRI Part B: backend studies (2026-12-22, ct-mri work branch, experimental, off by default)
- `Study` table, files in `UPLOAD_DIR/studies/<study_id>/` (`volume.npy` int16 HU for CT / float16 MR, `meta.json`).
- `/api/studies` upload (streamed, capped, raw files deleted on every path), list, get, slice PNG, delete;
  `/api/patients/<id>/studies`; `/api/studies/status`. 404 unless `configs/volume.yaml: enabled: true`.
- Deleting a study or a patient removes the study folders after the commit.
- **Checked:** 26 tests on synthetic DICOM/NIfTI (`tests/test_studies_api.py`), full suite, ruff.
  **Not checked:** a real CT/MRI study, a browser upload of a large folder through uvicorn.

## Phase 13: the real MedGemma inside the app (2026-12-22, branch of `ct-mri`; GPU run blocked)
- `scripts/app_gpu_check.py` + `configs/app_gpu_check.yaml`: the app in one process under TestClient (startup
  included, so the model loads as under uvicorn), throwaway database, seeded admin login. Per IU X-ray: two uploads,
  a draft without and with a prior, 3 ready-made questions (describe, heart with the tuned yes/no, compare) in en and
  ru. Then the same through `serve_vlm.py` on 127.0.0.1 with `AVICENNA_VLM_URL`, the demo's setup. Records status
  codes, latency, model-side time to first text, GPU peaks (torch and nvidia-smi), events and answers.
- `--debug` (tiny model, CPU, fixtures) passes in both modes: every call 200, check/yes_no/translation all arrive.
  `tests/test_app_gpu_check.py` runs it (about 35 s).
- `notebooks/kaggle_app_test.ipynb`: the Kaggle run. **Not run yet:** a version pushed with the kaggle CLI cannot
  read notebook secrets ("Connection error" from the secrets service, also on the chat-test notebook that has
  HF_TOKEN ticked), so the gated model cannot download. Run it from the Kaggle editor instead.
- Kaggle's image is now Python 3.13 (our code is tested on 3.11).

## Phase 13, Part E: can MedGemma 1.5 see a nodule on CT or a tumour on brain MRI? (2026-12-22, code done; GPU run pending)
- **Built:** `scripts/volume_eval.py`, `configs/volume_eval.yaml`, `notebooks/kaggle_volume_test.ipynb`,
  `tests/test_volume_eval.py` (20 tests on synthetic volumes and the tiny model, about 40 s).
- **What it measures:** forced-choice P(yes) with the app's exact request (`cxr.vlm.volume_chat`: prompts, intro,
  "SLICE n of N", yes/no words), so the fitted cut-off is valid in the app. Chest CT "Is there a lung nodule?" on
  LUNA16; brain MRI "Is there a mass lesion in the brain?" on BraTS 2020 tumours vs IXI healthy brains.
- **Protocol fixed before any run:** seeded split; on the tuning set only, 3 wordings (the app's first), MRI series
  T2 or T1, then 8/16/24/32 slices; Youden cut-off on tuning; the chosen setting scored once on held-out with a
  bootstrap AUC interval, blank-volume and swapped-volume controls, an MRI source check, and time and GPU memory per
  slice count (40 slices timed only). Go: held-out AUC >= 0.75 and its interval above the controls; stop: < 0.65.
- **Data (attached Kaggle inputs, no download to this laptop):** LUNA16 parts 0-4 (445 scans, 311 with a nodule of
  3 mm or more, 134 without): tuning on part 1 (20+20), held-out on parts 0, 2, 3, 4 (100+100 of 250/106).
  BraTS 2020 (369 subjects) and IXI (489 subjects with both T1 and T2): 20+20 tuning, 100+100 held-out.
  Both brain sets are skull-stripped and go through the same crop, orientation and percentile stretch.
- **Checked on Kaggle (tiny model):** every dataset found and read, the split counts above, intensity and colour
  ranges alike for tumour and normal brains, the whole pipeline end to end. **Not run yet:** MedGemma itself, because
  a CLI-pushed kernel cannot read the HF_TOKEN secret. Start it from the Kaggle editor (first cell of the notebook).
