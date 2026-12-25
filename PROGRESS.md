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

## Phase 13: CT and MRI, experimental (2026-12-22, branch `ct-mri`)
Chest CT and brain MRI for the hackathon demo, built as parts on separate branches against one contract
(`docs/VOLUME_DESIGN.md`). Model choice in `docs/MODEL_RESEARCH.md`: MedGemma 1.5 for both, because it is the
one model we already run; its published CT/MRI accuracy is low (about 61-65% on yes/no), so every screen says
"Experimental - not validated" and nothing checks its CT/MRI answers yet.
- **A, core (`src/cxr/volume/`):** DICOM series and NIfTI loading (recognised by content), series choice, CT
  windows (lung, mediastinum, bone; brain first for head CT), MR percentile stretch, MedGemma input (three HU
  windows packed into RGB, as in Google's CT notebook). Limits in `configs/volume.yaml`. Adds `nibabel`.
- **B, backend:** `Study` table; streamed upload to `/api/studies` (size and file count capped while reading,
  uploaded names never used as paths, raw files deleted on every path); stored as `volume.npy` + `meta.json`
  with no DICOM patient field; list, get, slice PNG, delete; `/api/patients/<id>/studies`.
- **C, frontend:** CT/MRI tab on the dashboard, `StudyView` (slice viewer: wheel, arrows, slider, window
  buttons), `StudyChat`, studies in the patient card and archive; uz/ru/en text. Hidden if the backend says off.
- **D, chat:** `POST /api/study-chat`, up to `chat.max_slices` (24) evenly spaced slices captioned "SLICE n of
  N"; ready-made questions; a tuned yes/no only when `configs/volume_cutoffs.json` matches the model, prompt
  and question exactly.
- **S, demo studies:** `scripts/fetch_demo_studies.py` downloads 5 public studies (LIDC-IDRI chest CT with a
  nodule and a near-normal one, UPENN-GBM brain tumour T1c and FLAIR, AOMIC normal brain) into `demo/studies/`
  (git-ignored); licences and slices to show in `docs/DEMO_STUDIES.md`.
- **App GPU check:** `scripts/app_gpu_check.py` + `notebooks/kaggle_app_test.ipynb` run the real MedGemma inside
  the app (local and through `serve_vlm.py`). `--debug` passes on CPU. **Not run on a GPU yet:** a Kaggle
  notebook pushed from the CLI cannot read the HF_TOKEN secret; it must be started from the Kaggle editor.
- **E, accuracy test:** `scripts/volume_eval.py` + `configs/volume_eval.yaml` + `notebooks/kaggle_volume_test.ipynb`:
  yes/no "lung nodule" on LUNA16 CT and "mass lesion" on BraTS tumours vs IXI healthy brains, sent exactly as the
  app sends it. Wording, MRI series and slice count are tuned on one split; AUC with a bootstrap interval is scored
  once on a held-out split, next to blank-volume, other-patient and dataset-source controls. Go: AUC >= 0.75 above
  both controls; stop: < 0.65. It writes the cut-off file the chat uses. Checked end to end on Kaggle with a tiny
  model only. It needs the HF_TOKEN secret, so it must be started from the Kaggle editor. Results: Phase 14.
- **Switch:** `configs/volume.yaml: enabled: true` for the demo; `false` hides the feature and every route 404s.
- **Checked:** full suite and ruff; `tests/test_study_flow.py` (an uploaded study is what the chat reads and
  the viewer shows); a browser run on a throwaway database: the 5 demo studies upload (133-slice CT in 0.5 s),
  the viewer scrolls and windows, slices match the source files, the chat says plainly when the model is off.
- **Not checked:** MedGemma's written answers on real CT/MRI slices, any review by a
  radiologist.

## Phase 14: our own MRI tumour model (2026-12-22, branch `mri-seg`, not in the app)
Plan and rules: `docs/MRI_MODEL_PLAN.md`. A 2.5D U-Net that outlines a glioma on one FLAIR series, trained on Kaggle on
UTSW-Glioma (CC BY 4.0). The model and its settings were fixed on the tuning people before the final test, which was run once.
- **Code:** `src/cxr/volume/segment.py`, `scripts/{prepare_mri_data,train_mri,score_mri}.py`, `configs/mri_seg.yaml`.
  Split fixed before training in `configs/mri_seg_split.json`: 496 train, 50 validation, 70 test patients.
- **Training:** 40 epochs; best validation Dice 0.901 (epoch 27, mean of 1 mm and 5 mm slices).
- **Tuning, same scoring for both models**, 50 validation patients and 25 healthy people (Bonn, skull removed by SynthStrip):

  | | Ours | Raidionics FLAIR (one fold) |
  |---|---|---|
  | Dice, 95% interval | 0.900 (0.871-0.925) | 0.908 (0.881-0.932) |
  | Tumours found | 50 of 50 | 50 of 50 |
  | False alarms on healthy people | 2 of 25 | 2 of 25 |
  | Smallest tumour reported | 0.5 ml | 1 ml |

  Raidionics was trained partly on BraTS 2023/2024. Neither its paper nor the UTSW page says whether UTSW patients were in
  there; if so, its score is a little too high.
- **Final test, run once:** 70 new UTSW patients and 60 healthy people (Bonn), the same for both models.

  | | Ours | Raidionics |
  |---|---|---|
  | Dice, 95% interval | 0.898 (0.877-0.917) | 0.906 (0.884-0.925) |
  | Tumours found (10% or more of it outlined) | 70 of 70 | 70 of 70 |
  | False alarms on healthy people | 3 of 60 | 3 of 60 |

  Ours is 0.009 lower per patient; the 95% interval (0.023 lower to 0.005 higher) includes no difference.
- **Decision: our model does not go into the app.** The rule fixed beforehand asks for a Dice of at least Raidionics', and
  it is lower, on our model's home ground. Whether Raidionics (Part M) goes in is the user's decision.
- **Another hospital, once:** 18 ReMIND patients with a mask drawn on FLAIR, several apparently already operated on.

  | | Ours | Raidionics |
  |---|---|---|
  | Dice, 95% interval | 0.563 (0.452-0.671) | 0.640 (0.528-0.738) |
  | Tumours found (10% or more of it outlined) | 18 of 18 | 17 of 18 |

  Ours is 0.077 lower per patient (95% interval 0.014-0.154 lower) and better in 6 of 18. Raidionics may have seen
  patients of this hospital in training. Both drop far below their UTSW scores: neither is reliable on other hospitals' scans.
  In ReMIND-094 SynthStrip cut away 31% of the tumour, so skull removal can hide tumour at the edge of the brain.
- **MedGemma 1.5 CT/MRI baseline, held-out set scored once** (`scripts/volume_eval.py`, 100 with and 100 without the
  finding; rules in `configs/volume_eval.yaml`):

  | | CT, lung nodule | MRI, tumour |
  |---|---|---|
  | AUC, 95% interval | 0.608 (0.527-0.685) | 0.975 (0.949-0.995) |
  | Another patient's slices (should be 0.5) | 0.521 | 0.518 |
  | At 50%: finds / clears | 6% / 96% | 8% / 100% |
  | At the tuned cut-off: finds / clears | 19% / 87% | 92% / 100% |
  | Verdict by the fixed rules | **stop** | **go** |

  The MRI number flatters it: tumours are BraTS and healthy brains IXI, so scans differ by more than the tumour. A question
  about metal implants, which should score 0.5, gave 0.713. The cut-off does not fit the app (skull removed, T2 only,
  8 evenly spread slices), so `configs/volume_cutoffs.json` is not added.
  **For the demo:** a "no" from MedGemma about a nodule or a tumour means little. On a Kaggle T4, 24 slices (the app's
  number) took about 108 s per yes/no question, 8 slices 35 s.

### Review of the stopped parts (own branches, not merged)
- **M, Raidionics check:** scans without contrast and "T1 FLAIR" went to the wrong model; now only a clear name is run.
  Smallest tumour raised from 0.05 to 1 ml: 0.05 gave a false alarm in 15 of 25 healthy people, 1 ml in 2. That was with
  SynthStrip in front; Part M's own rim filter has not been scored.
- **N, CT nodule detector:** monai 1.6 cannot be imported with torch 2.16, which also broke the findings page; both fixed.
  **First score** (`docs/CT_SCORE_PLAN.md`): 125 scans the detector never saw, 202 nodules: 88% found (95% interval 83-92%),
  0.60 wrong marks per scan (0.45-0.77); CPM 0.925 (0.887-0.955). It was made with a bug, see Phase 15.

## Phase 15: both finders in the app (2026-12-23)
The user chose to add the CT nodule finder and Raidionics for MRI. Both stay experimental: a mark is a place to look.
- **MRI (Raidionics, FLAIR only), exactly as the app runs it:** false alarm in 4 of 60 healthy people; 17 of 18 ReMIND
  tumours marked (`docs/MRI_CHECKER.md`). Other sequences get no answer, never "no tumour".
- **CT nodules** (`docs/NODULE_DETECTOR.md`): monai 1.6 shifted every mark beside its nodule; pinned below 1.6 and scored again.
  Only the area around the lungs is searched: 88% found, 0.43 wrong marks per scan. With a cut-off of 0.9 instead of the
  plan's 0.5, which the user approved: **87% found (82-92%), 0.23 wrong marks per scan (0.14-0.33)**; 7 of 28 nodule-free
  scans get a wrong mark. Same hospitals as the training data, so another hospital may score lower.
- **The detector checks MedGemma:** on "Is there a lung nodule?" and "Is there a mass lesion in the brain?" the chat shows the
  detector's result below the answer, in red when they disagree. MedGemma alone answers "no" to most of them.
- **Speed on a Kaggle CPU:** CT 6-8 minutes and 7-8 GB, FLAIR MRI about 1 minute and 4 GB. Results are saved, so upload the
  demo scans beforehand.
- **Demo:** use `brain_mri_tumour_flair` and `chest_ct_nodule`. "chest_ct_normal" still gets a mark.
- **Runs in Colab, not on the Mac** (the user's choice): `notebooks/colab_app.ipynb` installs everything, runs the finders on the
  demo scans, starts MedGemma and shows the app in the notebook. Tested on a Kaggle T4 without the token and with the tiny
  model: about 3 minutes; CT 6-13 s, FLAIR MRI 40-50 s, finders' peak 6.2 GB of GPU memory. Not tested: the window inside
  Colab, and whether the finders and MedGemma fit together on 15 GB. Colab's free plan forbids using mainly a web page.
- **Night of 2026-12-23, the real MedGemma 1.5 on one Kaggle T4** (official Kaggle weights, converted; no token needed):
  - **Speed:** a T4 only imitates bfloat16. The heavy multiplications now run in float16 and the rest stays in bfloat16
    (`src/cxr/vlm/fast.py`): the first word about 24 slices after 21-25 s instead of 105-116 s. Encoded slices are kept, so a
    follow-up starts after 8-15 s. X-ray answers 3-11 s, drafts 9-14 s. Peak 10.7 GB of 15 with everything loaded.
  - **Same answers:** P(yes) moved by at most 0.06 on 5 scans. The X-ray cut-offs still hold on the 188 validation questions:
    heart size and opacity unchanged, atelectasis one X-ray different, so `configs/chat_cutoffs.json` stays.
  - **Invented lists:** MedGemma loops ("a small nodule" on every slice). An answer or draft now ends at the repeat, and the chat
    says so. On brain MRI, "at most two sentences" kept 18 of 20 tumours and cut lesion statements from 3.5 to 1.4 per answer
    (tuning scans only). On chest CT no wording helped: without the detector it finds 10 of 20 with 6 false alarms of 20.
  - **Russian:** the old translation wrote "lung" for liver and "frontal" for parietal. Now sentence by sentence with a glossary; a
    sentence that lost a term, side, size, number or negation stays in English (about 1 in 4). It catches many mistakes, not all.
  - **Drafts:** "IMPRESSION:" in the middle of a line left the Impression empty; fixed.
  - **Still wrong sometimes:** it named only the wrong side for 3 of 18 tumours, and missed a left pneumothorax (the classifier
    flagged the conflict).
- **App checked page by page** in a real browser (3 languages, laptop and phone width). Fixed: demo patients had black pictures
  and invented scores, a failed analysis kept its image, cut texts, the password window ignored Escape, false claims in the printed
  report, two app names.
- **Evening of 2026-12-23, why brain MRI answers rambled:** the app asked for five sentences, but nothing enforced it.
  - **Fixed:** the ready-made brain MRI questions and the CT yes/no questions now end at a fixed number of sentences
    (`short_answer`, `short_answers` in `configs/volume.yaml`). On 40 tuning MRI scans: same tumours and sides, no more false alarms.
  - **Cause:** our long MRI instructions. Loops in 10 of 12 scans with them, 2 of 12 without; our speed-ups play no part.
    MedGemma's model card says it was not evaluated on several images or on long chats.
  - **Kept anyway.** On 20 tumours and 20 healthy brains never used before, asked "Is there a mass lesion?":

    | Instructions | Tumours found | False alarms | Right side named first |
    |---|---|---|---|
    | Long (in the app) | 18 of 20 | **0 of 20** | 12 of 20 |
    | None | 19 of 20 | 1 of 20 | 16 of 20 |
    | One short safety line instead | 19 of 20 | 3 of 20 | 17 of 20 |

    The rule, fixed before the run, allowed no extra false alarms. Without instructions it also names a diagnosis far more often.
  - **Still weak:** a typed "Describe the findings" found only 15 of 20 tumours and still loops (the chat stops it and says so),
    and the first side named is often wrong. Use the ready-made questions in the demo.
- **Draft reports scored on IU X-ray** (500 seeded test studies, zero-shot, Kaggle; tables in README.md): CheXbert micro-5 0.49, or 0.51
  with the classifier hint, against 0.00 for one fixed normal report. RadGraph and ROUGE-L do not beat that control (0.33 against 0.36).
  Flags with cut-offs fitted on validation: precision 16%, half of the draft errors caught. Some fitted cut-offs are near 0
  (pneumonia 0.01), so they are not used in the app, which keeps 0.5.
- **Disagreement warnings off (2026-12-25, the user's decision):** at the app's own cut-off of 0.5, 24% of 674 warnings were right on the same
  drafts. "The classifier scores it high, the draft is silent" was right in 17%, "the draft reports it, the classifier scores it low" in 75% (54 of 72).
  `flags_enabled: false`. The result page and the draft page show the main score first and the others behind a button.
- **Review form for a radiologist:** 30 IU X-rays from the test split with the app's drafts and marks, kept off GitHub. No review yet.
- **Not checked:** speed on a laptop; a radiologist's or a native speaker's review of the texts and translations.

## Phase 16: ready for the final (2026-12-25)
- **Safety points of the outside review, all in the app:** the protocol search is off (conflicting roflumilast doses, adult doses for a child),
  "TB is not checked" stands on every X-ray result, draft and printed report, no percentage next to a diagnosis, fonts and icons come with the app.
- **Who sees which patient:** a doctor only the ones they registered, an admin all (`backend/database/access.py`: one rule on every database read).
  With the rule switched off, 17 of its 19 tests fail. Each patient request writes a line to the server log, IDs only.
  Still missing before real patients: sharing between doctors, HTTPS, disk encryption, an outside security test.
- **CT overview question removed.** 18 chest CTs with the finder's marks given to the model, 11 with a nodule
  (the run stopped at 18 of 30: the GPU was full):

  | Wording | Looped | Nodule mentioned, scans with one | Without one |
  |---|---|---|---|
  | "What do you see in these CT slices?" (was in the app) | 16 of 18 | 4 of 11 | 0 of 7 |
  | "Is there a nodule or mass in the lungs? Then describe ..." | 3 | 3 | 0 |
  | "What do you see in the lungs (nodules, masses, ...)" | 0 | 2 | 0 |
  | "Report the chest findings ..." | 3 | 2 | 0 |

  The rule, fixed before the run: a new wording may not loop and may not miss more nodules. None passed. Typed general questions about a CT and
  "How big is it?" now get a fixed text of the app (`fixed_answers` in `configs/volume.yaml`); the model is not asked and never sees that text.
- **Full GPU:** the nodule finder needs 7-8 GB and MedGemma 9 GB, more than a 15 GB T4. The finder now tries again with a smaller window, and a question
  about a CT uploaded moments ago waits up to 20 s for its marks.
- **Colab:** a second "Run all" replaces the running app (checked on Kaggle), a missing HF_TOKEN is said in plain words.
- **Rehearsal with the real MedGemma on one T4 (Kaggle):** every ready-made X-ray, CT and MRI question except the comparison and CT/MRI follow-up ones, two drafts, typed questions
  and two CTs uploaded while MedGemma was loaded: 77 checks, no repeats, no errors. With 10 GB of the GPU taken, the smaller window kept the
  highest marks on 14 CTs (sizes within 3 mm; three scans lost or gained a small extra mark). Tests: 753 passed, 3 skipped.
- **Midline and ventricle questions removed from brain MRI:** "no shift" and "normal in size" on both series of a tumour that clearly pushes the midline and
  squeezes a ventricle. They get a fixed text now. (Seen on one patient only; the scan and its published description agree.)
- **Wrong answers seen there, still open:** on `brain_mri_tumour` the chat names the left side, the tumour is on the right; on the X-ray with
  fluid the nodule, edema and pneumothorax questions say the lungs are clear; the normal chest CT gets a false mark and the chat repeats it.
