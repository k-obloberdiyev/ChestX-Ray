# AvicennaX AI: reading assistant for X-ray, CT and MRI (research prototype)

[![CI](https://github.com/k-obloberdiyev/AvicennaX/actions/workflows/ci.yml/badge.svg)](https://github.com/k-obloberdiyev/AvicennaX/actions/workflows/ci.yml)

A web app that gives a radiologist a second look at a scan. The interface is in Uzbek, Russian and English.

| Scan | What the app does |
|---|---|
| **Chest X-ray** | Scores 18 findings, shows a heatmap for each, drafts a report and answers questions about the image |
| **Chest CT** (experimental) | Marks places that may be lung nodules and answers questions about the slices |
| **Brain MRI** (experimental) | Marks places that may be a tumour, on FLAIR scans only, and answers questions about the slices |

Drafts and answers come from MedGemma 1.5, which needs a GPU; everything else also runs without one.
Built with **FastAPI**, **PyTorch**, **TorchXRayVision**, **MONAI**, **React** and **SQLite**.

> [!WARNING]
> **Research prototype, not for clinical use.** It has not been clinically validated and is not a medical device.
> Every output is a draft for a radiologist, never a diagnosis. Do not use it with real patients.

---

## 🏥 From Prototype to Clinic

**The goal is clinical use:** a second reader for clinics that have few radiologists. It is a research prototype today, and these are
the steps in between:

| Step | What it takes |
|---|---|
| 1. Prototype | **Done:** X-ray, CT and MRI in one app, tested on public scans |
| 2. Radiologist review | A radiologist rates the drafts and marks (the review form is ready) |
| 3. Pilot | A partner clinic runs the app beside its normal work, on de-identified scans; it does not influence patient care |
| 4. Training on local scans | Models fine-tuned on the partners' data and tested on patients and a hospital they never saw |
| 5. Registration | State registration as medical equipment in Uzbekistan, with clinical evidence and a quality system |
| 6. Paid use in clinics | Only after step 5 |

**How it would earn** (example prices, not tested with customers yet):

| Plan | For | Price |
|---|---|---|
| Per scan | Small clinics and diagnostic centres | 2,000 UZS per scan |
| Subscription | Clinics and hospital departments | 1,000,000 UZS per month |
| Research | Universities | 1,000 UZS per scan |

MedGemma is provided under Google's [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms).
Whoever runs or passes on this app with MedGemma accepts them, including the use restrictions in section 3.2, and must get the health
regulator's authorisation where one is needed.

Before any sale, the licence of every model and of the data it was trained on needs a legal check. Some public X-ray datasets
allow research only, which is one more reason to train on partners' data.

---

## 🔑 Demo Login

On first start the app creates one admin account:

| Field | Value |
| :--- | :--- |
| **Email** | `admin@avicennaai.uz` |
| **Password** | `AvicennaAI2026!` |
| **Role** | Bosh Shifokor (Admin) |

> [!CAUTION]
> **This password is public: anyone can read it here.** Change it before using the app for anything but a demo.
> Use the key button at the top of the app; it also logs out other devices. After 5 wrong passwords, login waits 15 minutes.
> Start the app with `uvicorn main:app`, as below: it accepts connections from your own computer only.

---

## 📊 Project Presentation

The slides for the National AI Hackathon in Navoi (August 2026):
[AvicennaX_Presentation.pptx](AvicennaX_Presentation.pptx) (11 MB, in Uzbek). They describe the product idea, not tested results.

---

## ⚡ Quick Start

You need **Python 3.11** (not 3.12 or newer) and Git. Node.js is only needed to change the frontend.

### 1. Clone the repository
```bash
git clone https://github.com/k-obloberdiyev/AvicennaX.git
cd AvicennaX
```

### 2. Create and activate a virtual environment

Linux / macOS:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install
```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

- **Linux without an NVIDIA GPU:** first run `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
  Otherwise pip downloads several GB of CUDA libraries.
- `pip install -e .` is enough to run the app; `[dev]` adds the tests and the evaluation tools.
- On the GPU machine used for MedGemma, install `".[dev,vlm]"`.

### 4. Start the app
```bash
uvicorn main:app
```
The first start downloads the classifier weights (about 30 MB). Then open:

- [http://localhost:8000](http://localhost:8000): the app. Log in with the demo account above.
- [http://localhost:8000/docs](http://localhost:8000/docs): the API documentation.

**On Colab's GPU instead, with every model:** `notebooks/colab_app.ipynb` (steps inside).

For another port, add `--port 8080`. `python main.py` (port from `PORT`) is for development: it restarts on code changes and
accepts connections from **every computer on your network**.

---

## 💻 Frontend Development

The app serves the ready-made frontend in `frontend/dist/`, so you only need this section to change the interface.
Vite 8 needs Node.js 20.19+ or 22.12+.

**Live reload:** keep the app running on port 8000, and in a second terminal:
```bash
cd frontend
npm ci
npm run dev
```
Open [http://localhost:5173](http://localhost:5173). API requests go to `http://localhost:8000`.

**Rebuild what the app serves:**
```bash
cd frontend
npm ci
npm run build
```

> [!NOTE]
> Commit the rebuilt `frontend/dist/` together with your `frontend/src/` changes. Anyone who clones the
> repository sees only the interface changes that were rebuilt and committed.

---

## 🏗️ Architecture

```text
frontend/ (React)
   │  HTTP, bearer token
   ▼
backend/api/v1/endpoints/       routes: login, patients, upload, protocols, draft report, X-ray chat
   ▼
backend/services/               workflows: analyse and save a scan, build the report, draft, chat
   ├─▶ backend/repositories/    reads and writes, over backend/database/ (SQLite, SQLAlchemy)
   ├─▶ backend/core/ml/         thin adapters over src/cxr/classifier (DenseNet-121, Grad-CAM)
   ├─▶ backend/core/rag/        search in the clinical protocols
   └─▶ src/cxr/                 the ML code: classifier, data, evaluation, MedGemma, consistency check
```

| Folder | What is in it |
|---|---|
| [`backend/api/v1/endpoints/`](backend/api/v1/endpoints/) | FastAPI routers |
| [`backend/services/`](backend/services/) | Inference workflow, HTML report, draft report, X-ray chat |
| [`backend/core/ml/`](backend/core/ml/), [`backend/core/rag/`](backend/core/rag/) | Model adapters and protocol search |
| [`backend/repositories/`](backend/repositories/), [`backend/database/`](backend/database/) | Data access and tables |
| [`backend/config/`](backend/config/), [`backend/schemas/`](backend/schemas/) | Cutoffs, translations, request and response shapes |
| [`src/cxr/`](src/cxr/), [`configs/`](configs/), [`scripts/`](scripts/) | ML core, its settings and command-line tools |
| [`frontend/src/`](frontend/src/) | React app |

### Main parts

* **Classifier:** TorchXRayVision DenseNet-121 (`densenet121-res224-all`), 18 findings. "Norma" is not a model output:
  the app derives it from the other scores.
* **Heatmaps:** Grad-CAM for any of the 18 findings.
* **Protocol search:** offline TF-IDF search over summaries of Uzbek Ministry of Health protocols (COPD: Order No. 180, 2025;
  pneumonia and others). If a [Qwen](https://ollama.com/library/qwen2.5) model is running locally in Ollama, it words the answer; otherwise the
  protocol text is shown. **It is off since 2026-12-25, on the pages and on the server** (`protocol_assistant` in `configs/app.yaml`)**:** the summaries give two different roflumilast doses, have no
  doses for children and have not been checked by a clinician.
* **Image formats:** PNG, JPEG, WebP, BMP, TIFF, DICOM (`.dcm`) and PDF. DICOM files that are not a single plain X-ray
  (MRI, CT, several frames) are refused on the X-ray page; CT and MRI have their own upload (below).
* **Storage:** SQLite, with images as files on disk.
* **Frontend:** React 19, Vite 8, Tailwind CSS 4.

### Chest CT and brain MRI (experimental)

Upload a series as DICOM files, a folder, a `.zip` or NIfTI. The app shows the slices, and a small detector marks places to look at.
A mark is not a diagnosis, and no mark does not mean the scan is normal.

| Scan | Detector | Measured on public scans it was not trained on |
|---|---|---|
| Chest CT | MONAI lung nodule detector | 87% of nodules found, 0.23 wrong marks per scan; same hospitals as its training data, so another hospital may score lower ([docs/NODULE_DETECTOR.md](docs/NODULE_DETECTOR.md)) |
| Brain MRI, FLAIR only | Raidionics tumour segmentation | 17 of 18 tumours marked; false alarm in 4 of 60 healthy people ([docs/MRI_CHECKER.md](docs/MRI_CHECKER.md)) |

- Other MRI sequences get no answer from the detector, never "no tumour".
- With MedGemma on, the doctor can ask questions about the slices. MedGemma alone misses most nodules, so for the nodule and tumour
  questions its answer is shown next to the detector's marks, with a warning when they disagree.
- Download the detectors with `python scripts/fetch_models.py` and `python scripts/fetch_mri_model.py`. The app works without them.

---

## 🔬 Draft-Report Research Pipeline (MedGemma + consistency check)

A research extension: MedGemma 1.5 4B drafts **Findings + Impression**. The app uses the model as Google published it;
the code to fine-tune it with LoRA is ready, but **no fine-tuned model has been trained yet**.
It compares the current X-ray with the prior study when one is given. The DenseNet classifier
runs independently and its top finding is shown beside the draft. **Every output is a
draft for a radiologist to edit, never a diagnosis.** Status and next steps are in
[PROGRESS.md](PROGRESS.md).

### Architecture

```
current X-ray ─┬─> DenseNet-121 (torchxrayvision) ─> 18 scores ─> Grad-CAM
prior X-ray ───┤                       │ 11 shared labels, thresholds fitted on validation
prior report ──┤                       v
indication ────┴─> MedGemma 1.5 4B ─> draft ─> CheXbert labels ─> consistency flags
                   (optional zero-shot pass for boxes)
```

| Code | Role |
|---|---|
| `src/cxr/classifier` | DenseNet prediction and Grad-CAM, with torchxrayvision's exact preprocessing |
| `src/cxr/data` | MIMIC-CXR / IU X-ray JSONL: report sections, frontal view, prior study |
| `src/cxr/eval` | CheXbert F1, RadGraph F1, BLEU-4, ROUGE-L; one row per run in `results/experiments.csv` |
| `src/cxr/vlm` | Prompts, inference, chat; QLoRA training with checkpoint selection by CheXbert F1 (not run yet) |
| `src/cxr/volume` | CT and MRI: reading a series, the nodule detector and the tumour segmentation |
| `src/cxr/hybrid` | Label mapping, Youden thresholds, disagreement flags, classifier hint for the prompt |
| `backend/services/draft_service.py`, `DraftView.jsx` | The "Draft report" page in the app |

Settings live in `configs/*.yaml`. Every script has `--debug` (a CPU run on fixtures) and `--config`.

### Pipeline

```bash
pip install -e ".[dev,vlm]"                       # vlm extra on the GPU machine
python scripts/build_dataset.py --dataset mimic    # JSONL per split
python scripts/run_baseline.py --prompt prior --data <test.jsonl> --dataset mimic
python scripts/train.py --train <train.jsonl> --val <validate.jsonl> --dataset mimic
python scripts/run_baseline.py --prompt prior --adapter outputs/checkpoints/medgemma-lora/best ...
python scripts/evaluate.py --pred <preds.jsonl> --ref <test.jsonl> --run NAME
python scripts/score_classifier.py --data <validate.jsonl> --dataset mimic
python scripts/fit_thresholds.py --data outputs/hybrid/validate_scored.jsonl
python scripts/check_consistency.py --pred <preds.jsonl> --data <scored test.jsonl>
python scripts/export_review.py --data <iu test.jsonl> --dataset iu_xray --pred <zs> <ft>   # radiologist packet
AVICENNA_VLM=1 uvicorn main:app                    # the app with the model on this machine
```

### X-ray chat, with the model on a GPU machine

The result page has an **X-ray** tab: MedGemma 1.5 looks at the image and answers.
The model needs a GPU with about 12 GB or more; the app runs on a laptop.

```bash
# 1. GPU machine: copy the repo there, accept the MedGemma terms on Hugging Face, log in, start the server
pip install -e ".[vlm]" && hf auth login
python scripts/serve_vlm.py                        # listens on 127.0.0.1:8001 only
# 2. Laptop: open the tunnel and leave it running
ssh -N -L 8001:127.0.0.1:8001 <user>@<gpu machine>
# 3. Laptop, second terminal: start the app
AVICENNA_VLM_URL=http://127.0.0.1:8001 uvicorn main:app
```

- **What leaves the laptop:** the image's pixels and the question. No name, ID or file metadata, but text
  printed on the image goes with it. The app asks the doctor before the first image of a session.
  Use public X-rays only: never MIMIC-CXR or real patients on a rented machine.
- **Check every answer against the image.** In our test both models missed the same moderate pneumothorax.
- **Ready-made questions** cover the lungs, pleura, heart, bones and image quality. For three findings the app also
  shows a yes/no with a cut-off fitted on public X-rays (`configs/chat_cutoffs.json`, made by `scripts/fit_chat_cutoffs.py`).
  Balanced accuracy on X-rays it was not fitted on, written answer -> tuned (0.50 = guessing): enlarged heart 0.89 -> 0.93,
  atelectasis 0.55 -> 0.75, lung opacity 0.50 -> 0.64, which is still weak. Small public sample (44-80 X-rays each).
- Answers are in English and Russian. MedGemma 1.5's Uzbek was not reliable enough to show.
- To test the link without a GPU: `python scripts/serve_vlm.py --debug` (tiny random model, nonsense text).

### Results (IU X-ray, public, our seeded test split)

MedGemma 1.5 as published, 500 X-rays, scored against the radiologists' reports. Higher is better, 1.0 is perfect.

| Run | CheXbert F1 micro-14 | CheXbert F1 micro-5 | RadGraph F1 (partial) | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---|
| Image only | 0.481 | 0.492 | 0.329 | 0.125 | 0.294 |
| Image + classifier hint | 0.490 | 0.515 | 0.339 | 0.137 | 0.304 |
| Control: the same "normal" report for every X-ray | 0.326 | 0.000 | 0.360 | 0.125 | 0.320 |

- **The drafts find real disease, the control finds none** (micro-5: five common findings). By finding: effusion 0.58, enlarged heart 0.54,
  atelectasis 0.43, but consolidation 0.17 and fracture 0.09.
- **Wording scores do not separate them:** most reports here are nearly normal, so a fixed normal report scores as well or better on
  RadGraph, BLEU-4 and ROUGE-L. The drafts need a radiologist's edit.
- The hint's gain is small, and the classifier behind it saw this dataset in training.

**Disagreement warnings are switched off in the app.** They compared the draft or chat answer with the classifier, but on these 500 drafts
only 24% were right (159 of 674, cut-off 0.5). `flags_enabled` in `configs/app.yaml` turns them on again, after the classifier's cut-offs
are fitted on local X-rays.

| Yes/no questions about an X-ray (IU X-ray, 20 with and 20 without each finding) | AUC (0.5 = guessing) |
|---|---|
| MedGemma 1.5 | 0.78 |
| DenseNet-121 (saw this dataset in training, so flattering) | 0.85 |

**Not done yet:** fine-tuning, scores on MIMIC-CXR, comparison with a prior X-ray (IU X-ray has none), and a radiologist's review.

### Limitations
- **Not validated for clinical use.** Research prototype; the thresholds and flags have not been
  approved by a radiologist.
- **Labels come from text.** CheXbert labels from reports stand in for ground truth. Both the metrics
  and the fitted thresholds inherit its errors and miss anything a report leaves out.
- **Only 11 findings are checked.** Flags cover only labels that both the classifier and CheXbert
  name. Nodules, masses, devices and the like are not checked.
- **The model has never been taught to draw boxes.** MIMIC has no box labels, so boxes come from a
  zero-shot pass and are unverified.
- **Data shift.** Fine-tuning would use MIMIC (one US hospital, mostly ICU and ED). The public test and
  review set is IU X-ray, a different population. Neither is from Uzbekistan.
- **IU X-ray has no study dates**, so the review set cannot test prior comparison.
- **Review size.** Fifty to one hundred cases with one reviewer give wide confidence intervals.

### Data credit

[`results/chat_eval/`](results/chat_eval/) quotes a few de-identified reports from the **Indiana University Chest X-ray Collection**
(M. D. Kohli, M. Rosenman), published by the US National Library of Medicine through [Open-i](https://openi.nlm.nih.gov/) under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/): credit required, non-commercial use only, no altered copies.
The findings and impression text is joined but not reworded; the questions and AI answers around it are ours. Please cite:

> Demner-Fushman D, Kohli MD, Rosenman MB, et al. Preparing a collection of radiology examinations for distribution and retrieval.
> *J Am Med Inform Assoc.* 2016;23(2):304-310. [doi:10.1093/jamia/ocv080](https://doi.org/10.1093/jamia/ocv080)

No MIMIC-CXR data is in this repository; the files in `tests/fixtures/mimic/` are invented.

---

## 🧪 Tests

```bash
pytest -q                          # API, database, classifier, Grad-CAM, protocols, MedGemma code on a tiny random model
ruff check src tests scripts
cd frontend && npx oxlint src
```

The first run downloads the classifier weights (about 30 MB) and a tiny test model (about 50 MB). Tests that need the 1-2 GB CheXbert and
RadGraph models are skipped unless those are already downloaded, and the fine-tuning tests are skipped without `peft` and `trl`.

GitHub runs the same checks, and a frontend build, on every push and for pull requests from forks
([`ci.yml`](.github/workflows/ci.yml)).

---

## 📜 Medical Safety & Clinical Disclaimer

> [!IMPORTANT]
> **This software is an AI-assisted research and decision-support tool, not an autonomous diagnostic system.**
>
> 1. Scores, marks, draft reports and chat answers are model output and must **not** be read as diagnoses. MedGemma can miss findings, invent them or name the wrong side.
> 2. The system does **not** replace expert clinical judgement by a licensed physician or radiologist.
> 3. Grad-CAM visual heatmaps highlight features influencing model predictions; they do **not** serve as sole clinical proof of disease localization.
> 4. **Flagging cutoffs.** A finding is flagged only when its score reaches **0.5**, the model's own documented operating point (TorchXRayVision calibrates every output so that 0.5 means "finding present"). The review-priority cutoffs (`HIGH_THRESHOLD` 0.60, `CRITICAL_THRESHOLD` 0.75 and `HIGH_RISK_FINDINGS` in `backend/config/__init__.py`) are **placeholders that have not been clinically validated**. A radiologist must set and approve them, ideally after checking them against locally labelled X-rays, before the system is used with patients.
> 5. Model scores are **not probabilities**, and "no AI flag" is **not** a statement that the patient is healthy.
> 6. Uploads that are strongly coloured or nearly uniform are rejected as "not an X-ray". This is a simple heuristic, not a trained out-of-distribution detector.
> 7. Approving a result records the doctor's name and time; it is **not** a legal electronic signature.
> 8. The demo patients created on first start (`MX-8924`, `MX-8925`) have invented names. Their X-rays are public ([sources](static/samples/SOURCES.md)) and their scores are the model's real output.

## 🔐 Accounts & Security

* Everything that handles patients or images requires a login, including `/predict`, `/analyze` and `/gradcam`. Logging in returns a session token (valid 12 hours); the web app sends it automatically.
* Passwords are stored as salted PBKDF2 hashes. Databases created by older versions (plain-text passwords) keep working: each password is re-hashed the first time that user logs in.
* New doctor accounts can only be created by an **Admin** (`POST /api/auth/register` while logged in as admin).
* **A doctor sees only the patients they registered** themselves; an admin sees everyone. Someone else's patient, X-ray or CT/MRI study answers "not found". Patients saved before this rule (and the two demo patients) are visible to admins only. Sharing a patient between two doctors is not built yet.
* **Access log:** each request about patients writes one line to the server log: time, user ID, address and, for the chats, the scan and patient ID. No names. Keep that log if you need the history; the app does not store it in the database.
* Stored X-rays and heatmaps open only through signed links that expire after 12 to 13 hours. Anyone who has such a link can open the image until then.
* Not yet covered: HTTPS, and encryption of the database and `uploads/` on disk. The app is not ready for real patient data.

### Configuration

| Environment variable | Default | Purpose |
| :--- | :--- | :--- |
| `AVICENNA_DB_PATH` | `chest_xray.db` in the project root | SQLite database file |
| `AVICENNA_UPLOAD_DIR` | `uploads/` in the project root | Uploaded scans and heatmaps |
| `AVICENNA_VLM` | off | `1` loads MedGemma for draft reports and chat |
| `AVICENNA_VLM_URL` | none | Address of `scripts/serve_vlm.py` when the model runs on another machine |
| `AVICENNA_VLM_MODEL` | `model_id` in `configs/vlm.yaml` | Another model name or a local folder |
| `AVICENNA_PRIVATE_DEMO` | off | `1` hides the "public password" warning. Only for a page nobody else can open, as in the Colab notebook |
| `AVICENNA_MODELS_DIR` | set in `configs/volume.yaml` | Folder with the CT and MRI detectors |

The test suite sets the first two to a temporary folder, so `pytest` never touches your real data.
