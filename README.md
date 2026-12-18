# AvicennaX AI — Chest X-Ray Clinical Diagnostics Platform

A full-stack, enterprise-grade Chest X-Ray AI Analysis & Clinical Decision Support System built with **FastAPI**, **PyTorch**, **TorchXRayVision**, **React (Vite)**, and **SQLite**.

---

## 🔑 Login Credentials (For Evaluators & Reviewers)

The system includes authentication. When the application starts up, the database automatically initializes the following default Admin/Doctor credentials:

| Field | Credential Value |
| :--- | :--- |
| **Email (Login)** | `admin@avicennaai.uz` |
| **Password (Parol)** | `AvicennaAI2026!` |
| **Role** | Bosh Shifokor (Admin) |
| **Subscription Plan** | SaaS Obunasi (Cheksiz / Unlimited) |

> 💡 **Note**: Simply enter these credentials on the login page when you launch `http://localhost:8000`.

---

## 📊 Project Presentation (PowerPoint)

The official presentation deck for the Navoi AI Hackathon is available in the repository:
- 📁 **[AvicennaX Presentation Deck (PPTX)](AvicennaX_Presentation.pptx)** (`AvicennaX_Presentation.pptx` — 11.08 MB)

---

## ⚡ Quick Start Guide (Clone & Run in 3 Minutes)

### Step 1: Clone Repository
```bash
git clone https://github.com/k-obloberdiyev/ChestX-Ray.git
cd ChestX-Ray
```

### Step 2: Create & Activate Virtual Environment (Isolated, non-global)

Do **not** install dependencies globally. Create a local, isolated Python virtual environment (`.venv`):

#### On Windows (PowerShell / CMD):
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\Activate.ps1
```

#### On Linux / macOS:
```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate
```

### Step 3: Install Dependencies inside Virtual Environment
```bash
pip install --upgrade pip
pip install -e ".[dev]"
```
Python 3.11 is required. On the GPU machine used for MedGemma, install `pip install -e ".[dev,vlm]"` instead.

### Step 4: Launch Application (Production Mode)
```bash
python main.py
```

### Step 5: Access in Browser
- **Clinical Web Application (Full-Stack UI)**: Open [http://localhost:8000](http://localhost:8000)
- **Log In**: Enter `admin@avicennaai.uz` / `AvicennaAI2026!`
- **Interactive API Documentation (Swagger)**: Open [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 💻 Running the Frontend (Development & Rebuild Options)

The repository includes pre-compiled frontend assets in `frontend/dist/`, so running `python main.py` serves the complete React Web UI out-of-the-box. 

If you wish to modify or develop the React frontend code, follow these options:

### Option A: Frontend Development Mode (Hot-Reloading)
For live frontend code modification with instant hot-reloading:

1. **Start Backend Server** (Terminal 1):
   ```bash
   python main.py
   ```

2. **Start React Vite Dev Server** (Terminal 2):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

- **Live Hot-Reloading Web UI**: Open [http://localhost:5173](http://localhost:5173) (Proxies API requests automatically to `http://localhost:8000`).

### Option B: Rebuilding Frontend Assets for Production
If you make changes inside `frontend/src/` and want to compile new production assets:

```bash
cd frontend
npm install
npm run build
cd ..
python main.py
```

> ⚠️ **Commit the rebuilt `frontend/dist/` folder** (including `frontend/dist/assets/`) together with your `frontend/src/` changes. `python main.py` serves these pre-built files, so anyone cloning the repository only sees the UI changes you have rebuilt and committed.

---

## 🏗️ Layered Architecture & Separation of Concerns (SoC)

The codebase has been refactored from a tightly coupled structure into distinct architectural layers to maximize testability, maintainability, and data security:

```text
       ┌────────────────────────────────────────────────────────┐
       │               ENTRYPOINTS & PRESENTATION               │
       │  - backend/main.py (App bootstrap & CORS config)        │
       │  - backend/api/v1/endpoints/ (FastAPI APIRouters)      │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │                     SERVICE LAYER                      │
       │  - backend/services/inference_orchestrator.py          │
       │  - backend/services/report_generator.py (HTML reports) │
       └─────────────┬─────────────┬─────────────┬──────────────┘
                     │             │             │
                     ▼             ▼             ▼
       ┌────────────────────────┐ ┌───────────────┐ ┌───────────┐
       │   REPOSITORIES (DAL)   │ │ CORE ML & RAG │ │  CONFIG   │
       │  - patient_repository  │ │ - core/ml/    │ │ - config/ │
       │  - scan_repository     │ │ - core/rag/   │ │ - schemas/│
       │  - user_repository     │ │               │ │           │
       └────────────────────────┘ └───────────────┘ └───────────┘
```

1. **Presentation / API Routing Layer**: Handles purely HTTP concerns, CORS middlewares, static mounting, and request/response mapping via FastAPI routers ([`api/v1/endpoints/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/api/v1/endpoints/)).
2. **Service Orchestration Layer**: Manages end-to-end transactional workflows (like parsing image uploads, running ML inference, computing urgency metrics, saving records, and compiling print reports) inside dedicated service classes ([`backend/services/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/services/)).
3. **Core Engine Layer (PyTorch & Offline RAG)**: Isolated from web frameworks and databases. Handles pure machine learning predictions, Grad-CAM overlays ([`core/ml/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/core/ml/)), and local vector search protocols ([`core/rag/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/core/rag/)).
4. **Data Access Layer (Repository Pattern)**: Decoupled from serialization models. Coordinates database writes/reads via structured repositories ([`backend/repositories/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/repositories/)) and data connection interfaces ([`backend/database/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/database/)).
5. **Config & Schema Layer**: Organizes settings, bilingual translations ([`backend/config/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/config/)), and modular Pydantic data schemas ([`backend/schemas/`](file:///Users/baxodir/Coding/ChestXray/ChestX-Ray/backend/schemas/)).

---

## 🛠️ Tech Stack & Key Components

* **AI Inference**: TorchXRayVision DenseNet-121 (`res224-all`) evaluating 18 chest pathologies + Normal baseline.
* **Explainability (XAI)**: Grad-CAM heatmap overlays calculated dynamically from `model.features` convolutional layers.
* **Clinical Protocol RAG**: Local TF-IDF & Cosine Similarity vector store over **Uzbekistan MOH Order No. 180 (2025)** COPD and Pneumonia clinical protocols.
* **Supported Image Formats**: `.png`, `.jpg`, `.jpeg`, `.dcm` (DICOM), `.pdf` (Radiological reports), `.webp`.
* **Database & Persistence**: SQLite via SQLAlchemy repositories.
* **Frontend**: React 18, Vite, GFM Markdown renderer, Material Symbols, and TailwindCSS design system.


---

## 🔬 Draft-Report Research Pipeline (MedGemma + consistency check)

A research extension: MedGemma 1.5 4B, fine-tuned with LoRA, drafts **Findings + Impression**.
It compares the current X-ray with the prior study when one is given. The DenseNet classifier
runs independently and flags any finding where it and the draft disagree. **Every output is a
draft for a radiologist to edit, never a diagnosis.** Status and next steps are in
[PROGRESS.md](PROGRESS.md).

### Architecture

```
current X-ray ─┬─> DenseNet-121 (torchxrayvision) ─> 18 scores ─> Grad-CAM
prior X-ray ───┤                       │ 11 shared labels, thresholds fitted on validation
prior report ──┤                       v
indication ────┴─> MedGemma 1.5 4B + LoRA ─> draft ─> CheXbert labels ─> consistency flags
                   (optional zero-shot pass for boxes)
```

| Code | Role |
|---|---|
| `src/cxr/classifier` | DenseNet prediction and Grad-CAM, with torchxrayvision's exact preprocessing |
| `src/cxr/data` | MIMIC-CXR / IU X-ray JSONL: report sections, frontal view, prior study |
| `src/cxr/eval` | CheXbert F1, RadGraph F1, BLEU-4, ROUGE-L; one row per run in `results/experiments.csv` |
| `src/cxr/vlm` | Prompts, batched inference, QLoRA training with checkpoint selection by CheXbert F1 |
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

The result page has an **X-ray** tab: MedGemma 1.5 looks at the image and answers, and the classifier
checks the answer. The model needs a GPU with about 12 GB or more; the app runs on a laptop.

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
- **No disagreement is not confirmation.** In our test both models missed the same moderate pneumothorax.
- Answers are in English and Russian. MedGemma 1.5's Uzbek was not reliable enough to show.
- To test the link without a GPU: `python scripts/serve_vlm.py --debug` (tiny random model, nonsense text).

### Results (MIMIC-CXR test split, 500 seeded studies; to be filled in)

| Run | CheXbert F1 micro-14 | CheXbert F1 micro-5 | RadGraph F1 (partial) | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---|
| zero-shot, current only | – | – | – | – | – |
| zero-shot, with prior | – | – | – | – | – |
| zero-shot, prior + classifier hint | – | – | – | – | – |
| LoRA fine-tuned, with prior | – | – | – | – | – |

| Consistency flags (fine-tuned drafts) | Value |
|---|---|
| Studies flagged | – |
| Flag precision (the reference sides with the classifier) | – |
| Draft errors caught (error recall) | – |

| Radiologist review (IU X-ray, n = –) | Zero-shot | Fine-tuned |
|---|---|---|
| Mean overall rating (1-5) | – | – |
| Acceptable with trivial or no edits | – | – |
| Significant errors per report | – | – |

### Limitations
- **Not validated for clinical use.** Research prototype; the thresholds and flags have not been
  approved by a radiologist.
- **Labels come from text.** CheXbert labels from reports stand in for ground truth. Both the metrics
  and the fitted thresholds inherit its errors and miss anything a report leaves out.
- **Only 11 findings are checked.** Flags cover only labels that both the classifier and CheXbert
  name. Nodules, masses, devices and the like are not checked.
- **The model has never been taught to draw boxes.** MIMIC has no box labels, so boxes come from a
  zero-shot pass and are unverified.
- **Data shift.** The fine-tuning data comes from MIMIC (one US hospital, mostly ICU and ED). The
  public review set is IU X-ray, a different population.
- **IU X-ray has no study dates**, so the review set cannot test prior comparison.
- **Review size.** Fifty to one hundred cases with one reviewer give wide confidence intervals.

---

## 🧪 Automated Testing

Run the automated test suite covering API endpoints, database seeding, Grad-CAM generation, and RAG retrieval:

```bash
pytest -v
```

---

## 📜 Medical Safety & Clinical Disclaimer

> [!IMPORTANT]
> **This software is an AI-assisted research and decision-support tool, not an autonomous diagnostic system.**
>
> 1. Outputs are raw model prediction scores only and must **not** be interpreted as definitive clinical diagnoses.
> 2. The system does **not** replace expert clinical judgement by a licensed physician or radiologist.
> 3. Grad-CAM visual heatmaps highlight features influencing model predictions; they do **not** serve as sole clinical proof of disease localization.
> 4. **Flagging cutoffs.** A finding is flagged only when its score reaches **0.5**, the model's own documented operating point (TorchXRayVision calibrates every output so that 0.5 means "finding present"). The review-priority cutoffs (`HIGH_THRESHOLD` 0.60, `CRITICAL_THRESHOLD` 0.75 and `HIGH_RISK_FINDINGS` in `backend/config/__init__.py`) are **placeholders that have not been clinically validated**. A radiologist must set and approve them, ideally after checking them against locally labelled X-rays, before the system is used with patients.
> 5. Model scores are **not probabilities**, and "no AI flag" is **not** a statement that the patient is healthy.
> 6. Uploads that are strongly coloured or nearly uniform are rejected as "not an X-ray". This is a simple heuristic, not a trained out-of-distribution detector.
> 7. Approving a result records the doctor's name and time; it is **not** a legal electronic signature.
> 8. The demo patients created on first start (`MX-8924`, `MX-8925`) have **made-up scores** and a placeholder drawing instead of an X-ray.

## 🔐 Accounts & Security

* Every `/api/...` endpoint requires a login. Logging in returns a session token (valid 12 hours); the web app sends it automatically.
* Passwords are stored as salted PBKDF2 hashes. Databases created by older versions (plain-text passwords) keep working: each password is re-hashed the first time that user logs in.
* New doctor accounts can only be created by an **Admin** (`POST /api/auth/register` while logged in as admin).
* Not yet covered: HTTPS, encryption of the database and `uploads/` on disk, and access control for image files under `/uploads/` (protected only by unguessable file names). Configure these before handling real patient data.

### Configuration

| Environment variable | Default | Purpose |
| :--- | :--- | :--- |
| `AVICENNA_DB_PATH` | `chest_xray.db` in the project root | SQLite database file |
| `AVICENNA_UPLOAD_DIR` | `uploads/` in the project root | Uploaded X-rays and heatmaps |

The test suite sets both to a temporary folder, so `pytest` never touches your real data.
