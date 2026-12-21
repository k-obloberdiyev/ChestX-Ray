# CT and MRI in AvicennaX: build contract (experimental)

Written 2026-12-22 for the overnight build. Each part has one owner; nobody edits another part's files. Where a part
needs another that is not merged yet, code against this contract and fake the other side in tests.

**Scope:** chest CT and brain MRI, behind a switch (`configs/volume.yaml: enabled`), labelled
"Experimental - not validated" everywhere a result is shown. Research only. The X-ray flow must not change.
**Why the label:** published MedGemma 1.5 CT/MRI accuracy is 61-65% on balanced yes/no questions (see
`docs/CT_PLAN.md`, `docs/MRI_PLAN.md`) and no checker is measured yet.

## Shared rules (from CLAUDE.md)
- No hard-coded paths or numbers in `src/cxr/`: `configs/volume.yaml`. Explain non-obvious ML choices in a comment.
- Every new module: pytest on CPU, under 60 s, on synthetic data made in the test (no downloads in tests).
- Never read or open `outputs/`, `uploads/`, `chest_xray.db`, MIMIC. Tests set `AVICENNA_UPLOAD_DIR` (see conftest).
- All user-facing text in uz, ru, en (`frontend/src/i18n.js`). Backend error messages follow the existing style.
- Privacy: no DICOM patient field (name, ID, birth date, dates, institution, any private tag) is ever stored or sent
  to the model. Only the allow-list in `Series` below survives loading.
- Run `.venv/bin/python -m pytest -q`, `.venv/bin/ruff check src tests scripts` and (frontend) `npm run build`.
- Small commits, one feature each, trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Part A: volume core, `src/cxr/volume/` (owner: core agent)
```python
@dataclass
class Series:
    uid: str                  # a new random id, never the DICOM SeriesInstanceUID
    modality: str             # "CT" | "MR"
    description: str          # SeriesDescription, cut to 64 chars ("" if missing)
    body_part: str            # BodyPartExamined upper-case, "" if missing
    pixels: np.ndarray        # (z, y, x) float32; CT in Hounsfield units, MR raw intensities
    spacing: tuple[float, float, float]  # (z, y, x) mm
    source: str               # "dicom" | "nifti"

def load_study(paths: list[Path]) -> list[Series]       # files, folders or .zip; DICOM and .nii/.nii.gz
def pick_series(series: list[Series]) -> Series          # the one to show: most slices, axial, then thinnest
def window(pixels, center: float, width: float) -> np.ndarray          # -> uint8
def preset(series: Series, name: str) -> np.ndarray      # whole volume -> uint8 (z, y, x) for a named preset
def presets_for(series: Series) -> list[str]             # CT: lung, mediastinum, bone (+ brain for head); MR: auto
def medgemma_rgb(series: Series, i: int) -> Image.Image  # slice i as MedGemma 1.5 expects it (see below)
def pick_slices(n: int, max_slices: int) -> list[int]    # equidistant indices, ends included
def render_slice(series: Series, i: int, preset_name: str, size: int | None = None) -> Image.Image
```
- DICOM: group by SeriesInstanceUID, sort by ImagePositionPatient projected on the slice normal (fallback
  InstanceNumber), HU = raw x RescaleSlope + RescaleIntercept, refuse modalities other than CT/MR, refuse series with
  fewer than `min_slices` slices or mixed sizes, ignore scout/localizer and secondary-capture series.
- NIfTI (public research data): reorient to axial (z, y, x) with nibabel; modality from the caller
  (`load_study(paths, modality="MR")`) or a config default.
- `medgemma_rgb`, CT: red = window -1024..1024 HU, green = -135..215, blue = 0..80 (MedGemma 1.5 technical report,
  section 2.3.1). MR: per-series 0.5-99.5 percentile stretch, same value in all three channels.
- Limits from config: `max_upload_mb`, `max_files`, `min_slices`, `max_slices_in_memory`.
- New dependency: `nibabel` (small) in `pyproject.toml` base dependencies.
- Tests: synthetic CT series (a sphere "nodule" of +50 HU in -800 HU lung) written as DICOM files in tmp, shuffled;
  MR series; NIfTI; a zip; a mixed folder with two series; refusals (X-ray DICOM, 3 slices, wrong modality); that no
  patient tag survives (put a name in, check every Series field).

## Part B: backend studies, (owner: backend agent; starts after Part A is merged)
- `backend/database/models.py`: new `Study` table: `id`, `study_id` (uuid hex), `patient_id` FK, `modality`,
  `body_part`, `description`, `n_slices`, `spacing` (JSON), `presets` (JSON), `folder` (relative to
  `UPLOAD_DIR/studies/`), `status`, `created_at`. `Patient.studies` relationship (cascade delete).
- Storage: `UPLOAD_DIR/studies/<study_id>/volume.npy` (int16 HU for CT, float16 MR) + `meta.json`. Raw uploads are
  written to a temp dir, streamed with a size cap, and deleted after loading.
- `backend/services/study_service.py`, `backend/api/v1/endpoints/studies.py` (login required, 404 when disabled):
  - `POST /api/studies` multipart `files` (many) + the same patient fields as `/api/upload`
    (first_name, last_name, age, gender, existing_patient_id) + optional `modality` ("CT"|"MR", for NIfTI).
    Returns the study JSON below.
  - `GET /api/studies/status` -> `{enabled, notice, max_upload_mb, accepted: [".dcm", ".zip", ".nii", ".nii.gz"]}`
  - `GET /api/patients/{patient_id}/studies` -> list of study JSON, newest first.
  - `GET /api/studies/{study_id}` -> study JSON.
  - `GET /api/studies/{study_id}/slices/{i}?preset=lung` -> PNG, `Cache-Control: private, max-age=3600`.
  - `DELETE /api/studies/{study_id}`.
  - Study JSON: `{study_id, patient_id, modality, body_part, description, n_slices, spacing, presets,
    created_at, notice}`.
- Register the router in `backend/api/v1/router.py`. Tests in `tests/test_studies_api.py`.

## Part C: frontend (owner: frontend agent)
- `DashboardView.jsx`: a switch "X-ray | CT / MRI". CT/MRI accepts several files, a folder (`webkitdirectory`) or a
  zip/NIfTI, shows progress, posts to `/api/studies`, then opens the study.
- New `StudyView.jsx`: slice viewer (mouse wheel, slider, arrow keys, slice counter, preset buttons from `presets`,
  preloading neighbours via `apiFetch` blobs), series info, and a persistent amber banner
  "Experimental - not validated". `StudyChat` panel beside it.
- New `StudyChat.jsx`: like `XrayChat.jsx` (reuse its streaming, consent and translation display), questions from
  `GET /api/study-chat/status`, posts to `/api/study-chat`. Shows "No independent check for CT/MRI yet" instead of
  check results unless a `check` event arrives.
- Patient and archive pages list a patient's studies next to X-rays. i18n uz/ru/en for every string.
- Until Parts B and D are merged, develop against a mock in `frontend/src/mocks/studies.js` (removed or kept behind
  `import.meta.env.DEV` at merge).

## Part D: study chat (owner: chat agent; starts after Part A is merged)
- `src/cxr/vlm/volume_chat.py`: `volume_images(series, max_slices) -> [(caption, image)]` with captions
  `"SLICE {n} of {total}"` (1-based, original index), using `medgemma_rgb`; reuses `build_chat_messages`.
- `configs/volume.yaml` section `chat`: `max_slices` (default 24 for a 24 GB GPU; the report allows 85),
  `prompt_ct: ct_chat`, `prompt_mr: mri_chat`, question groups and ready-made questions per modality
  (chest CT: nodule, consolidation, effusion, emphysema, pneumothorax, lymph nodes, describe; brain MRI: mass,
  bleeding, midline shift, ventricles, white-matter lesions, describe), uz/ru/en like `configs/chat.yaml`.
- `configs/prompts/ct_chat.txt`, `configs/prompts/mri_chat.txt`: answer only from the slices shown, say which slices,
  say when something cannot be judged from the slices given, no diagnosis, no treatment.
- `backend/services/study_chat.py` + `backend/api/v1/endpoints/study_chat.py`:
  - `GET /api/study-chat/status` -> `{available, reason, remote, notice, languages, question_groups, questions,
    max_slices}` (questions for both modalities, each with `modality`).
  - `POST /api/study-chat` `{patient_id, study_id, history, lang, remote_ok}` -> NDJSON like `/api/xray-chat`:
    `text`..., `slices` (`{indices: [...]}`, which slices the model saw), `translation`..., `done`, or `error`.
    Uses `DRAFTER.vlm` (shared with the X-ray chat), `require_remote_consent`, `translation_messages`.
- Tests with a fake VLM (as in `tests/test_xray_chat_api.py`): slice captions and order, max_slices, no patient field
  in the messages, 503 when the model is off, 404 for another patient's study.

## Part E: measurement (owner: eval agent, Kaggle only)
- `scripts/volume_eval.py` (`--config`, `--debug`): yes/no AUC with forced choice (`yes_probability`) for "Is there a
  lung nodule?" (LUNA16) and "Is there a brain tumour?" (tumour vs normal brains), each also with a blank volume
  and with another patient's volume, plus seconds and GPU memory per question at several `max_slices`.
- `notebooks/kaggle_volume_test.ipynb`. Public data only, downloaded inside Kaggle. Thresholds fixed before the run:
  see `docs/CT_PLAN.md` stage 1.

## Part S: demo studies (owner: samples agent)
- `scripts/fetch_demo_studies.py`: downloads a few openly licensed studies (one chest CT with a nodule, one normal
  chest CT, one brain MRI with a tumour, one normal brain MRI; brain MRI defaced or skull-stripped) into
  `demo/studies/` (git-ignored), total under 200 MB, with `demo/studies/SOURCES.md` (source, licence, citation).
