# CT/MRI accuracy plan (2026-12-22, branch `ct-mri-accuracy`)

Goal: better CT/MRI answers, raised honestly: tune on the tuning split, score the held-out split once,
keep the controls (blank volume, other patient, dataset source). Three levers, built as parts on separate branches.

1. **Region slices:** show MedGemma only slices that contain the organ (lungs for chest CT, brain for MRI), not
   an even spread of the whole scan (neck, abdomen, skull base).
2. **Specialist finders:** a small model finds candidates (CT: MONAI lung nodule detector; MRI: a brain tumour
   model if its licence and size allow). It is the independent check CT/MRI lack, and its slices go to MedGemma.
3. **Measure:** the Kaggle eval compares even vs region slices and averages yes-probability over wordings.

No fine-tuning before the final: no time to do it and check it honestly.

## Contract (all parts code against this)

### Region slices: `src/cxr/volume/regions.py` (Part R)
- `organ_mask(series, cfg=None) -> np.ndarray[bool] (z, y, x)`, a cheap mask computed on the CPU without a model.
  - CT: air-like voxels (HU between `-1000` and `-300`) inside the body, the outside air removed.
  - MR: foreground inside the head.
  - Thresholds in `configs/volume.yaml` under `regions:`.
- `region_range(series, cfg=None) -> tuple[int, int]` (first, last 0-based slice holding enough organ; the whole
  range when nothing is found, so a bad mask never hides the scan).
- `chat_slices(series, max_slices, focus=(), cfg=None) -> list[int]`, sorted and unique, at most `max_slices`.
  - `focus` slices (from a finder) come first, each with its neighbours if room allows.
  - The rest is an even spread over `region_range`.
  - `shown_slices` in `src/cxr/vlm/volume_chat.py` calls this.
  - The slice-choice rule is part of the yes/no fingerprint: `request_sha256` must change, so old cut-offs retire.

### Findings: `backend/services/study_findings.py` (Part N owns the file)
- A finder per modality: `FINDERS: dict[str, Callable[[Series], list[dict]]]`. Part N adds `"CT"` and Part M adds
  `"MR"` (one line).
- Run after an upload, in a background thread; never blocks the upload or the viewer. Stored as
  `UPLOAD_DIR/studies/<study_id>/findings.json`.
- `get_findings(study) -> dict`:
  ```
  {"status": "pending" | "done" | "unavailable" | "error",
   "model": "<name and version>", "notice": "<experimental text>",
   "items": [{"kind": "nodule" | "tumour", "slice": <0-based z of the centre>, "slices": [first, last],
              "center": [z, y, x] (voxels), "size_mm": <float>, "score": <0..1>}]}
  ```
  - `unavailable`: the weights or the package are missing, or the feature is switched off in the config.
  - `error` logs only the exception type.
- `GET /api/studies/{study_id}/findings` (login required; 404 when CT/MRI is off) returns that dict.
- The chat reads `get_findings` through an import with fallback, as Part D did. When the status is `done`, the
  item slices are the `focus` for `chat_slices`, and the system text gets one line naming them ("A detector
  flagged slices 88-94; it can be wrong."). Never a finding the detector did not report.
- Weights live outside git (`models/` is git-ignored). `scripts/fetch_models.py` (`--debug`, `--config`)
  downloads them, pinned by sha256. The app works without them: status `unavailable`.

## Parts
| Part | Branch owner | Owns |
|---|---|---|
| R, region slices + chat | agent | `src/cxr/volume/regions.py`, `src/cxr/vlm/volume_chat.py`, `backend/services/study_chat.py`, `frontend/src/components/StudyChat.jsx` (show the tuned yes/no), `regions:` in `configs/volume.yaml` |
| N, CT nodule detector | agent | `src/cxr/volume/nodules.py`, `backend/services/study_findings.py`, findings endpoint, `scripts/fetch_models.py`, `findings:` in `configs/volume.yaml`, findings panel in `frontend/src/components/StudyView.jsx` (list + jump to slice + box on the slice) |
| M, MRI tumour check | agent | licence and feasibility first; if fine, `src/cxr/volume/tumour.py` and one `FINDERS` line; otherwise a written verdict only |
| E2, eval + minors | agent | `scripts/volume_eval.py` / `configs/volume_eval.yaml` (region vs even slices, wording average), translated loader errors (`backend/api/v1/endpoints/studies.py`, `frontend/src/api.js`, `i18n.js`), tests for `scripts/fetch_demo_studies.py` |

## Honesty rules for scores
- The MONAI nodule detector was trained on LUNA16. **Scoring it, or MedGemma with its slices, on LUNA16 is
  invalid** (it has seen those scans). Score the detector pipeline only on scans outside LUNA16 (for example LIDC-IDRI
  scans LUNA16 excluded), or report it as not measured.
- The same holds for any MRI model trained on BraTS: never score it on BraTS.
- Region slices use no training data, so they can be scored on LUNA16 and BraTS/IXI as planned.
