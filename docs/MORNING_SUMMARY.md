# Morning summary, 2026-12-22: CT and MRI for the grand final

## Where things stand
- **Built:** chest CT and brain MRI in AvicennaX. Upload a DICOM folder, a zip or a NIfTI file, scroll through
  the slices, and ask MedGemma about them. Every screen says "Experimental - not validated".
- **Where it lives:** branch `ct-mri`, PR #6 (merged once GitHub's checks pass).
- **Checked:** 503 tests pass on CPU, lint is clean, and the browser run below works.
- **Not checked:** MedGemma has not yet answered about a real CT or MRI, and has not run inside the app on a GPU.
  Two Kaggle runs need you (below). Until they run there are no accuracy numbers, so please don't quote any to
  investors.

## What you need to do (about 5 minutes of clicks)
Kaggle notebooks pushed from the command line cannot read your `HF_TOKEN` secret, so MedGemma cannot download in
them. Start both from the Kaggle editor:

1. **X-ray inside the app:** open notebook `avicennax-app-gpu-check`.
   - Add-ons > Secrets: tick `HF_TOKEN`.
   - Run All with `N_IMAGES = 1`, then with `5`.
   - Paste me the last cell's output.
2. **CT/MRI accuracy:** open notebook `avicennax-volume-test`.
   - Tick `HF_TOKEN`. Set GPU T4 x2 and internet on.
   - Run All with `RUN = "smoke"` (about 15 minutes).
   - Then set `RUN = "full"` and use Save Version > Save & Run All (6-10 hours; it can run while you do other things).
   - Paste me the last cell's output.
   - After the full run I copy its cut-off file into `configs/volume_cutoffs.json`, so the chat can show a tuned yes/no.
3. **Demo day:** top up Runpod with your $2-3 only then. Run `python scripts/app_gpu_check.py --mode remote ...`
   on the pod first: it proves the model-server path the demo uses. Use Python 3.11 there.
4. **Scheduled backup tasks** (`avicennax-ctmri-resume-1/-2`): they check whether this session is still running
   and stop if it is. Delete them if you no longer want them.

## Demo studies (public, in `demo/studies/`, not in git)
Run `python scripts/fetch_demo_studies.py` on the demo machine. Licences are in `docs/DEMO_STUDIES.md`.

| Study | What to show |
|---|---|
| `chest_ct_nodule` (LIDC-IDRI-0001, 133 slices) | Lung window, slices 87-95 (clearest 91): a 24 mm nodule in the left lung, at the back |
| `chest_ct_normal` (LIDC-IDRI-0189, 117 slices) | For comparison |
| `brain_mri_tumour_flair` (UPENN-GBM, 60 slices) | Slices 24-48 (largest 36-46): bright tumour and oedema on the patient's right |
| `brain_mri_tumour` (UPENN-GBM T1 with contrast, 192 slices) | Slices about 85-123 (largest 100-111): ring-enhancing tumour |
| `brain_mri_normal` (AOMIC, 256 slices, NIfTI) | A normal brain; choose MRI when you upload it |

Slice numbers are the viewer's (from 1 at the feet end). Image left is the patient's right.

## What was done overnight
- **Parts, built by separate agents and merged into `ct-mri`:**
  - A, loading (DICOM/NIfTI, windows, model input)
  - B, upload and storage API
  - C, viewer and pages
  - D, chat
  - E, accuracy test
  - S, demo studies
  - the app GPU check
- **I added:** an end-to-end test (upload → chat → viewer) and a browser run on a throwaway database (your real
  database and uploads were not touched).
- **A fresh reviewer read the whole branch.** I fixed its two important findings, each with a test that failed first:
  - a small compressed upload could decompress into gigabytes and kill the server; there is now a study-wide
    voxel cap, checked before any pixel is decoded, and deflated DICOM is refused;
  - a long sagittal MRI series could be chosen and described to the model as axial; only axial series are shown now.
  - Also fixed: a too-large CT/MRI upload showed the X-ray limit (50 MB) instead of the study limit.

## Left as they are (minor, from the review)
- Loader error messages (for example "A series has 3 slices…") are in English, also for uz/ru users.
- The backend can send a tuned yes/no event for CT/MRI that the chat screen does not show yet. Today it sends
  nothing, because there is no cut-off file. Add it once the full Kaggle run has produced cut-offs.
- An MRI chat request reads the whole volume before checking whether the model is on.
- `scripts/fetch_demo_studies.py` has no tests.

## What to say honestly about accuracy
- Research says MedGemma 1.5 gets about 61-65% on balanced CT/MRI yes/no questions. One paper found its CT
  reports scored below a report from the wrong patient. Brain MRI models tend to over-call disease.
  Details: `docs/MODEL_RESEARCH.md`.
- So present CT/MRI as a working pipeline and viewer, with the model's answer as an experimental draft, not as
  validated accuracy. The X-ray side is the part with measured numbers.
- No radiologist has checked any of it.
