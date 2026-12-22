# Our own CT and MRI models: plan (2026-12-22, for the next session)

Goal from the user: build our own CT and MRI models, or at least get the highest honest scores possible.
Research only, never a diagnosis. The grand final is about 2026-12-25.

## Ground rules (carry these into every step)
- **No heavy work on the user's Mac.** Training, inference, tests and builds run on Kaggle (or Colab).
  `python scripts/kaggle_ci.py [--tests ...]` runs lint, tests and the frontend build on Kaggle. Training gets its own
  private Kaggle notebook pushed with the CLI. Only git, file edits and the kaggle CLI run locally.
- **Kaggle limits:** about 30 GPU hours a week, 12 h per session, T4 x2 or P100. A CLI-pushed notebook cannot read
  the `HF_TOKEN` secret, so anything that needs gated MedGemma must be started by the user from the Kaggle editor.
  Our own models need no token, so their training can be pushed and run from the CLI.
- **Honest scores only:** split by patient; pick checkpoints, thresholds and settings on validation; score the test
  split once; report confidence intervals and controls. Never score a model on data it, or its pretrained weights,
  were trained on (BraTS-trained on BraTS/UPENN-GBM/UCSF-PDGM; LUNA16-trained on LUNA16/LIDC-IDRI).
  The MIMIC-CXR split and the data rules in CLAUDE.md still hold.
- CLAUDE.md: plan first and wait for approval; ask before a dependency over 100 MB; configs, `--debug`, `--config`,
  CPU tests under 60 s (run on Kaggle).

## Where things stand
- `main` has CT/MRI upload, viewer and MedGemma chat (PR #6). Branch `ct-mri-accuracy` (local, not pushed) adds
  region slices (MedGemma sees only lung or brain slices) and `scripts/kaggle_ci.py`.
- **Update, 2026-12-22:** the baseline, our MRI model, Raidionics and the CT nodule detector are all scored; numbers in
  `PROGRESS.md`, Phase 14. MedGemma alone cannot see lung nodules (AUC 0.608); the nodule detector finds 88%.
- Stopped, unreviewed work in worktrees (see the handoff note): MONAI lung nodule detector wiring (Part N), Raidionics
  FLAIR/T1c tumour checker (Part M, licence BSD-2-Clause, verdict in its `docs/MRI_CHECKER.md`), eval update with
  even vs region slices and translated loader errors (Part E2).

## Options, most realistic first

### MRI 1: our own single-sequence tumour segmenter (best first target)
- **Task:** brain tumour mask from FLAIR alone (our uploads are one series), so it works on what doctors upload.
- **Data: not BraTS** (the user's decision, 2026-12-22), and nothing that needs an access request. Checked on 2026-12-22:

  | Data | What it gives | Access | Use |
  |---|---|---|---|
  | [UTSW-Glioma](https://www.cancerimagingarchive.net/collection/utsw-glioma/) | 625 glioma patients before surgery, FLAIR, T1, T1 contrast, T2; automatic masks for all, corrected by hand for 362; skull removed, SRI24, 1 mm | Open, CC BY 4.0, 22.9 GB; full copy on Kaggle (`angatroshan/utsw-glioma`, unofficial: compare a few files with TCIA) | **Train the FLAIR model** |
  | [Erasmus Glioma Database](https://pmc.ncbi.nlm.nih.gov/articles/PMC8203723) | 774 glioma patients with FLAIR and T1 contrast, 374 manual whole-tumour masks; described as defaced | Email servicedesk@health-ri.nl (not the XNAT portal), then the user signs the data usage agreement | Not used: too much paperwork; optional outside test later |
  | [Bonn set, ds004199](https://github.com/OpenNeuroDatasets/ds004199) | 85 healthy controls, all with FLAIR (counted); all 170 FLAIR scans are 1.2 GB | Open, CC0 | False alarms on normal brains |
  | [ReMIND](https://www.cancerimagingarchive.net/collection/remind/) | 114 surgery patients, defaced; 67 tumour masks drawn on T1 contrast, 18 on FLAIR (counted) | Open, CC BY 4.0 | T1-contrast model, small FLAIR test |
  | [Cheng set](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) | 233 patients, 3064 single T1-contrast slices with masks and patient ids | Open; licence reported as CC BY 4.0, to confirm | Extra T1-contrast training |

  Rejected: BRISC (no patient ids, so no split by patient), Meningioma-SEG-CLASS (restricted licence),
  Brain-Mets-Lung (skull removed, labelled as BraTS 2023 data). To confirm before training: that the
  Kaggle copy of UTSW matches TCIA, and that the skull is present in Bonn and ReMIND.
- **Main route:** FLAIR on UTSW-Glioma, split by patient into train / validation / test, fixed and saved before
  training. Test only on patients with hand-corrected masks: the automatic ones come from another model.
- **The skull:** UTSW brains have it removed, doctors' uploads do not. The app must remove it before our model runs
  (candidate: SynthStrip, made for any MRI sequence; check licence and size, ask before anything over 100 MB). The
  outside tests below use scans with the skull, through the same step, so they measure what the app would do.
- **Model:** 2D or 2.5D U-Net (a few neighbouring slices as channels), MONAI or plain PyTorch; trains in a few hours
  on a T4. A pretrained encoder is fine if its weights never saw the test data.
- **Metrics:** Dice of the whole tumour on the UTSW test split; false alarms on the 85 Bonn healthy controls; Dice on
  the ReMIND patients whose mask was drawn on FLAIR (at most 18, so a wide interval); Dice on BraTS as an outside test,
  fair because the model never saw it. Never train tumour vs normal as a yes/no across two hospitals: the model can
  learn the scanner.
- **Use in the app:** a finder in the `findings` contract (`docs/ACCURACY_PLAN.md`): its slices guide MedGemma and
  it is the independent check MRI lacks. Compare it with Raidionics on the UTSW test split, not on BraTS
  (Raidionics trained on it) or ReMIND (both use Brigham patients); say that UTSW is our model's home ground.

### CT 1: lung nodule detector trained by us
- **Data:** LUNA16 (CC BY 4.0, from LIDC-IDRI). The Kaggle mirror used so far has only parts 0-4 (445 of 888 scans):
  check for a full mirror. Use the official 10 subsets as folds; hold out whole subsets.
- **Model:** MONAI RetinaNet 3D (as the MONAI bundle) trained from scratch or 2.5D candidate detection plus a 3D
  classifier for false positives. Multiple 12 h sessions; checkpoint to the notebook output and resume.
- **Metric:** CPM (FROC: mean sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, 8 false positives per scan) on held-out subsets,
  with the official LUNA16 evaluation code. Look up published CPMs before claiming anything.
- **External check:** LIDC-IDRI scans that LUNA16 excluded, or another public nodule set.
- Larger and slower than MRI 1: likely after the final.

### Both: fine-tune MedGemma on CT/MRI (LoRA)
- As the X-ray LoRA: slices plus questions or report text. Biggest possible gain for the chat, but needs paired data
  (for example CT-RATE for chest CT; check its licence and size) and long GPU runs. The dataset-source trap applies:
  a tumour-vs-normal model trained on BraTS vs IXI can learn the scanner, not the disease; keep the source control
  near chance. After the final.

## Suggested order
1. User starts the two Kaggle editor runs (app X-ray check, CT/MRI baseline). Baseline numbers first.
2. Review and merge the stopped Parts N, M and E2 (pretrained finders for the demo), tests on Kaggle.
3. Build MRI 1 on Kaggle; report held-out and external numbers; wire it as a finder if it beats Raidionics on
   external cases.
4. After the final: CT 1, then MedGemma LoRA on CT/MRI.
