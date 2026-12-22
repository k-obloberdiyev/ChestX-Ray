# Our own brain tumour model on FLAIR: plan (2026-12-22, approved)

Research only, never a diagnosis. Background and other data sets: `docs/OWN_MODEL_PLAN.md`.

## Goal
Outline a glioma on one FLAIR series, as doctors upload it. The app shows the slices and gives them to MedGemma; it is
the independent check MRI lacks.

## Data, checked on 2026-12-22
- **Training: UTSW-Glioma**, CC BY 4.0, 625 patients, 362 with hand-corrected masks. On the one patient opened (BT0003)
  the masks line up with the FLAIR scan; 1 mm, 240 x 240 x 155, skull removed. The hand-corrected mask is smaller than
  the automatic one (123 vs 137 ml, Dice 0.93) and leaves out part of the bright rim: compare the two on all 362 first.
- **After checking all 625 (22 Dec, before any training):** all on one grid. Hand-corrected against automatic mask:
  median Dice 0.96. Any mask label counts as tumour; 30 hand-corrected masks use label 3 alone for the whole tumour.
  The dataset has two skull-stripped versions of each FLAIR scan, and each cuts tumour away in some patients, so we
  join them. Patients are left out for an empty mask, a mask mostly on empty scan, or an automatic mask under 3 ml
  (rules in `configs/mri_seg.yaml`): 9 patients, all with automatic masks only. Masks are scored only where the scan shows something.
- **False alarms: Bonn ds004199**, CC0, 85 healthy people. On the one opened, the skull is there and the face removed.
- **Outside tumours: ReMIND**, CC BY 4.0, at most 18 patients with a mask drawn on FLAIR.
- **Skull removal: SynthStrip**, weights 31 MB, MIT or CC BY 4.0, made for any MRI sequence, runs on a CPU.

## Approach
| Way | For | Against |
|---|---|---|
| **2.5D U-Net: 3 neighbouring slices in, the middle one's mask out (chosen)** | Works on thick slices, which many uploads have; fast on a CPU; pretrained encoder | Can miss context along the head |
| 3D U-Net on 1 mm volumes | Usually the best Dice on thin slices | Thick-slice uploads must be stretched to 1 mm; slower in the app |
| Fine-tune Raidionics | Strong start | Trained on BraTS, and not our own model |

- Encoder pretrained on ordinary photos (ImageNet), so it never saw any of these scans.
- Training varies slice thickness, brightness, rotation and scale, because uploads differ from UTSW.
- Exported so that the app needs no new package.

## Split, fixed and saved before training (seeded, by patient)
- Test: 70 hand-corrected patients, scored once. Validation: 50 hand-corrected.
- Training: the other hand-corrected patients plus those with automatic masks only (496: 242 + 254).
- Bonn: 25 people to choose the smallest tumour size worth reporting, 60 to measure false alarms once.

## Scores to report
- Dice on the 70 test patients with a 95% interval; share of tumours found.
- False alarms on 60 healthy people. Dice on the ReMIND patients (few, so a wide interval).
- The same numbers for Raidionics (Part M). UTSW is our model's home ground, and Raidionics may have seen ReMIND
  patients: say both.
- **Goes into the app only if** its test Dice is at least Raidionics' and its false alarms are no more than Raidionics'
  and at most 6 of 60. Otherwise we report the numbers and do not use it.

## Steps, all on Kaggle; no HF_TOKEN needed
1. Data check on all 625: missing files, labels, hand-corrected against automatic masks. Compare a few files with TCIA.
2. `configs/mri_seg.yaml`, `src/cxr/volume/segment.py`, `scripts/train_mri.py` (`--debug`, `--config`), CPU tests.
3. Short trial run, then training in one session (12 h limit), saving a checkpoint every epoch so it can resume.
4. Score once, with SynthStrip in front for Bonn and ReMIND. Write the numbers in PROGRESS.md.
5. Wiring into the app: separate step, after Parts N and M are reviewed.
