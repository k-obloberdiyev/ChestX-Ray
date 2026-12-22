# A fair score for the CT nodule finder: plan (approved 2026-12-22)

Research only, never a diagnosis. The finder is MONAI's detector (Part N, not merged). It was trained on LUNA16, so its
accuracy in our app is not known yet.

## Data, counted on 2026-12-22, nothing downloaded
- LIDC-IDRI has 1018 chest CTs. LUNA16 took 888. The other **130 scans (123 patients)** were left out, and none of those
  patients has another scan in LUNA16. 8.8 GB, CC BY 3.0.
- Up to four radiologists marked the nodules in each scan (`LIDC-XML-only.zip` on the same TCIA page).
- **What it can and cannot show:** new patients, but from the hospitals the detector was trained on, and LUNA16 left most of
  them out for slices thicker than 2.5 mm or for gaps. So it is a hard test for thick slices, not a test on another hospital.

## Rules, fixed before any scan is scored
- True nodule: 3 mm or larger, marked by at least 3 of the 4 radiologists (LUNA16's own rule). Marks by fewer readers, under
  3 mm, or "not a nodule" count neither for nor against the detector.
- Found: a candidate's centre lies within the nodule's radius.
- As the app shows it (score 0.5 or more, at most 5): share of nodules found and wrong marks per scan, with 95% intervals by
  patient. Also the whole curve and LUNA16's average (CPM).
- Nothing is tuned on these scans. The threshold stays 0.5 whatever the result.
- Scans the app refuses (missing slices, for example) are counted and reported, not dropped in silence.

## Steps, all on Kaggle, no HF_TOKEN
1. Convert the 130 scans through the app's own loader and read the radiologists' marks. Check marks against pictures on a few.
2. `scripts/score_nodules.py` + `configs/nodule_score.yaml`, with `--debug` and CPU tests.
3. One GPU run, then the numbers go into PROGRESS.md and `docs/NODULE_DETECTOR.md`.

## What went differently (2026-12-23)
- Scored again after a bug was found (monai 1.6 shifted every mark), then with only the lung area searched. All scores are in
  `docs/NODULE_DETECTOR.md`.
- A stricter cut-off was tried on these scans, against the rule above. It is not in the app unless the user decides so.

These 130 scans also stay untouched as the outside test for our own CT model later.
