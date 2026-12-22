# Demo CT and MRI studies

Public, de-identified studies for showing the experimental CT/MRI feature of AvicennaX. Research only:
not for clinical use, and nothing the app says about them is a diagnosis. Re-create this folder with
`python scripts/fetch_demo_studies.py` (it is git-ignored). Slice numbers count from 1 at the feet end
(inferior), after sorting by slice position. Image left is patient right (radiological convention).

Total: 163 MB in 5 studies. No account, login or click-through agreement is
needed for any of them; TCIA asks users to follow its Data Usage Policy
(https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/), which for these collections
means the CC licence below and citing the data.

Privacy, checked on 2026-12-22 with pydicom/nibabel header reads: every DICOM has PatientIdentityRemoved =
YES, an empty birth date, institution, referring physician and accession number; PatientName is empty
(LIDC) or the same public research code as PatientID (UPENN-GBM); study dates are shifted. Sex and age are
kept in some files (the app must not store them anyway). Faces: the UPENN-GBM DICOM series have the face
region blanked to zero (seen on the images and on a depth map from the front; the TCIA page does not say
so in words), and AOMIC was defaced with pydeface (nose and mouth removed, Snoek et al. 2021). Chest CT
includes no face.

## chest_ct_nodule

- What: Chest CT, one lung nodule marked by all 4 LIDC readers
- Finding: Solid nodule about 24 mm across in the posterior left lung at about the level of the carina, on slices 87-95 of 133 (clearest around 91); image right, lower half (patient left, posterior). Location from the 4 readers' LIDC DICOM-SEG annotations.
- Modality: CT; size 70.0 MB
- Source: LIDC-IDRI, subject LIDC-IDRI-0001; TCIA NBIA API, SeriesInstanceUID 1.3.6.1.4.1.14519.5.2.1.6279.6001.179049373636438705059720603192
- Collection page: https://www.cancerimagingarchive.net/collection/lidc-idri/
- Licence: CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)
- Cite: Armato III SG, McLennan G, Bidaut L, et al. Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive, 2015. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX. Publication: Armato SG 3rd et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. Medical Physics 38: 915-931, 2011. https://doi.org/10.1118/1.3528204. TCIA: Clark K et al. J Digit Imaging 26: 1045-1057, 2013. https://doi.org/10.1007/s10278-013-9622-7

## chest_ct_normal

- What: Chest CT, near-normal: no nodule of 3 mm or more marked by any LIDC reader
- Finding: Lungs largely clear on review of every 7th slice; 81-year-old, chest and upper abdomen. LIDC readers look only for nodules, so other findings (e.g. slight dependent change at the lung bases) were not graded. Not radiologist-confirmed as normal: call it near-normal.
- Modality: CT; size 61.6 MB
- Source: LIDC-IDRI, subject LIDC-IDRI-0189; TCIA NBIA API, SeriesInstanceUID 1.3.6.1.4.1.14519.5.2.1.6279.6001.278660284797073139172446973682
- Collection page: https://www.cancerimagingarchive.net/collection/lidc-idri/
- Licence: CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)
- Cite: Armato III SG, McLennan G, Bidaut L, et al. Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive, 2015. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX. Publication: Armato SG 3rd et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. Medical Physics 38: 915-931, 2011. https://doi.org/10.1118/1.3528204. TCIA: Clark K et al. J Digit Imaging 26: 1045-1057, 2013. https://doi.org/10.1007/s10278-013-9622-7

## brain_mri_tumour

- What: Brain MRI, T1 post-contrast, glioblastoma (defaced)
- Finding: Ring-enhancing mass with a necrotic centre in the right temporal lobe extending up to the right basal ganglia, compressing the right lateral ventricle; enhancement on slices about 85-123 of 192 (largest around 100-111), oedema up to about 135. Image left is patient right.
- Modality: MR; size 19.4 MB
- Source: UPENN-GBM, subject UPENN-GBM-00002; TCIA NBIA API, SeriesInstanceUID 1.3.6.1.4.1.14519.5.2.1.308898184688192356793390586849973896265
- Collection page: https://www.cancerimagingarchive.net/collection/upenn-gbm/
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Cite: Bakas S, Sako C, Akbari H, et al. Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients from the University of Pennsylvania Health System (UPENN-GBM) (Version 2) [Data set]. The Cancer Imaging Archive, 2021. https://doi.org/10.7937/TCIA.709X-DN49. Publication: Bakas S et al. The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics. Scientific Data 9: 453, 2022. https://doi.org/10.1038/s41597-022-01560-7. TCIA: Clark K et al. J Digit Imaging 26: 1045-1057, 2013. https://doi.org/10.1007/s10278-013-9622-7

## brain_mri_tumour_flair

- What: Brain MRI, FLAIR, same patient and visit as brain_mri_tumour (defaced)
- Finding: Bright FLAIR signal (tumour and oedema) in the right temporal lobe and right deep white matter on slices about 24-48 of 60 (largest around 36-46). Same tumour as brain_mri_tumour.
- Modality: MR; size 6.1 MB
- Source: UPENN-GBM, subject UPENN-GBM-00002; TCIA NBIA API, SeriesInstanceUID 1.3.6.1.4.1.14519.5.2.1.74959210626421264963078150067043317963
- Collection page: https://www.cancerimagingarchive.net/collection/upenn-gbm/
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- Cite: Bakas S, Sako C, Akbari H, et al. Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients from the University of Pennsylvania Health System (UPENN-GBM) (Version 2) [Data set]. The Cancer Imaging Archive, 2021. https://doi.org/10.7937/TCIA.709X-DN49. Publication: Bakas S et al. The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics. Scientific Data 9: 453, 2022. https://doi.org/10.1038/s41597-022-01560-7. TCIA: Clark K et al. J Digit Imaging 26: 1045-1057, 2013. https://doi.org/10.1007/s10278-013-9622-7

## brain_mri_normal

- What: Brain MRI, T1-weighted 3D, healthy volunteer (defaced with pydeface), NIfTI
- Finding: No known abnormality (healthy volunteer). 160 x 256 x 256 voxels of 1 mm, stored L-A-S, so 256 axial slices after reorientation. Nose and mouth removed by pydeface.
- Modality: MR; size 6.1 MB
- Source: OpenNeuro ds003097 (AOMIC-ID1000), subject sub-0001; https://s3.amazonaws.com/openneuro.org/ds003097/sub-0001/anat/sub-0001_run-1_T1w.nii.gz
- Collection page: https://openneuro.org/datasets/ds003097
- Licence: CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/)
- Cite: Snoek L, van der Miesen MM, Beemsterboer T, van der Leij A, Eigenhuis A, Scholte HS. The Amsterdam Open MRI Collection, a set of multimodal MRI datasets for individual difference analyses. Scientific Data 8: 85, 2021. https://doi.org/10.1038/s41597-021-00870-6. Data: AOMIC-ID1000, OpenNeuro ds003097 v1.2.1, https://doi.org/10.18112/openneuro.ds003097.v1.2.1
