# Data card: CirCor DigiScope v1.0.3 as used in Hridoy

**Source.** The CirCor DigiScope Phonocardiogram Dataset, version 1.0.3, PhysioNet (2022), https://doi.org/10.13026/tshs-mw03. Open access, Open Data Commons Attribution License v1.0.

**Collection.** Two mass screening campaigns in Northeast Brazil (July to August 2014 and June to July 2015). Electronic auscultation at up to four standard sites: AV (aortic), PV (pulmonary), TV (tricuspid), MV (mitral), plus Phc for any other site. Recordings are 4 kHz, 5 to 65 s long (median 21.5 s).

**What I use.** The public training set: 942 rows, 3,163 recordings, 20.1 hours. I verified all 3,163 .wav files and `training_data.csv` against PhysioNet's SHA-256 list (`splits/SHA256SUMS_circor_v1.0.3.txt`). For the heart-cycle segmenter I also use the expert segmentation files (`.tsv`, S1 / systole / S2 / diastole): only the 3,156 whose SHA-256 matches the v1.0.3 list, training children to train and test children to test.

**Labels.**
* *Murmur:* Present (179), Absent (695), Unknown (68, the expert could not decide). Present children also have the sites where the murmur was heard, the loudest site, timing, shape, pitch, quality and grade (systolic Levine I/VI 104, II/VI 28, III/VI or louder 46; one diastolic-only).
* *Outcome:* the cardiologist's overall assessment, Normal (486) or Abnormal (456).
* *Ages:* neonate 6, infant 126, child 664, adolescent 72, not recorded 74 (70 of them pregnant patients).

**Repeat children.** 70 children took part in both campaigns and appear twice (140 rows), linked by `Additional ID`. I keep both rows of a child on the same side of every split, so there are 872 independent children.

**Split.** Grouped by child, stratified on murmur x outcome, seed 42: 706 training children in 5 cross-validation folds, 236 locked test children (45 Present, 174 Absent, 17 Unknown). File: `splits/patient_split.csv`. Fingerprint of the sorted test IDs (first 16 hex of SHA-256): `b6bff9b87ac6ebe9`.

**Site-level labels.** A recording is positive only if the child has a murmur and the expert heard it at that site (499 recordings). Recordings from other sites of a murmur child (117, "Absent_at_site") and from Unknown children (156) are not used for training, but they are scored at test time like every other recording.

**What this data cannot tell me.**
* One region, one programme, one recording setup. Results may not carry over to cheap phone-based stethoscopes, noisy wards or other populations.
* Murmur labels come from expert listening, not from echocardiography. Murmur and disease differ: 263 children with no murmur had an abnormal outcome, and 29 children with a murmur had a normal one.
* Only 6 neonates, so nothing can be said about the newborn period.
* Small subgroups (grade II/VI, adolescents, neonates) give wide confidence intervals.

---

# External test data: BMD-HS (evaluation only)

**Source.** BUET Multi-disease Heart Sound Dataset (c) 2024 mHealth Lab, https://github.com/sani002/BMD-HS-Dataset (commit 4745751), CC BY-NC-ND 4.0. Ali S.N. et al., Computer Methods and Programs in Biomedicine Update 9:100237 (2026).

**Collection.** National Institute of Cardiovascular Diseases, Dhaka. 109 patients, 8 recordings each (mitral, tricuspid, pulmonary, aortic; lying and sitting), 20 s, 4 kHz. Labels: aortic stenosis 37, aortic regurgitation 43, mitral regurgitation 38, mitral stenosis 38 (multi-label; 50 patients have more than one), normal 21; one patient with mitral valve prolapse has no label. Age bands 10-19 (5) to 70-79 (1); most are 20 to 49.

**How I use it.** Only to test the frozen model and frozen threshold, plus a cross-validated re-setting of the threshold alone. I do not train on it and I do not copy its audio or labels into this repository; `scripts/07_external_bmdhs.py` downloads it at the pinned commit.

**What it cannot tell me.** Mostly adults, so it says little about children directly; a disease label, not a murmur label; only 21 healthy patients, so specificity intervals are wide.

---

# External test data: PhysioNet/CinC 2016 (evaluation only)

**Source.** PhysioNet/CinC Challenge 2016 training set, Liu C. et al., Physiological Measurement 37(12):2181 (2016), ODC-By 1.0. 3,240 recordings in six databases (training-a to training-f: 409, 490, 31, 55, 2,141, 114), 2 kHz (resampled to 4 kHz), 665 labelled abnormal. Healthy subjects and patients, children and adults, mostly valve disease or coronary artery disease; each subject gave 1 to 6 recordings. Every file was checked against the database's own SHA-256 list.

**Limits for my use.** The label is the whole heart (normal/abnormal), not a murmur; no subject IDs, so recording-level intervals are too narrow.

# External test data: PASCAL (evaluation only)

**Source.** PASCAL Classifying Heart Sounds Challenge 2011 (Bentley P. et al.; Gomes E.F. et al., HEALTHINF 2013), through the Kaggle "Heartbeat Sounds" repackaging (GitHub mirror Hub-Varith/heartbeat-classification, commit 6faf9ca). Two independent copies agreed byte for byte on all 273 files they share.

**Content used.** Set B: DigiScope digital stethoscope, Real Hospital Português, Recife, Brazil, children, 4 kHz: 320 normal and 95 murmur recordings (including noisy ones), subjects identifiable from file names. Set A: the public with the iStethoscope Pro iPhone app, 44.1 kHz: 31 normal, 34 murmur, 40 artifact, 19 extra heart sound. Unlabelled files and extrasystoles are not used for the murmur metric.

**Limits for my use.** Set B shares a hospital network and device family with CirCor (earlier years), so it is not fully independent; set A is small and its labels come from the challenge organisers.
