# Hridoy: heart-murmur triage for children, tested on a locked test set and on four external datasets

**Tagline:** Stethoscope recordings in, Refer / Re-record / No murmur found out, with the evidence for every answer. Runs in the browser, in English and Bangla.

## The problem and who has it

A heart murmur in a child can be the first sign of a hole in the heart, a narrow or leaking valve, or rheumatic heart disease, which is still the most common acquired heart disease of children and young people in low- and middle-income countries. What a murmur sounds like is well taught. What is missing is attention: a trained ear next to every child. In Bangladesh, a child is much more likely to meet a health worker with a stethoscope than a paediatric cardiologist.

Hridoy (হৃদয়, Bangla for "heart") is for that health worker. They record the heart at four chest sites, live on a phone or from an electronic stethoscope. Hridoy listens to every recording and says which children a clinician should hear first.

## What it does

* A chest map guides the health worker through four sites, and a live quality meter says when to hold still or find a quieter room.
* Each recording gets a heart-band spectrogram, a quality score and a murmur score from a small CNN. The child's score is the loudest site.
* A rule fixed before testing decides: **Refer** if the score is at least 0.528 (set on cross-validation to catch 90% of murmurs), **Re-record** if it is lower but even the best recording is noisy, **No murmur found** otherwise. Bad audio can only turn an all-clear into a re-record; it can never hide a referral.
* **Safety layer (version 2).** Before the network, four signal checks (clipping, signal-to-noise, Butterworth heart-band energy, steady beat) send a bad recording back with a reason the health worker can act on. Across sites, a noisy site can never clear a child: fewer than two clean sites, or a noisy site that scored high, means Re-record. After the network, a **borderline** flag and an **unfamiliar recording** flag (the sound is unlike anything in training) ask for a second look.
* For every recording the demo shows the waveform, the spectrogram, **where the network listened** (class activation map), the heart cycle (S1, systole, S2, diastole) and an approximate heart rate.
* A bilingual referral slip summarises the result for the family and the next clinician, and saves as a PDF.
* The demo also lets judges drag the refer line over every test child's score and watch the trade-off, and shows six locked-test children, including a missed murmur and a false referral.

## Method

* **Data:** CirCor DigiScope v1.0.3 (PhysioNet, ODC-By): 942 rows, 3,163 recordings, 20 hours, from Northeast Brazil, each file checked against PhysioNet's SHA-256 list.
* **Leak-free split:** 70 children appear twice, so I group by child (872 children), stratify on murmur x outcome, and lock 25% (236 children) as the test set before any training.
* **Signal processing:** 64 ms Hann frames every 20 ms, log power from 31 to 766 Hz, standardised per recording; a quality score from the autocorrelation of the 31 to 156 Hz envelope at heart-rate lags.
* **Model:** 4-block CNN, 46,609 weights, on 4 s windows, trained with crops, SpecAugment-style masking and class weighting; 5-fold cross-validation, then one final model.
* **Baselines:** refer everyone, refer no one, and a random forest on demographics plus per-site signal statistics.
* **External tests, frozen model and threshold:** BMD-HS (National Institute of Cardiovascular Diseases, Dhaka, echo-confirmed valve disease), PASCAL set B (DigiScope stethoscope, Recife) and set A (iPhone app), and PhysioNet 2016 (3,240 recordings from six databases).
* **Calibration and decision curve:** Platt scaling fitted on cross-validation only; expected calibration error and net benefit on the locked test set.
* **Safety layer:** per-recording thresholds from training percentiles; the multi-site rule chosen on cross-validation; Ledoit-Wolf Mahalanobis distance on the network's 64-number embedding for the unfamiliar flag; exact class activation maps (equal to Grad-CAM for this architecture); a softmax-plus-Viterbi heart-cycle segmenter trained on CirCor's expert annotations; ONNX export checked against PyTorch.
* **17 automatic tests** (pytest): no split leak, safe decision rules, thresholds equal the training fit, browser equals Python, README numbers equal the results files.
* **Stress test:** noise, mains hum, cheap-microphone filters, clipping, shorter recordings and fewer sites, applied to the locked test recordings.
* **Browser:** FFT, spectrogram, quality score, CNN, signal checks, embedding distance, activation map and segmenter re-implemented in plain JavaScript; scores match Python to a largest difference of 1.1e-7 on 40 held-out recordings, and the segmenter agrees frame for frame.

## Evaluation

**Task:** child-level murmur detection (expert label Present vs Absent). **Reference:** CirCor expert annotations and the cardiologist's overall outcome; in Dhaka, echo-confirmed valve disease. **Measurement:** thresholds chosen only on 5-fold cross-validation inside 706 training children; the locked test set opened once; Wilson intervals for proportions, 2,000-resample bootstrap for AUROC and cost; seed 42.

| Locked test set | Hridoy | Random forest | Refer everyone |
|---|---:|---:|---:|
| AUROC (95% CI) | **0.916** (0.855 to 0.968) | 0.748 (0.654 to 0.837) | |
| Sensitivity | **86.7%** (39/45) | 93.3% (42/45) | 100% |
| Specificity | **87.9%** (153/174) | 20.1% (35/174) | 0% |
| Referred per 100 children | **35.6** | 81.8 | 100 |
| Murmurs missed per 100 children | 2.5 | 1.3 | 0 |
| PhysioNet 2022 cost per child | 15,479 | **11,806** | 14,841 |

Hridoy sends fewer than half as many children for a closer look as the baseline (36 against 82 per 100) while catching almost as many murmurs (39 against 42 of 45). All 6 misses were soft grade I/VI murmurs; grades II and III were caught every time (all 942 children: 28/28 and 46/46; grade I/VI 85/104). Against the world: the 2022 PhysioNet Challenge's best murmur entry scored 0.780 weighted accuracy on its hidden test set and fifth place 0.767; Hridoy scores 0.767 on my locked test set. Different test sets, so that is context, not a ranking.

**Trained in Brazil, tested in Dhaka.** On 108 BMD-HS patients (87 valve disease, 21 normal), with no retraining, AUROC was **0.930** (0.875 to 0.974): the scores still separate disease from health. But the Brazilian line referred only 28 of 87 patients with disease (and 0 of 21 healthy). Re-setting only the line on local data with 5-fold cross-validation referred 70 of 87 and still cleared all 21 healthy patients. Mitral regurgitation was caught well (9/11 at the frozen line); diastolic-only disease (aortic regurgitation, mitral stenosis) was not caught at all (0/20), because CirCor contains a single diastolic murmur. Lesson: every new clinic must re-set the line before use.

**Three more datasets, same frozen model.** PASCAL set B (DigiScope digital stethoscope, Recife, murmur labels): AUROC **0.944** (0.91 to 0.97), and the frozen line worked unchanged, catching 86 of 95 murmurs and clearing 268 of 320 normal recordings. It comes from the same hospital network and device family as CirCor, so it is a newer, separate sample rather than a fully independent one, and it supports reading Dhaka as a device and population shift. PASCAL set A (the public with an iPhone app): AUROC 0.68 and 4 of 34 murmurs caught, so phone-app recordings are not supported. PhysioNet 2016 (3,240 recordings, "any abnormal heart"): AUROC 0.69 overall and 0.40 on one database, the honest ceiling of a murmur detector used as a general heart test.

**Calibration and net benefit.** With Platt scaling fitted on cross-validation only, the expected calibration error on test is 0.054 and the Brier score 0.071 (baseline 0.140). Hridoy's net benefit is above "refer everyone" and the baseline at every threshold probability from 6% to 60%.

**Stress test.** Removing everything below 300 Hz (a poor microphone) kept AUROC at 0.922; clipping changed almost nothing. Noise at equal loudness to the heart sounds cut sensitivity to 62%. Strong 50 Hz mains hum made Hridoy ask for a re-record for 59% of children rather than guess. Recordings of 4 s instead of the full ~20 s cut specificity from 88% to 68%. If only two sites can be recorded, pulmonary and tricuspid were best on cross-validation (AUROC 0.961) and on test (0.951).

**Safety layer (secondary evidence: thresholds from training data, but the test set had been opened once for version 1).** On cross-validation version 2 referred 45 instead of 48 children without a murmur at the same sensitivity and cut the cost per child from 15,335 to 14,433. On test it sent 2 of version 1's 6 missed murmurs back for a new recording instead of clearing them, and the cost per child fell from 15,479 to 14,544, just below "refer everyone" (14,841). The price: 15% of children record again (version 1: 8%). The unfamiliar flag fired on 1.1% of clean test recordings, 35% under heavy noise and **100% of Dhaka recordings**: it would have warned that clinic to re-set the line. The heat map is 1.17 times stronger in systole than in diastole on murmur recordings (95% CI 1.11 to 1.22; 0.99 without a murmur). The segmenter labels 73% of frames like the experts and is 9.5 bpm off on heart rate. One idea failed: telling the chest site from the sound alone was right only 51% of the time (chance 25%), so I did not ship a wrong-site warning.

**Where it stops being useful.** A murmur is not a diagnosis: 114 test children had an abnormal heart and only 37 had an audible murmur, so under the PhysioNet cost model murmur-only triage costs more than referring everyone. Positive predictive value is 65% at this test set's prevalence but 27% at 5% and 3.5% at 0.5%, so mass screening would mostly produce false alarms. It is weak on soft murmurs, blind to diastolic murmurs, needs local calibration on a new device or population, does not work on phone-app recordings, and is not a general heart test.

## Who benefits, and who could be harmed

* **Benefits:** health workers who screen many children but cannot get a cardiologist to listen to each one, and children whose murmur would otherwise wait.
* **Harmed by a miss:** a child with a soft or diastolic murmur from a real defect who is told "no murmur found". Also a child with heart disease but no murmur, who passes Hridoy as they would pass a stethoscope.
* **Harmed by a false referral:** families who travel, pay and worry for nothing (21 of 174 test children without a murmur), and a scarce echo clinic.
* **Harmed by misuse:** using it at a new clinic without re-setting the line would miss most disease, as the Dhaka test shows.

## Limitations

* Trained on one dataset and one recording setup; phone-app recordings fail and home-made stethoscopes are untested.
* PhysioNet 2016 and PASCAL are evaluated per recording without subject IDs, so their intervals are too narrow.
* Labels are expert listening, not echocardiography (except in the Dhaka test).
* Only 6 neonates in the training data.
* Re-records are unproven: version 2 sent 2 of the 6 test misses back for a new recording, but nobody was actually re-recorded, so I cannot say the second recording would catch them. The version-2 test numbers are secondary because the test set had been opened once before.
* Modest test set (45 murmurs) and only 21 healthy patients in Dhaka, so intervals are wide.

## What I would do with another month

1. A calibration study at a paediatric cardiology clinic in Dhaka, recording children who are getting an echo anyway (with ethics approval and consent).
2. Train on openly licensed diastolic murmurs, then re-test on BMD-HS.
3. Build and test the phone stethoscope from the demo against the stress-test specification.
4. Feed the heart-cycle labels into the network so it compares systole with diastole directly, aimed at soft murmurs.
5. Prove or drop the re-record rule with children who are actually re-recorded, and test the safety layer on a fresh test set.

## Built with

Python, PyTorch, ONNX Runtime, NumPy, SciPy, pandas, scikit-learn, Matplotlib, plain JavaScript (Web Audio, Canvas, SVG), jsPDF, Google Colab, GitHub Pages.

## Attribution

CirCor DigiScope Phonocardiogram Dataset v1.0.3, PhysioNet (2022), doi:10.13026/tshs-mw03, ODC-By 1.0; Oliveira J.H. et al., IEEE JBHI (2021). BUET Multi-disease Heart Sound Dataset (c) 2024 mHealth Lab, CC BY-NC-ND 4.0, used for evaluation only; Ali S.N. et al., Computer Methods and Programs in Biomedicine Update (2026). PhysioNet/CinC Challenge 2016: Liu C. et al., Physiological Measurement (2016), ODC-By 1.0. PASCAL Classifying Heart Sounds Challenge: Bentley P. et al. (2011); Gomes E.F. et al., HEALTHINF (2013); used through the Kaggle "Heartbeat Sounds" repackaging, evaluation only. Cost model and Challenge results: Reyna M.A. et al., PLOS Digital Health (2023). PhysioNet: Pollard T. et al., Nature Health (2026). Clinical background: Islam & Majumder, Indian Heart Journal (2016). Fonts: Atkinson Hyperlegible, Hanken Grotesk, Hind Siliguri, Inter (SIL OFL). AI tools: I used Claude (Anthropic) as an AI assistant to help write the code, the browser demo and the documentation.
