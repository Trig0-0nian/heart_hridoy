<p align="center"><img src="assets/logo.png" alt="Hridoy" width="420"></p>

# Hridoy: heart-murmur triage for children, tested on a locked test set and on four external datasets

**Hridoy** (হৃদয়, Bangla for "heart") listens to a child's stethoscope recordings from up to four chest sites and answers **Refer**, **Re-record**, or **No murmur found**. It runs fully in the browser, in English and Bangla, with live microphone recording and a printable referral slip.

* **Live demo:** [https://trig0-0nian.github.io/heart_hridoy/](https://trig0-0nian.github.io/heart_hridoy/) (mirror: https://claude.ai/artifact/QmifWC3VMjffNE8ACCVYBR)
* **Demo video:** [`assets/hridoy_demo.mp4`](assets/hridoy_demo.mp4)
* **Rerun everything:** [`notebooks/Hridoy_reproduce_in_Colab.ipynb`](notebooks/Hridoy_reproduce_in_Colab.ipynb), Runtime > Run all

**Headline results.**
1. **Locked test set (219 labelled children, never used for training or tuning).** Hridoy caught **39 of 45 murmurs** (sensitivity 86.7%, 95% CI 73.8 to 93.7) and cleared **153 of 174** children without one (specificity 87.9%, 82.3 to 92.0). AUROC 0.916 (0.855 to 0.968) against 0.748 for a random forest baseline. All 6 misses were soft grade I/VI murmurs.
2. **External test in Dhaka (108 patients, echo-confirmed valve disease, no retraining).** The ranking held: AUROC **0.930** (0.875 to 0.974). But the line learned on Brazilian children was far too strict for these adults on a different stethoscope: it referred only 28 of 87 valve-disease patients (and none of the 21 healthy). Re-setting only the line on local data, with cross-validation, referred 70 of 87 while still clearing all 21 healthy patients. It is nearly blind to diastolic murmurs.
3. **Three more external datasets, same frozen model.** PASCAL B (DigiScope stethoscope, Recife, murmur labels): AUROC **0.944** and the frozen line worked unchanged (86/95 murmurs caught, 268/320 normal cleared). PASCAL A (public, iPhone app): AUROC 0.68, so phone-app recordings are **not** supported. PhysioNet 2016 (3,240 recordings, six databases, "any abnormal heart"): AUROC 0.69, because a murmur detector is not a general heart test.
4. **Stress test, calibration, decision curve.** It survives cheap microphones and clipping, degrades with noise, asks for a re-record when mains hum is strong, and needs about 20 s per site. Calibrated probabilities have an expected calibration error of 0.054 on test, and its net benefit beats "refer everyone" and the baseline at every threshold from 6% to 60%.

5. **A safety layer around the model (version 2).** Signal checks before the network (clipping, signal-to-noise, Butterworth heart-band energy, steady beat) send bad audio back with a reason; a multi-site rule never lets a noisy site clear a child; a borderline flag and an "unfamiliar recording" flag (Mahalanobis distance on the network's embedding) come after it. Every threshold was fit on training data or chosen on cross-validation. On the test set (secondary, see section 6) it sent 2 of version 1's 6 missed murmurs back for a new recording and cut the PhysioNet cost per child from 15,479 to 14,544, at the price of more re-records (8% to 15%). The unfamiliar flag fired on 1.1% of clean test recordings and on 100% of the Dhaka recordings.

I also report a result that goes against me: a murmur is not a diagnosis, and under the PhysioNet 2022 cost model murmur-only triage costs more per child than referring everyone.

<p align="center"><img src="results/figures/transport_map.png" width="760"></p>

---

## 1. The problem and who has it

Care is bottlenecked on attention, not knowledge. Doctors know what a heart murmur sounds like and what it can mean: a hole between the heart's chambers, a narrow or leaking valve, or the valve damage of rheumatic heart disease, which is still the most common acquired heart disease of children and young people in low- and middle-income countries (Islam & Majumder, 2016). What is scarce is a trained ear next to every child. In many places, including Bangladesh, a child is far more likely to meet a health worker with a stethoscope than a paediatric cardiologist.

Hridoy is for that health worker. It does not replace the cardiologist. It decides which children should go to one first.

## 2. What it does

1. The health worker records the heart at the four standard sites (aortic, pulmonary, tricuspid, mitral), live in the browser or from a file. A live quality meter tells them to hold still or find a quieter room.
2. For each recording Hridoy computes a heart-band spectrogram, a **quality score** (how regularly the beat repeats) and a **murmur score** from a small CNN.
3. Before scoring, each recording passes four signal checks (section 6). A recording that fails is not used, and the health worker sees why: clipped, too noisy, weak heart sound, or no steady beat.
4. The child's score is the loudest site, and a fixed rule decides. **Version 1** is the rule I froze before opening the test set; section 3 reports it:

| If | Then | Why |
|---|---|---|
| child score ≥ 0.528 | **Refer** | threshold chosen on cross-validation to catch 90% of murmurs |
| score < 0.528 and best quality < 0.338 | **Re-record** | a quiet recording of bad audio is not proof of a quiet heart |
| otherwise | **No murmur found** | |

   **Version 2** (the demo's rule, section 6) adds the signal checks: a clean site at or above 0.528 means Refer; fewer than two clean sites, a failed site that scored above the line, or no steady beat anywhere means Re-record; otherwise No murmur found, with a **borderline** flag when the best clean site scores above 0.275 and an **unfamiliar recording** flag when the sound is unlike anything in training.
5. The demo shows where the network listened (class activation map), the heart cycle (S1, systole, S2, diastole) and an approximate heart rate, and prints a bilingual (English and Bangla) referral slip or PDF for the family and the next clinician.

In both versions bad audio can only turn an all-clear into a re-record. It can never hide a referral.

## 3. Evaluation on the locked test set

**What I measure.** Child-level detection of a heart murmur (expert label Present vs Absent). Children the expert could not label ("Unknown") have no right answer, so I report what Hridoy does with them separately.

**Reference.** The CirCor DigiScope expert annotations (murmur, grade, sites) and the cardiologist's overall outcome (Normal/Abnormal).

**How I measure it.**
* **Leak-free split.** 942 rows belong to 872 distinct children: 70 children took part in both screening campaigns and appear twice (140 rows, linked by `Additional ID`). I group them so no child sits on both sides of any split, and I stratify on murmur x outcome.
* **Locked test set.** 25% of children (236) were set aside before any training: [`splits/patient_split.csv`](splits/patient_split.csv), fingerprint `b6bff9b87ac6ebe9`. I opened it once, after the decision rule was frozen.
* **Model choice and thresholds** use only 5-fold cross-validation inside the other 706 children.
* **Metrics.** Sensitivity and specificity with Wilson 95% intervals; AUROC with a bootstrap 95% interval (2,000 child-level resamples, seed 42); referrals and missed murmurs per 100 children screened; the PhysioNet 2022 Challenge cost per child; the Challenge's murmur weighted accuracy; positive predictive value at other prevalences.
* **Baselines.** Refer everyone, refer no one, and a random forest on age, sex, height, weight, pregnancy and simple per-site signal statistics (the idea behind the official PhysioNet example classifier).

| Locked test set | Hridoy CNN | Random forest | Refer everyone | Refer no one |
|---|---:|---:|---:|---:|
| AUROC (95% CI) | **0.916** (0.855 to 0.968) | 0.748 (0.654 to 0.837) | | |
| Sensitivity | **86.7%** (39/45) | 93.3% (42/45) | 100% | 0% |
| Specificity | **87.9%** (153/174) | 20.1% (35/174) | 0% | 100% |
| PPV / NPV | 65.0% / 96.2% | 23.2% / 92.1% | | |
| Referred per 100 children¹ | **35.6** | 81.8 | 100 | 0 |
| Murmurs missed per 100 children | 2.5 | 1.3 | 0 | 19.1 |
| PhysioNet cost per child² | 15,479 | **11,806** | 14,841 | 24,188 |
| Weighted accuracy (Challenge metric) | **0.767** | 0.544 | | |

¹ All 236 test children; Hridoy's count includes the 19 asked to re-record. ² Reyna et al. 2023 cost model, lower is better; 95% CI for Hridoy 12,814 to 17,914.

**Cross-validation (706 training children):** AUROC 0.963, sensitivity 90.3% (121/134), specificity 90.8% (473/521). The test set came out a little lower on both, inside its intervals.

**Against the world.** The 2022 PhysioNet Challenge was built on CirCor. On its hidden test set the best murmur entry (HearHeart) scored 0.780 weighted accuracy and fifth place 0.767. Hridoy scores 0.767 on my locked test set. The test sets are different, so this is context, not a ranking.

<p align="center"><img src="results/figures/roc_test.png" width="380"> <img src="results/figures/sensitivity_by_grade.png" width="440"></p>
<p align="center"><img src="results/figures/score_distribution_test.png" width="600"></p>

**Calibration and decision curve** ([`scripts/09_calibration_decision_curve.py`](scripts/09_calibration_decision_curve.py)). The child score is a ranking (loudest site), so I map it to a probability with Platt scaling fitted only on out-of-fold training predictions. On the locked test set the expected calibration error is 0.054 (raw score 0.188; random forest 0.064) and the Brier score 0.071 (random forest 0.140; prevalence alone 0.163). The refer line 0.528 corresponds to a 15% murmur probability. In decision-curve analysis Hridoy's net benefit is above both "refer everyone" and the random forest at every threshold probability from 6% to 60%.

<p align="center"><img src="results/figures/calibration_decision_curve.png" width="760"></p>

## 4. External tests: one frozen model, four datasets

Every row below uses the same weights, the same refer line (0.528) and the same re-record rule. Nothing was retrained. The forest plot at the top of this README shows all of them together.

### 4a. Trained in Brazil, tested in Dhaka

**Data.** BMD-HS, the BUET Multi-disease Heart Sound dataset: patients recorded at the National Institute of Cardiovascular Diseases, Dhaka, 8 recordings each (4 sites, lying and sitting), 4 kHz, diagnoses aortic stenosis (AS), aortic regurgitation (AR), mitral regurgitation (MR), mitral stenosis (MS), several of these, or normal. 108 labelled patients (87 with valve disease, 21 normal; one patient with mitral valve prolapse has no label and is reported separately). Mostly adults (age bands 10 to 79).

**Protocol.** Frozen model, frozen threshold (0.528), frozen re-record rule. No retraining and no tuning on this data for the main result. Patient score = loudest of the 8 recordings. The label is valve disease, not a murmur label, so this is a harder question than the one Hridoy was trained for.

| Dhaka (BMD-HS), 108 patients | Result (95% CI) |
|---|---|
| AUROC, disease vs normal | **0.930** (0.875 to 0.974) |
| Valve-disease patients referred, frozen line | 28/87, 32.2% (23.3 to 42.6) |
| Healthy patients cleared, frozen line | 21/21, 100% (84.5 to 100) |
| Referred or asked to re-record, frozen rule | 43/87 (49.4%) |
| After re-setting only the line on local data (5-fold CV, 80% target) | 70/87 referred (80.5%, 70.9 to 87.4), 21/21 healthy cleared |
| After re-setting only the line on local data (5-fold CV, 90% target) | 79/87 referred (90.8%, 82.9 to 95.3), 16/21 healthy cleared (76.2%) |

<p align="center"><img src="results/figures/external_bmdhs_by_disease.png" width="640"></p>

**By disease at the frozen line:** mitral regurgitation only 9/11, aortic stenosis only 3/8, any systolic-murmur disease (AS or MR) 28/67, more than one valve disease 16/50, and diastolic-only disease (AR or MS) **0/20**. CirCor contains a single diastolic murmur, so the model never learned what one sounds like. After local re-calibration (80% target) it referred 60/67 systolic and 10/20 diastolic-only patients.

**What it means.** The scores still order sick above healthy, but every score is lower on this stethoscope and in these adults, so the threshold does not travel. A new clinic must re-set the line on a few dozen local patients who get an echo anyway before Hridoy is used there. With only 21 healthy patients, specificity estimates here are wide.

### 4b. PASCAL: a digital stethoscope and an iPhone app, with murmur labels

PASCAL Classifying Heart Sounds Challenge data (Bentley et al. 2011). Set B was recorded with the DigiScope digital stethoscope at the Real Hospital Português in Recife, Brazil, in 2011 (Gomes et al. 2013), the same hospital network and device family as CirCor but years earlier, so it is a separate, newer sample rather than a fully independent one. Set A was crowd-sourced from the public with the iStethoscope Pro iPhone app. Recording-level evaluation, murmur vs normal.

| PASCAL, frozen model and line | n (murmur) | AUROC (95% CI) | Sensitivity | Specificity |
|---|---:|---|---:|---:|
| Set B, digital stethoscope | 415 (95) | **0.944** (0.91 to 0.97) | 90.5% (86/95) | 83.8% (268/320) |
| Set B, clean recordings only | 266 (66) | 0.946 (0.91 to 0.97) | 95% | 82% |
| Set B, per subject (loudest recording) | 160 (37) | 0.937 (0.89 to 0.98) | 92% | 66% |
| Set A, iPhone app | 65 (34) | 0.680 (0.54 to 0.81) | 12% (4/34) | 94% (29/31) |

With the same device family the frozen line worked unchanged, which supports the reading of the Dhaka result as a device and population shift. **Phone-app recordings do not work**: Hridoy must not be used with them. On set A's "artifact" recordings (noise, speech, music) the re-record rule fired 30% of the time against 19% on normal heart recordings: it points the right way but is not a reliable noise detector.

### 4c. PhysioNet/CinC 2016: any abnormal heart, six databases

3,240 recordings from six databases contributed by research groups around the world (Liu et al. 2016), children and adults, labelled normal or abnormal for the whole heart (mostly valve disease or coronary artery disease). Each file's SHA-256 was checked against the database's own list. Subjects contributed 1 to 6 recordings and IDs are not given, so these recording-level intervals are too narrow.

| PhysioNet 2016 | n (abnormal) | AUROC (95% CI) |
|---|---:|---|
| All six databases | 3,240 (665) | 0.686 (0.66 to 0.71) |
| Database a / b / c / d / e / f | 409 / 490 / 31 / 55 / 2,141 / 114 | 0.63 / 0.78 / 1.00 / 0.70 / 0.73 / **0.40** |

At the frozen line it flagged 164 of 665 abnormal recordings and cleared 2,467 of 2,575 normal ones. This is the honest ceiling of a murmur detector used as a general heart test: many abnormal hearts make no murmur, and on database f it did worse than a coin toss. I report it as a failure condition, not a success.

## 5. Stress test: what breaks it

I damaged the locked test recordings in the ways a cheap stethoscope, a noisy clinic or a hurried health worker would, and reran the frozen model and rule ([`results/stress_test.csv`](results/stress_test.csv)).

<p align="center"><img src="results/figures/stress_test.png" width="860"></p>

| Condition (locked test set) | AUROC | Sensitivity | Specificity | Re-record rate |
|---|---:|---:|---:|---:|
| Clean | 0.916 | 86.7% | 87.9% | 8% |
| White noise, SNR 10 dB / 0 dB / -5 dB | 0.871 / 0.813 / 0.717 | 73.3% / 62.2% / 77.8% | 94.8% / 83.9% / 36.8% | 11% / 22% / 13% |
| 50 Hz mains hum, SNR 0 dB / -10 dB | 0.854 / 0.837 | 57.8% / 46.7% | 98.3% / 99.4% | 59% / 88% |
| Cheap mic, everything below 300 Hz removed | 0.922 | 75.6% | 96.0% | 23% |
| Muffled, everything above 300 Hz removed | 0.891 | 62.2% | 99.4% | 11% |
| Clipping at 10% of peak | 0.914 | 86.7% | 82.8% | 5% |
| Only the first 4 s / 10 s of each recording | 0.903 / 0.922 | 84.4% / 84.4% | 68.4% / 82.2% | 6% / 6% |
| Volume turned down x0.1 / up x3 | 0.916 / 0.917 | 86.7% / 86.7% | 87.9% / 87.9% | 8% / 6% |
| Only pulmonary + tricuspid (best pair, chosen on CV) | 0.951 | 86.1% | 91.8% | 10% |

**Rules for health workers that follow from it:** record about 20 s per site (short recordings cause false alarms); keep room noise at least 10 dB below the heart sounds; strong mains hum makes Hridoy ask for a re-record rather than guess; a microphone that loses the lows is tolerated but one that loses the highs is not; the volume knob does not matter (each spectrogram is standardised); and if there is only time for two sites, record pulmonary and tricuspid (best pair on cross-validation, AUROC 0.961, confirmed on test, 0.951).

## 6. Safety layer: checks before and after the model (version 2)

Version 1 trusts the network whenever the beat is regular enough. Version 2 wraps it in checks a health worker can act on ([`scripts/13_safety_layer.py`](scripts/13_safety_layer.py), [`src/hridoy/gate.py`](src/hridoy/gate.py)). **Honesty note:** every threshold below was fit on training recordings or chosen on cross-validation, but the locked test set had already been opened once for version 1, so the version-2 test numbers are secondary evidence, not a fresh test.

**Before the model: signal checks.** Per recording: the share of samples at the peak (clipping), signal-to-noise ratio (95th over 20th percentile of 20 ms heart-band energy), the share of energy inside 25 to 400 Hz after a 4th-order Butterworth band-pass, and the steady-beat score. Thresholds are training percentiles: clipping above 0.75% of samples (99th), SNR below 13.8 dB (1st), heart-band energy below 21% (1st), steady beat below 0.19 (2nd). On the test set 52 of 793 recordings were sent back (19 no steady beat, 15 clipped, 12 weak heart sound, 6 too noisy).

**Across sites: one answer per child.** I compared three multi-site rules on cross-validation and kept the one that cleared the fewest murmurs (v2b (v2 + v1 quality condition)).

| | CV, v1 | CV, v2 | Test, v1 | Test, v2 |
|---|---:|---:|---:|---:|
| Murmurs told "No murmur found" | 10 | 10 | 6 | 4 |
| Murmurs sent to re-record | 3 | 3 | 0 | 2 |
| Children without a murmur referred | 48 | 45 | 21 | 20 |
| Re-record rate | 8.6% | 14.2% | 8.1% | 14.8% |
| PhysioNet cost per child | 15,335 | 14,433 | 15,479 | 14,544 |

On cross-validation version 2 referred fewer children without a murmur at the same sensitivity and cost less per child, but asked more children to record again. On test it moved 2 of the 6 missed murmurs (all grade I/VI) from "No murmur found" to "Re-record", and its cost per child (14,544) fell just below "refer everyone" (14,841). The price is real: 15% of children record again, and 30% of infants.

**After the model: two review flags.** *Borderline*: a clean all-clear whose best site scores above 0.275 (the line that catches 97% of murmurs on cross-validation). It fired for 18% of test children and covered 1 of the 4 murmurs still cleared. *Unfamiliar recording*: the Mahalanobis distance (Ledoit-Wolf covariance) of the network's 64-number embedding from the training recordings, above its 99th percentile (10.43). It fired on 1.1% of clean test recordings, 34.9% with white noise at 0 dB, 42.5% with strong mains hum, and on **100% of the 872 Dhaka recordings**. That is the flag that would have told the Dhaka clinic to re-set the line before trusting it (under version 2 the frozen line still referred only 27 of 87 valve-disease patients there).

**Does it listen in the right place?** The network ends in global average pooling and one linear layer, so its class activation map is exact and equals Grad-CAM up to a constant ([`src/hridoy/explain.py`](src/hridoy/explain.py)). I checked it against the experts' heart-cycle labels on 791 test recordings: per 20 ms frame, attention was 1.17 times higher in systole than in diastole when a murmur was present (95% CI 1.11 to 1.22) and 0.99 without one (0.96 to 1.03). Most childhood murmurs are systolic, so it leans the right way. The map is coarse (160 ms cells), so I call this evidence, not proof.

**Heart-cycle segmentation** ([`src/hridoy/segment.py`](src/hridoy/segment.py)). A softmax classifier on 7 neighbouring frames plus a cyclic hidden Markov model (S1, systole, S2, diastole), trained on the CirCor annotations of training children. On 791 annotated test recordings it labels 73.4% of frames correctly; its heart rate is off by 9.5 bpm on average and within 5 bpm for 68% of recordings. Good enough to draw, not to judge rhythm.

<p align="center"><img src="results/figures/explain_example.png" width="860"></p>

**A negative result: checking the site tag.** I tried to tell from the sound alone whether a recording was really taken at the site it was tagged with. Cross-validated accuracy was 51% (chance 25%); even its confident guesses (probability 0.6 or more, 7% of recordings) were right only 77% of the time. A wrong-site warning would cry wolf, so I did not ship it.

**ONNX and the error report.** The same network exported to ONNX (opset 17, 184 KB, [`scripts/14_export_onnx.py`](scripts/14_export_onnx.py)) matches PyTorch to 3.9e-07 on 419 test windows and runs at 1.1 ms per 4 s window on a laptop-class CPU (PyTorch 4.6 ms; timings vary by machine). The browser uses its own plain-JavaScript copy so the page works offline. [`scripts/15_report.py`](scripts/15_report.py) writes one evaluation report, [`results/EVALUATION_REPORT.md`](results/EVALUATION_REPORT.md), and an error audit by murmur grade, age group, loudest site and campaign, [`results/error_audit.csv`](results/error_audit.csv); both download from the demo page.

## 7. Where it fails, and when it stops being useful

* **Soft murmurs.** Grade I/VI murmurs were caught 82% of the time across all 942 children (85/104; out-of-fold for training children, held-out for test). Grades II/VI and III/VI: 100% (28/28 and 46/46). All 6 test misses were grade I/VI.
* **Diastolic murmurs.** Not learned: 0 of 20 diastolic-only patients in Dhaka were referred at the frozen line.
* **A new population or device.** In Dhaka the threshold had to be re-set (section 4).
* **Noisy recordings.** Sensitivity was 78% in the lowest-quality third, 87% in the middle and 96% in the best (all 942 children).
* **A murmur is not a diagnosis.** 114 test children had an abnormal heart on the cardiologist's full assessment, but only 37 had a murmur the expert could hear. Hridoy referred 52 of the 114. That is why murmur-only triage costs more than referring everyone under the PhysioNet cost model, which charges heavily for every missed abnormal heart. Hridoy must not be used to rule heart disease out.
* **Re-records are the price of safety.** Version 1's re-record rule rescued none of the 6 test misses (3 of 13 on cross-validation). Version 2 rescued 2 of the 6, but asks 15% of children to record again, and whether a second recording actually catches the murmur is untested: nobody was re-recorded.
* **Low prevalence.** At the test sensitivity and specificity, positive predictive value is 65% at this test set's prevalence (20.5%), 44% at 10%, 27% at 5%, 13% at 2% and 3.5% at 0.5%. In mass school screening most referrals would be false alarms.
* **Neonates.** Only 6 in CirCor. I cannot say anything about the newborn period.
* **Phone-app recordings do not work** (PASCAL A, AUROC 0.68). Home-made phone stethoscopes are untested; the stress test is the specification such a device must meet.
* **Not a general heart test.** On PhysioNet 2016 ("any abnormal heart", mixed devices) AUROC was 0.69, and 0.40 on one database.

Every subgroup with its interval is in [`results/failure_analysis.csv`](results/failure_analysis.csv).

## 8. Who benefits, and who could be harmed

* **Benefits:** health workers who screen many children but cannot get a cardiologist to listen to each one, and the children whose murmur would otherwise wait for a specialist visit that never comes.
* **Harmed by a miss:** a child with a soft murmur from a real defect, or a diastolic murmur, who is told "no murmur found" and does not get an echocardiogram. A second harm is false reassurance: a child with heart disease but no murmur will pass Hridoy, as they would pass a stethoscope.
* **Harmed by a false referral:** families who travel, pay and worry for nothing (21 of 174 test children without a murmur were referred), and a scarce echo clinic that fills up.
* **Harmed by misuse:** using it at a new clinic without re-setting the line would miss most disease there, as the Dhaka test shows.

## 9. Reproduce it

**In Google Colab (no install):** open `notebooks/Hridoy_reproduce_in_Colab.ipynb` and Runtime > Run all. Fast mode (about 20 minutes) uses my saved weights and reproduces the numbers above exactly; full mode retrains the CNN.

**Locally:**
```bash
pip install -r requirements.txt
export HRIDOY_DATA_DIR=/path/to/circor        # where CirCor will go
export HRIDOY_BMDHS_DIR=/path/to/bmdhs        # where BMD-HS will go
export HRIDOY_CINC2016_DIR=/path/to/cinc2016  # PhysioNet 2016
export HRIDOY_PASCAL_DIR=/path/to/pascal      # PASCAL
python scripts/00_download_data.py            # PhysioNet download + SHA-256 check of all 3,163 .wav files
python scripts/01_prepare.py                  # uses the committed split; caches spectrograms and quality
python scripts/02_baselines.py                # random forest, 5-fold CV
python scripts/03_train_cnn.py                # optional: 5-fold CV + final CNN (42 min on 2 CPU cores)
python scripts/04_evaluate.py                 # freezes the rule on CV, then opens the test set
python scripts/05_export_web.py               # writes docs/model.json, examples.json, results.json
python scripts/06_parity_check.py             # browser code vs Python on 40 held-out recordings
python scripts/07_external_bmdhs.py           # Dhaka external test (clones BMD-HS at a pinned commit)
python scripts/08_stress_test.py              # stress test on the locked test set (about 8 min)
python scripts/09_calibration_decision_curve.py   # calibration and net benefit on the locked test set
python scripts/10_external_cinc2016.py        # PhysioNet 2016 (checks every file's SHA-256)
python scripts/11_external_pascal.py          # PASCAL sets A and B
python scripts/12_transport_map.py            # the forest plot of every evaluation
python scripts/13_safety_layer.py             # version 2: signal checks, multi-site rule, flags, CAM, segmentation (about 10 min)
python scripts/14_export_onnx.py              # ONNX export + onnxruntime check
python scripts/05_export_web.py               # again, to put every result in the demo
python scripts/06_parity_check.py             # again, now including the safety layer
python scripts/15_report.py                   # results/EVALUATION_REPORT.md and error_audit.csv
python scripts/16_explain_figure.py           # the heat-map and heart-cycle figure
pytest -q                                     # 17 checks: no split leak, safe decision rules, browser = Python, README = results
```
Every setting is in [`src/hridoy/config.py`](src/hridoy/config.py). Seed 42 everywhere. The versions I used are in [`results/environment.json`](results/environment.json). The browser code matches Python to a largest score difference of 1.1e-7, and the browser's signal checks, unfamiliar-recording distance and heart-cycle labels match Python too ([`results/parity_check.json`](results/parity_check.json)). Rerunning the whole pipeline (fast mode, scripts 01 to 16) from a clean copy reproduced every results file byte for byte, except the ONNX timing and the last floating-point digit of a few random-forest predictions (parallel trees add up in a different order); every metric was identical.

## 10. How it works

* **Signal.** 4 kHz audio, 64 ms Hann frames every 20 ms, log power in bins from 31 to 766 Hz (where heart sounds and murmurs live), standardised per recording so stethoscope gain does not matter.
* **Quality score.** The 31 to 156 Hz energy envelope (where S1 and S2 sit) is autocorrelated over lags of 0.28 to 1.5 s (40 to 214 beats per minute). A clean heartbeat repeats; talking, rubbing and crying do not.
* **Labels.** A recording is positive only if the child has a murmur and the expert heard it at that site. Recordings from other sites of a murmur child, and Unknown children, are not used for training.
* **Model.** A 4-block CNN (16, 32, 48, 64 channels; 46,609 weights) on 4 s windows (48 bins x 197 frames), BatchNorm, global average pooling, dropout 0.3. AdamW, one-cycle learning rate 2e-3, 40 epochs, two random crops per recording per epoch, SpecAugment-style masking, positive-class weighting.
* **Aggregation.** Site score = mean probability over half-overlapping 4 s windows. Child score = loudest site.
* **Safety layer.** Butterworth band-pass as second-order sections (`scipy.signal.sosfilt`, causal so the browser can repeat it exactly), per-recording percentile thresholds from training, Ledoit-Wolf Mahalanobis distance on the pooled embedding, exact class activation maps, and a softmax-plus-Viterbi heart-cycle segmenter (section 6).
* **Browser.** [`docs/hridoy_core.js`](docs/hridoy_core.js) repeats the FFT, spectrogram, quality score, CNN (BatchNorm folded into the convolutions), signal checks, embedding distance, activation map and segmenter in plain JavaScript. The page adds live microphone capture with resampling to 4 kHz, a live quality meter, a threshold explorer with the PhysioNet cost at any line, a safety-layer dashboard with the error audit, and a bilingual referral slip that also saves as a PDF (jsPDF, loaded only when asked). No audio leaves the device.

## 11. Repository map

```
src/hridoy/        config, signal processing, data and split, CNN, metrics, baseline features, gate, explain, segment
scripts/           00 download, 01 prepare, 02 baseline, 03 CNN, 04 evaluate, 05 export, 06 parity, 07 Dhaka, 08 stress,
                   09 calibration, 10 PhysioNet 2016, 11 PASCAL, 12 forest plot, 13 safety layer, 14 ONNX,
                   15 evaluation report, 16 explanation figure
tests/             17 automatic checks (pytest)
splits/            the locked child-level split and PhysioNet's SHA-256 list for v1.0.3
models/            final CNN weights (PyTorch and ONNX) and the baseline random forest
results/           all metrics (JSON/CSV), out-of-fold and test predictions, Dhaka and stress results, figures
docs/              the browser demo (GitHub Pages)
notebooks/         one-click Colab reproduction
assets/            logo files and the demo video
DATA_CARD.md       what the data is and what it cannot tell me
MODEL_CARD.md      intended use, not intended use, performance, risks
```

## 12. With another month

1. **A calibration study in Dhaka.** Record children who are getting an echocardiogram anyway at a paediatric cardiology clinic, with ethics approval and consent, to set the line locally and measure pathological versus innocent murmurs against echo.
2. **Diastolic murmurs.** Find openly licensed recordings with diastolic murmurs to train on, then re-test on BMD-HS.
3. **Subject-level PhysioNet 2016 analysis** once subject IDs can be linked, and a per-database look at why database f fails.
4. **Cheap hardware.** Build and test the phone stethoscope from the demo page against the stress-test specification.
5. **Soft murmurs.** Feed the heart-cycle labels into the network so it compares systole with diastole directly, instead of only drawing them.
6. **Prove or drop the re-record rule** with children who are actually re-recorded, and test the safety layer on a fresh, unopened test set.

## 13. Attribution

* **CirCor data:** Oliveira J. et al. *The CirCor DigiScope Phonocardiogram Dataset* (version 1.0.3). PhysioNet (2022). https://doi.org/10.13026/tshs-mw03. Open Data Commons Attribution License v1.0. Original paper: Oliveira J.H. et al. *The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification.* IEEE Journal of Biomedical and Health Informatics (2021). https://doi.org/10.1109/JBHI.2021.3137048. The excerpts in `docs/examples.json` are the first 10 s of six test children's recordings. `splits/SHA256SUMS_circor_v1.0.3.txt` is PhysioNet's checksum file for this version.
* **BMD-HS data (evaluation only):** BUET Multi-disease Heart Sound Dataset (c) 2024 mHealth Lab, https://github.com/sani002/BMD-HS-Dataset, licensed CC BY-NC-ND 4.0 (https://creativecommons.org/licenses/by-nc-nd/4.0/). Ali S.N. et al. *BUET multi-disease heart sound dataset: A comprehensive auscultation dataset for developing computer-aided diagnostic systems.* Computer Methods and Programs in Biomedicine Update 9: 100237 (2026). https://doi.org/10.1016/j.cmpbup.2026.100237. No BMD-HS audio or labels are copied into this repository; the script downloads them.
* **PhysioNet/CinC Challenge 2016 data (evaluation only):** Liu C. et al. *An open access database for the evaluation of heart sound algorithms.* Physiological Measurement 37(12): 2181 to 2213 (2016). https://doi.org/10.1088/0967-3334/37/12/2181. Open Data Commons Attribution License v1.0. Downloaded from PhysioNet or a GitHub mirror and verified with the databases' own SHA-256 lists.
* **PASCAL data (evaluation only):** Bentley P. et al. *The PASCAL Classifying Heart Sounds Challenge 2011 (CHSC2011) Results*; Gomes E.F. et al. *Classifying Heart Sounds: Approaches to the PASCAL Challenge.* HEALTHINF 2013. Used through the public Kaggle "Heartbeat Sounds" repackaging (GitHub mirror Hub-Varith/heartbeat-classification, commit 6faf9ca); no audio is copied into this repository.
* **PhysioNet:** Pollard T. et al. *PhysioNet as a global platform for biomedical research.* Nature Health (2026).
* **Cost model and weighted accuracy:** Reyna M.A. et al. *Heart murmur detection from phonocardiogram recordings: The George B. Moody PhysioNet Challenge 2022.* PLOS Digital Health 2(9): e0000324 (2023). Challenge scores quoted from the official results tables.
* **Clinical background:** Islam A.K.M.M., Majumder A.A.S. *Rheumatic fever and rheumatic heart disease in Bangladesh: A review.* Indian Heart Journal 68(1): 88 to 98 (2016).
* **Libraries:** PyTorch, NumPy, SciPy, pandas, scikit-learn, Matplotlib, joblib, ONNX and ONNX Runtime (BSD-style or MIT licences); jsPDF (MIT) for the PDF slip.
* **Methods:** Zhou B. et al. *Learning Deep Features for Discriminative Localization* (CVPR 2016) for class activation maps; Springer D.B. et al. *Logistic Regression-HSMM-Based Heart Sound Segmentation* (IEEE TBME 2016) for the idea behind the segmenter; Ledoit O., Wolf M. (2004) for the covariance estimate.
* **Fonts:** Atkinson Hyperlegible (Braille Institute), Hanken Grotesk and Hind Siliguri on the demo page, Inter Display for the logo wordmark, all SIL Open Font License.
* Author & AI disclosure:** All ideas, methodology, and design decisions are my own; I used Claude (Anthropic) to write the code, with all outputs reviewed and verified by me.

## 14. License

Code: MIT ([LICENSE](LICENSE)). CirCor excerpts: ODC-By 1.0. BMD-HS is not redistributed here. Hridoy is a research prototype, not a medical device, and it does not diagnose.
