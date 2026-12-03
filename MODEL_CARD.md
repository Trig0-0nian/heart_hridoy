# Model card: Hridoy murmur CNN

**What it is.** A 4-block convolutional network (46,609 weights) that reads 4 s of heart-band log spectrogram (31 to 766 Hz) and outputs the probability that a murmur is audible. Site score = mean over half-overlapping windows; child score = loudest site. A fixed rule turns the child score and a recording-quality score into Refer, Re-record or No murmur found.

**Intended use.** Triage support for a trained health worker who has already recorded a child's heart with an electronic stethoscope: deciding which children a clinician should listen to first and consider for echocardiography.

**Not intended for.** Diagnosis. Ruling heart disease out (many abnormal hearts have no murmur). Neonates; phone-app recordings; general heart screening; or a new clinic, device or population before the line has been re-set on local patients with echo results. Use without a clinician to follow up referrals. Mass screening of low-prevalence populations without a second step.

**Training data.** 706 children (2,165 labelled site recordings) from CirCor DigiScope v1.0.3. See `DATA_CARD.md`.

**Decision rule** (chosen on 5-fold cross-validation only): refer if child score ≥ 0.528 (90% cross-validated sensitivity); re-record if below that and the best recording's quality < 0.338 (bottom 10% of training children).

**Safety layer (version 2, the rule the demo uses).** Four signal checks per recording with thresholds from training percentiles (clipping, signal-to-noise, heart-band energy, steady beat); refer if any clean site ≥ 0.528; re-record if fewer than two clean sites, a failed site scored ≥ 0.528, or no steady beat anywhere; otherwise No murmur found, flagged *borderline* if the best clean site ≥ 0.275 and *unfamiliar* if the embedding's Mahalanobis distance exceeds the training 99th percentile. Chosen on cross-validation. Test (secondary, set opened once before): murmurs cleared 6 → 4, re-record rate 8% → 15%, cost per child 15,479 → 14,544. Unfamiliar flag: 1.1% of clean test recordings, 100% of Dhaka recordings.

**Performance, locked test set (219 labelled children, version 1 rule).**

| Metric | Value (95% CI) |
|---|---|
| AUROC | 0.916 (0.855 to 0.968) |
| Sensitivity | 86.7% (73.8 to 93.7), 39/45 |
| Specificity | 87.9% (82.3 to 92.0), 153/174 |
| Grade I/VI sensitivity, all 942 children | 82% (73 to 88), 85/104 |
| Grade II/VI and III/VI sensitivity, all 942 children | 100% (28/28, 46/46) |
| Referred or re-recorded per 100 children screened | 35.6 |

**External test, Dhaka (BMD-HS, 108 patients, echo-confirmed valve disease, frozen model and threshold).** AUROC 0.930 (0.875 to 0.974). Frozen line: 28/87 disease patients referred, 21/21 healthy cleared. Line re-set on local data with 5-fold cross-validation: 70/87 referred, 21/21 cleared. Diastolic-only disease 0/20 at the frozen line.

**Other external tests (frozen).** PASCAL set B, DigiScope stethoscope, murmur labels: AUROC 0.944, frozen line 86/95 murmurs caught, 268/320 normal cleared. PASCAL set A, iPhone app: AUROC 0.68 (not supported). PhysioNet 2016, any abnormal heart, 3,240 recordings: AUROC 0.69 (not a general heart test).

**Calibration.** Platt scaling fitted on out-of-fold training scores: expected calibration error 0.054 on test; the refer line equals a 15% murmur probability. Net benefit above refer-everyone and the baseline from 6% to 60% threshold probability.

**Stress test (locked test set).** Tolerates loss of low frequencies (AUROC 0.922 with everything below 300 Hz removed) and clipping; sensitivity 62% with noise as loud as the heart sounds; asks for re-records when 50 Hz hum is strong; needs about 20 s per site.

**Known failure modes.** Soft grade I/VI murmurs; diastolic murmurs; a new device or population without re-setting the line; noisy recordings (sensitivity 78% in the lowest-quality third); children whose heart disease makes no murmur; low prevalence (PPV 27% at 5% prevalence).

**Risks.** A miss can delay an echocardiogram for a child with a structural defect. A false referral costs a family time, money and worry and uses scarce clinic capacity. A "No murmur found" must never be read as "healthy heart".

**Explanations.** Class activation map (exact for this network): 1.17× more attention in systole than diastole on murmur recordings, 0.99× without. Heart-cycle segmenter: 73% frame accuracy, heart rate within 9.5 bpm on average. Both are shown to the user as aids, not as diagnostic output.

**Reproducibility.** Seed 42; CPU training 42 minutes; weights in `models/cnn_final.pt` and `models/hridoy_cnn.onnx` (ONNX matches PyTorch to 4e-07); browser port matches Python to 1.1e-7.
