# Hridoy evaluation report

Generated from the files in `results/`. Locked test set: 236 children (fingerprint `b6bff9b87ac6ebe9`). Seed 42.

## Version 1 (primary result, test set opened once)

| Metric | Hridoy | Random forest |
|---|---:|---:|
| AUROC (95% CI) | 0.916 (0.855 to 0.968) | 0.748 (0.654 to 0.837) |
| Sensitivity | 86.7% (39/45) | 93.3% |
| Specificity | 87.9% (153/174) | 20.1% |

| Strategy | Referred per 100 | Murmurs missed per 100 | PhysioNet cost per child |
|---|---:|---:|---:|
| Refer everyone | 100.0 | 0.0 | 14,841 |
| Refer no one | 0.0 | 19.1 | 24,188 |
| Random forest baseline | 81.8 | 1.3 | 11,806 |
| Hridoy (refer or re-record) | 35.6 | 2.5 | 15,479 |

## Version 2: safety layer (secondary; thresholds from training data, test set already seen)

Rule chosen on cross-validation: v2b (v2 + v1 quality condition). Gate thresholds: clip_max 0.007491, snr_min 13.77, band_min 0.2118, quality_min 0.1896.

| Set | Rule | Murmurs cleared | Murmurs sent to re-record | No-murmur referred | Re-record rate | Cost per child |
|---|---|---:|---:|---:|---:|---:|
| cv | v1 | 10 | 3 | 48 | 8.6% | 15,335 |
| cv | v2 (not chosen) | 13 | 0 | 45 | 7.4% | 15,373 |
| cv | v2b (chosen) | 10 | 3 | 45 | 14.2% | 14,433 |
| test | v1 | 6 | 0 | 21 | 8.1% | 15,479 |
| test | v2b (chosen) | 4 | 2 | 20 | 14.8% | 14,544 |

Out-of-distribution flag (Mahalanobis, 99th percentile of training): clean test 1.1%, white noise 0 dB 34.9%, 50 Hz hum 0 dB 42.5%, Dhaka 100.0% of recordings.

Heart-cycle segmentation on 791 annotated test recordings: frame accuracy 73.4%, heart-rate error 9.5 bpm (mean absolute).

Class activation maps: per-frame activation in systole vs diastole, murmur recordings 1.17 (95% CI 1.11 to 1.22), murmur-free 0.99.

Site-tag verification: 50.9% accuracy on cross-validation (chance 25%); shipped: no.

### Error audit (version 2, test)

| Factor | Group | Children | Murmur | Missed | Murmur to re-record | No murmur | False referrals | Re-record rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Murmur grade | I/VI | 25 | 25 | 4 | 2 | 0 | 0 | 8.0% |
| Murmur grade | II/VI | 7 | 7 | 0 | 0 | 0 | 0 | 0.0% |
| Murmur grade | III/VI | 13 | 13 | 0 | 0 | 0 | 0 | 0.0% |
| Murmur grade | no murmur | 191 | 0 | 0 | 0 | 174 | 20 | 17.3% |
| Age group | Adolescent | 19 | 4 | 0 | 0 | 13 | 0 | 10.5% |
| Age group | Child | 176 | 33 | 3 | 1 | 132 | 18 | 13.1% |
| Age group | Infant | 23 | 4 | 0 | 1 | 15 | 1 | 30.4% |
| Age group | Neonate | 2 | 1 | 1 | 0 | 1 | 0 | 0.0% |
| Age group | Not recorded | 16 | 3 | 0 | 0 | 13 | 1 | 18.8% |
| Loudest site | AV | 5 | 5 | 0 | 0 | 0 | 0 | 0.0% |
| Loudest site | MV | 9 | 9 | 1 | 2 | 0 | 0 | 22.2% |
| Loudest site | PV | 20 | 20 | 0 | 0 | 0 | 0 | 0.0% |
| Loudest site | TV | 11 | 11 | 3 | 0 | 0 | 0 | 0.0% |
| Campaign | CC2014 | 104 | 17 | 1 | 1 | 82 | 6 | 16.3% |
| Campaign | CC2015 | 132 | 28 | 3 | 1 | 92 | 14 | 13.6% |

## External test, Dhaka (BMD-HS, frozen model and line)

AUROC 0.930 (0.875 to 0.974); frozen line 28/87 disease referred, 21/21 healthy cleared; line re-set locally (5-fold CV, 80% target) 70/87 referred, 21/21 cleared.

| Group | Referred at frozen line |
|---|---:|
| Has a systolic-murmur disease (AS or MR) | 28/67 |
| Diastolic-murmur disease only (AR or MS) | 0/20 |
| Aortic stenosis only | 3/8 |
| Mitral regurgitation only | 9/11 |
| Aortic regurgitation only | 0/7 |
| Mitral stenosis only | 0/11 |
| More than one valve disease | 16/50 |

## Stress test (locked test set, frozen rule)

| Condition | AUROC | Sensitivity | Specificity | Re-record |
|---|---:|---:|---:|---:|
| Clean (reference) | 0.916 | 86.7% | 87.9% | 8.1% |
| White noise, SNR 20 dB | 0.920 | 77.8% | 90.2% | 8.1% |
| White noise, SNR 10 dB | 0.871 | 73.3% | 94.8% | 11.0% |
| White noise, SNR 5 dB | 0.860 | 66.7% | 94.3% | 17.8% |
| White noise, SNR 0 dB | 0.813 | 62.2% | 83.9% | 22.5% |
| White noise, SNR -5 dB | 0.717 | 77.8% | 36.8% | 12.7% |
| Rumble (pink) noise, SNR 10 dB | 0.884 | 73.3% | 95.4% | 20.3% |
| Rumble (pink) noise, SNR 0 dB | 0.797 | 51.1% | 92.0% | 48.3% |
| Rumble (pink) noise, SNR -10 dB | 0.625 | 73.3% | 48.3% | 44.5% |
| 50 Hz mains hum, SNR 10 dB | 0.888 | 73.3% | 94.8% | 26.3% |
| 50 Hz mains hum, SNR 0 dB | 0.854 | 57.8% | 98.3% | 58.9% |
| 50 Hz mains hum, SNR -10 dB | 0.837 | 46.7% | 99.4% | 87.7% |
| Cheap mic: low cut at 100 Hz | 0.913 | 82.2% | 90.2% | 16.9% |
| Cheap mic: low cut at 150 Hz | 0.922 | 80.0% | 92.5% | 21.2% |
| Cheap mic: low cut at 200 Hz | 0.924 | 80.0% | 93.7% | 22.0% |
| Cheap mic: low cut at 300 Hz | 0.922 | 75.6% | 96.0% | 22.9% |
| Muffled: high cut at 500 Hz | 0.930 | 80.0% | 90.2% | 8.9% |
| Muffled: high cut at 300 Hz | 0.891 | 62.2% | 99.4% | 11.0% |
| Clipping at 30% of peak | 0.915 | 86.7% | 87.9% | 6.4% |
| Clipping at 10% of peak | 0.914 | 86.7% | 82.8% | 5.1% |
| Only the first 4 s | 0.903 | 84.4% | 68.4% | 6.4% |
| Only the first 6 s | 0.920 | 84.4% | 75.9% | 4.2% |
| Only the first 8 s | 0.923 | 86.7% | 78.2% | 6.4% |
| Only the first 10 s | 0.922 | 84.4% | 82.2% | 6.4% |
| Only the first 15 s | 0.910 | 84.4% | 83.9% | 7.2% |
| Volume x0.1 | 0.916 | 86.7% | 87.9% | 8.1% |
| Volume x0.3 | 0.916 | 86.7% | 87.9% | 8.1% |
| Volume x3 | 0.917 | 86.7% | 87.9% | 6.4% |
| Only AV | 0.879 | 75.0% | 92.0% | 32.7% |
| Only PV | 0.914 | 77.8% | 93.8% | 20.2% |
| Only TV | 0.945 | 79.4% | 96.4% | 20.6% |
| Only MV | 0.899 | 69.8% | 94.2% | 23.0% |
| Only PV + TV | 0.951 | 86.1% | 91.8% | 10.5% |
| Only AV + MV | 0.901 | 82.2% | 89.9% | 16.6% |
| Only PV + MV | 0.916 | 80.0% | 90.6% | 11.7% |

## Reproducibility

Browser vs Python: largest score difference 1.1e-07 over 40 recordings.
Safety layer in the browser vs Python: segmentation frames agreeing 100.0%, OOD distance relative difference 1.5e-06.
ONNX export vs PyTorch: largest difference 3.9e-07 over 419 windows; 1.1 ms per 4 s window on CPU.
