## Convex chain on three feature sets vs the deep model (outer 5-fold actor CV, 91 actors, 7441 clips)

| method | uar | uar_fold_std | worst_condition_acc | worst_age_band_acc | ece_fold_mean | nll_fold_mean | far | miss | auroc |
|---|---|---|---|---|---|---|---|---|---|
| eGeMAPS + blendshapes: audio only | 0.4505 | 0.0155 | 0.1524 | 0.4288 | 0.0383 | 1.3718 | 0.2524 | 0.4071 | 0.7385 |
| eGeMAPS + blendshapes: vision only | 0.4880 | 0.0045 | 0.1765 | 0.4343 | 0.0459 | 1.2966 | 0.3163 | 0.2951 | 0.7774 |
| eGeMAPS + blendshapes: product rule | 0.6199 | 0.0133 | 0.5206 | 0.5766 | 0.0358 | 1.0225 | 0.2422 | 0.2285 | 0.8476 |
| eGeMAPS + blendshapes: P3 | 0.5962 | 0.0205 | 0.4575 | 0.5681 | 0.0399 | 1.0679 | 0.0829 | 0.4819 | 0.8465 |
| WavLM + blendshapes: audio only | 0.6196 | 0.0193 | 0.1524 | 0.6133 | 0.0349 | 0.9925 | 0.1832 | 0.2804 | 0.8626 |
| WavLM + blendshapes: vision only | 0.4880 | 0.0045 | 0.1765 | 0.4343 | 0.0459 | 1.2966 | 0.3163 | 0.2951 | 0.7774 |
| WavLM + blendshapes: product rule | 0.7235 | 0.0069 | 0.5561 | 0.6904 | 0.0303 | 0.7622 | 0.1821 | 0.1653 | 0.9115 |
| WavLM + blendshapes: P3 | 0.7170 | 0.0080 | 0.5374 | 0.6850 | 0.0356 | 0.7906 | 0.0973 | 0.2831 | 0.9092 |
| WavLM + ResNet: audio only | 0.6196 | 0.0193 | 0.1524 | 0.6133 | 0.0349 | 0.9925 | 0.1832 | 0.2804 | 0.8626 |
| WavLM + ResNet: vision only | 0.3836 | 0.0100 | 0.1765 | 0.3076 | 0.0532 | 1.5196 | 0.3133 | 0.3945 | 0.7122 |
| WavLM + ResNet: product rule | 0.6890 | 0.0154 | 0.4385 | 0.6355 | 0.0402 | 0.8650 | 0.1959 | 0.1905 | 0.8904 |
| WavLM + ResNet: P3 | 0.6682 | 0.0131 | 0.4225 | 0.6247 | 0.0340 | 0.9078 | 0.0940 | 0.3421 | 0.8897 |
| deep model | 0.6588 | 0.0070 | 0.5053 | 0.6037 | 0.0374 | 0.9388 | 0.1116 | 0.3513 | 0.8784 |
| deep model (r > 0) | 0.6588 | 0.0070 | 0.5053 | 0.6037 | 0.0374 | 0.9388 | 0.2257 | 0.1800 | 0.8763 |

### Accuracy per condition

| method | acc[audio_missing] | acc[audio_noisy] | acc[clean] | acc[video_degraded] | acc[video_missing] |
|---|---|---|---|---|---|
| eGeMAPS + blendshapes: audio only | 0.1524 | 0.4239 | 0.4961 | 0.4922 | 0.5206 |
| eGeMAPS + blendshapes: vision only | 0.5561 | 0.5468 | 0.5573 | 0.4291 | 0.1765 |
| eGeMAPS + blendshapes: product rule | 0.5561 | 0.6060 | 0.6710 | 0.6151 | 0.5206 |
| eGeMAPS + blendshapes: P3 | 0.5187 | 0.5867 | 0.6536 | 0.5981 | 0.4575 |
| WavLM + blendshapes: audio only | 0.1524 | 0.4711 | 0.7237 | 0.7298 | 0.7358 |
| WavLM + blendshapes: vision only | 0.5561 | 0.5468 | 0.5573 | 0.4291 | 0.1765 |
| WavLM + blendshapes: product rule | 0.5561 | 0.6385 | 0.7856 | 0.7590 | 0.7358 |
| WavLM + blendshapes: P3 | 0.5374 | 0.6339 | 0.7829 | 0.7508 | 0.7307 |
| WavLM + ResNet: audio only | 0.1524 | 0.4711 | 0.7237 | 0.7298 | 0.7358 |
| WavLM + ResNet: vision only | 0.4385 | 0.4346 | 0.4331 | 0.3272 | 0.1765 |
| WavLM + ResNet: product rule | 0.4385 | 0.5841 | 0.7737 | 0.7251 | 0.7358 |
| WavLM + ResNet: P3 | 0.4225 | 0.5495 | 0.7574 | 0.7142 | 0.7062 |
| deep model | 0.5053 | 0.5887 | 0.7322 | 0.6551 | 0.6546 |
| deep model (r > 0) | 0.5053 | 0.5887 | 0.7322 | 0.6551 | 0.6546 |

### Paired differences (actor bootstrap, 1000 resamples; * = CI excludes 0)

| difference | uar | worst_condition_acc | worst_age_band_acc | ece | far | miss | auroc |
|---|---|---|---|---|---|---|---|
| WavLM + blendshapes: audio only  -  eGeMAPS + blendshapes: audio only | [0.155, 0.183] * | [0.000, 0.000] | [0.144, 0.208] * | [-0.020, 0.002] | [-0.093, -0.043] * | [-0.151, -0.103] * | [0.111, 0.139] * |
| WavLM + blendshapes: vision only  -  eGeMAPS + blendshapes: vision only | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [-0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] |
| WavLM + blendshapes: product rule  -  eGeMAPS + blendshapes: product rule | [0.093, 0.114] * | [0.000, 0.104] | [0.089, 0.144] * | [-0.015, 0.007] | [-0.081, -0.038] * | [-0.084, -0.044] * | [0.055, 0.073] * |
| WavLM + blendshapes: P3  -  eGeMAPS + blendshapes: P3 | [0.108, 0.134] * | [0.022, 0.141] * | [0.083, 0.163] * | [-0.009, 0.013] | [0.002, 0.028] * | [-0.221, -0.177] * | [0.053, 0.072] * |
| WavLM + ResNet: audio only  -  eGeMAPS + blendshapes: audio only | [0.155, 0.183] * | [0.000, 0.000] | [0.144, 0.208] * | [-0.020, 0.002] | [-0.093, -0.043] * | [-0.151, -0.103] * | [0.111, 0.139] * |
| WavLM + ResNet: vision only  -  eGeMAPS + blendshapes: vision only | [-0.127, -0.082] * | [0.000, 0.000] | [-0.183, -0.073] * | [-0.030, 0.013] | [-0.045, 0.040] | [0.048, 0.153] * | [-0.085, -0.046] * |
| WavLM + ResNet: product rule  -  eGeMAPS + blendshapes: product rule | [0.049, 0.086] * | [-0.129, -0.028] * | [0.012, 0.115] * | [-0.016, 0.013] | [-0.078, -0.012] * | [-0.070, -0.006] * | [0.028, 0.057] * |
| WavLM + ResNet: P3  -  eGeMAPS + blendshapes: P3 | [0.054, 0.090] * | [-0.092, 0.022] | [0.013, 0.114] * | [-0.013, 0.012] | [-0.008, 0.034] | [-0.175, -0.103] * | [0.029, 0.057] * |
| deep model  -  eGeMAPS + blendshapes: product rule | [0.019, 0.057] * | [-0.061, 0.042] | [-0.023, 0.085] | [-0.013, 0.020] | [-0.161, -0.099] * | [0.088, 0.159] * | [0.015, 0.046] * |
| deep model  -  eGeMAPS + blendshapes: P3 | [0.044, 0.081] * | [-0.011, 0.107] | [-0.012, 0.106] | [-0.014, 0.022] | [0.006, 0.053] * | [-0.170, -0.089] * | [0.015, 0.048] * |
| deep model  -  WavLM + blendshapes: product rule | [-0.080, -0.049] * | [-0.102, -0.003] * | [-0.132, -0.041] * | [-0.006, 0.020] | [-0.089, -0.053] * | [0.155, 0.218] * | [-0.044, -0.022] * |
| deep model  -  WavLM + blendshapes: P3 | [-0.073, -0.043] * | [-0.076, 0.017] | [-0.126, -0.034] * | [-0.016, 0.020] | [-0.002, 0.033] | [0.036, 0.103] * | [-0.042, -0.019] * |
| deep model  -  WavLM + ResNet: product rule | [-0.045, -0.014] * | [0.025, 0.112] * | [-0.075, 0.011] | [-0.009, 0.017] | [-0.105, -0.064] * | [0.137, 0.186] * | [-0.022, -0.002] * |
| deep model  -  WavLM + ResNet: P3 | [-0.024, 0.006] | [0.035, 0.129] * | [-0.056, 0.022] | [-0.014, 0.021] | [0.003, 0.033] * | [-0.018, 0.038] | [-0.022, -0.001] * |
