## R4 reverse: ElderReact-trained convex model tested on CREMA-D, per age band (AUC)

ElderReact test AUC of this model (sanity): anger 0.576, disgust 0.633, fear 0.611, happiness 0.766, sadness 0.677, distress 0.668

### All CREMA-D clips (clean features)

| model | age band | clips | actors | anger | disgust | fear | happiness | sadness | mean AUC (5 emotions) | distress AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| ElderReact model (source stats) | all | 7441 | 91 | 0.5650 | 0.5840 | 0.6540 | 0.8980 | 0.6790 | 0.676 [0.665, 0.686] | 0.628 [0.612, 0.644] |
| ElderReact model (source stats) | <40 | 4659 | 57 | 0.5500 | 0.5910 | 0.6480 | 0.9090 | 0.7090 | 0.681 [0.670, 0.693] | 0.639 [0.620, 0.659] |
| ElderReact model (source stats) | 40-49 | 1306 | 16 | 0.5830 | 0.5390 | 0.6740 | 0.8920 | 0.6210 | 0.662 [0.640, 0.691] | 0.600 [0.561, 0.645] |
| ElderReact model (source stats) | >=50 | 1476 | 18 | 0.5910 | 0.6000 | 0.6620 | 0.8690 | 0.6490 | 0.674 [0.655, 0.696] | 0.621 [0.591, 0.654] |
| ElderReact model (target stats) | all | 7441 | 91 | 0.5510 | 0.5410 | 0.6680 | 0.8980 | 0.7110 | 0.674 [0.663, 0.685] | 0.639 [0.622, 0.656] |
| ElderReact model (target stats) | <40 | 4659 | 57 | 0.5390 | 0.5440 | 0.6710 | 0.9120 | 0.7410 | 0.681 [0.669, 0.694] | 0.649 [0.628, 0.670] |
| ElderReact model (target stats) | 40-49 | 1306 | 16 | 0.5800 | 0.5060 | 0.6790 | 0.8930 | 0.6590 | 0.663 [0.638, 0.694] | 0.618 [0.581, 0.663] |
| ElderReact model (target stats) | >=50 | 1476 | 18 | 0.5550 | 0.5640 | 0.6620 | 0.8610 | 0.6790 | 0.664 [0.642, 0.690] | 0.631 [0.604, 0.666] |

### Clips whose assigned condition is clean (same clips for all models)

| model | age band | clips | actors | anger | disgust | fear | happiness | sadness | mean AUC (5 emotions) | distress AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| ElderReact model (source stats) | all | 2939 | 91 | 0.5440 | 0.5950 | 0.6470 | 0.8990 | 0.6650 | 0.670 [0.658, 0.683] | 0.616 [0.592, 0.641] |
| ElderReact model (source stats) | <40 | 1825 | 57 | 0.5380 | 0.5960 | 0.6360 | 0.9100 | 0.6940 | 0.675 [0.659, 0.690] | 0.627 [0.598, 0.657] |
| ElderReact model (source stats) | 40-49 | 532 | 16 | 0.5520 | 0.5280 | 0.6360 | 0.8900 | 0.5780 | 0.637 [0.610, 0.668] | 0.591 [0.534, 0.649] |
| ElderReact model (source stats) | >=50 | 582 | 18 | 0.5570 | 0.6460 | 0.6890 | 0.8720 | 0.6720 | 0.687 [0.659, 0.717] | 0.600 [0.556, 0.654] |
| ElderReact model (target stats) | all | 2939 | 91 | 0.5340 | 0.5490 | 0.6600 | 0.8960 | 0.7000 | 0.668 [0.654, 0.681] | 0.627 [0.604, 0.652] |
| ElderReact model (target stats) | <40 | 1825 | 57 | 0.5270 | 0.5450 | 0.6610 | 0.9090 | 0.7280 | 0.674 [0.657, 0.691] | 0.635 [0.607, 0.666] |
| ElderReact model (target stats) | 40-49 | 532 | 16 | 0.5590 | 0.4940 | 0.6250 | 0.8940 | 0.6210 | 0.639 [0.610, 0.675] | 0.610 [0.550, 0.674] |
| ElderReact model (target stats) | >=50 | 582 | 18 | 0.5310 | 0.6050 | 0.6930 | 0.8620 | 0.6990 | 0.678 [0.649, 0.712] | 0.621 [0.575, 0.682] |
| CREMA-D model (outer CV, product rule) | all | 2939 | 91 | 0.9430 | 0.9120 | 0.8550 | 0.9700 | 0.8830 | 0.912 [0.899, 0.925] | 0.881 [0.863, 0.900] |
| CREMA-D model (outer CV, product rule) | <40 | 1825 | 57 | 0.9570 | 0.9190 | 0.8630 | 0.9760 | 0.9030 | 0.923 [0.907, 0.939] | 0.890 [0.867, 0.913] |
| CREMA-D model (outer CV, product rule) | 40-49 | 532 | 16 | 0.9240 | 0.9140 | 0.8560 | 0.9720 | 0.8510 | 0.903 [0.874, 0.938] | 0.870 [0.824, 0.915] |
| CREMA-D model (outer CV, product rule) | >=50 | 582 | 18 | 0.9250 | 0.8840 | 0.8260 | 0.9480 | 0.8560 | 0.888 [0.861, 0.916] | 0.867 [0.816, 0.911] |

### Age gap: AUC(>=50) - AUC(<40), and ElderReact gap - CREMA-D gap (clean-condition clips; * = CI excludes 0)

| quantity | metric | value | 95% CI |
|---|---|---|---|
| age gap: ElderReact model (source stats) | mean | +0.012 | [-0.019, +0.044] |
| age gap: ElderReact model (source stats) | distress | -0.028 | [-0.082, +0.035] |
| age gap: ElderReact model (target stats) | mean | +0.004 | [-0.031, +0.041] |
| age gap: ElderReact model (target stats) | distress | -0.014 | [-0.069, +0.054] |
| age gap: CREMA-D model (outer CV, product rule) | mean | -0.036 | [-0.066, +0.002] |
| age gap: CREMA-D model (outer CV, product rule) | distress | -0.022 | [-0.079, +0.032] |
| gap difference: ElderReact model (source stats) vs CREMA-D | mean | +0.048 | [+0.008, +0.083] * |
| gap difference: ElderReact model (target stats) vs CREMA-D | mean | +0.040 | [-0.001, +0.077] |
| gap difference: ElderReact model (source stats) vs CREMA-D | distress | -0.005 | [-0.081, +0.077] |
| gap difference: ElderReact model (target stats) vs CREMA-D | distress | +0.008 | [-0.069, +0.091] |

### Dev selection (ElderReact)

| modality | emotion | C | beta | dev_auc |
|---|---|---|---|---|
| a | anger | 0.0100 | 0.8022 | 0.6069 |
| a | disgust | 0.0100 | 0.7436 | 0.6121 |
| a | fear | 0.0100 | 0.7730 | 0.6638 |
| a | happiness | 0.0100 | 0.7300 | 0.6586 |
| a | sadness | 0.0010 | 0.6007 | 0.5375 |
| v | anger | 0.0100 | 0.7586 | 0.6500 |
| v | disgust | 0.0010 | 0.1302 | 0.5124 |
| v | fear | 0.0010 | 1.0604 | 0.6513 |
| v | happiness | 0.0100 | 1.6229 | 0.8377 |
| v | sadness | 0.0010 | 1.5362 | 0.6279 |
