## Distress alarm ROC: convex vs deep (91 actors, 7441 clips)

|  | AUROC | 95% CI |
|---|---|---|
| product rule | 0.8476 | [0.831, 0.864] |
| P3 | 0.8465 | [0.830, 0.862] |
| deep model | 0.8763 | [0.860, 0.891] |
| deep model - product rule | 0.0287 | [0.013, 0.043] * |
| deep model - P3 | 0.0298 | [0.013, 0.045] * |

| operating point | FAR | miss |
|---|---|---|
| product rule (r > 0) | 0.2422 | 0.2285 |
| P3 (constraint d, alpha=0.25) | 0.0829 | 0.4819 |
| deep model (constraint d, alpha=0.25) | 0.1116 | 0.3513 |
