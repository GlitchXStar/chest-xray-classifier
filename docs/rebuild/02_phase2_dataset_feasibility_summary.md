# Phase 2: dataset and class feasibility (summary)

Decision (2026-12-07): **VinDr-CXR, 3 classes: Cardiomegaly, Pleural effusion, Lung opacity.**

## Datasets compared

| | VinDr-CXR | CheXpert (+ CheXlocalize) | NIH ChestX-ray14 |
|---|---|---|---|
| Images | 18,000 (15,000 train / 3,000 test) | 224,316 (65,240 patients) | 112,120 (30,805 patients) |
| Train labels | 3 radiologists per image | NLP from reports, with "uncertain" | NLP from reports |
| Test labels | 5-radiologist consensus | 234 val / 668 test, radiologists | same NLP labels |
| Localization | Boxes, 22 findings, train + test | Segmentations, 10 findings, val/test only | ~1,000 boxes, 8 classes |
| Patient IDs | No (removed) | Yes | Yes |
| Size | ~192 GB DICOM | ~11 GB small version | ~42 GB |
| Access | PhysioNet credentialed + CITI + DUA | Stanford research use agreement | Open |

## VinDr-CXR class counts (paper; train = majority of 3 readers)

| Finding | Train | Test | Boxes | Decision |
|---|---|---|---|---|
| Cardiomegaly | 1,817 | 309 | Yes | Keep |
| Pleural effusion | 634 | 111 | Yes | Keep |
| Lung opacity | 547 | 84 | Yes | Keep |
| Pneumothorax | 58 | 18 | Yes | Too rare |
| Consolidation | 121 | 96 | Yes | Too few train positives |
| Pneumonia (global) | 469 | 246 | No | Not chosen: no localization, clinical rather than radiographic label |

## Known risks

- PhysioNet credentialing must be done by the project owner.
- ~192 GB DICOM vs ~188 GB free: convert in batches to 1024 px PNG.
- No patient IDs: use official split, near-duplicate check, report as limitation.
- Small test positives (84 to 309 per class): bootstrap CIs required.

## Sources

- https://physionet.org/content/vindr-cxr/
- https://arxiv.org/abs/2012.15029 (VinDr-CXR)
- https://arxiv.org/abs/1901.07031 (CheXpert)
- https://aimi.stanford.edu/datasets/chexlocalize
- https://arxiv.org/abs/1705.02315 (ChestX-ray8/14)
