| query region | IoU vs GT | IoU>=0.5 % | R@1 (query only) | MAP@R (query only) | R@1 (both) | MAP@R (both) |
|---|---|---|---|---|---|---|
| whole image | - | - | 62.8 | 21.6 | 62.8 | 21.6 |
| SCDA box | 0.52 | 55.3 | 62.6 | 21.2 | 64.6 | 22.3 |
| detector box | 0.73 | 92.5 | 64.2 | 21.9 | 64.2 | 22.6 |
| ground-truth box | 1.00 | 100.0 | 64.7 | 22.6 | 66.8 | 24.0 |

Embedding: scda_ms + supervised whitening (512-d). Boxes are turned into views with `letterbox`. The detector found a bird in 97.4% of the test images (SCDA box used otherwise).

Box view, chosen on the validation classes (ground-truth boxes, query only, embedding fit on 0-79):

| box view | R@1 | MAP@R |
|---|---|---|
| crop | 88.1 | 57.0 |
| square | 93.1 | 63.5 |
| letterbox | 94.1 | 64.3 |
