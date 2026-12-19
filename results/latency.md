Milliseconds, p50 / p95 over 100 queries; 20,497-image ivf_flat index; onnxruntime with 4 threads on a 4-core CPU.

| configuration | proposals | embed | search + αQE | verify | total |
|---|---|---|---|---|---|
| proposals (detector + SCDA box) | 52.8 / 58.7 |  |  |  | 52.8 / 58.7 |
| global search |  | 81.2 / 103.7 | 1.2 / 1.6 | - | 82.7 / 104.9 |
| + αQE |  | 88.2 / 97.6 | 2.1 / 2.8 | - | 90.4 / 100.0 |
| + spatial verification (top 20) |  | 85.0 / 102.5 | 1.1 / 1.5 | 218.8 / 342.0 | 309.6 / 432.1 |
| + spatial verification (top 20), gallery features cached |  | 91.0 / 104.4 | 1.0 / 1.4 | 91.7 / 181.6 | 186.8 / 277.6 |
