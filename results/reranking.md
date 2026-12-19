Embedding: scda_ms + supervised whitening (512-d)

| re-ranking | parameters | R@1 | R@2 | R@4 | R@8 | MAP@R |
|---|---|---|---|---|---|---|
| none |  | 62.8 | 74.1 | 83.0 | 89.9 | 21.6 |
| αQE | n=20, α=1 | 57.2 | 66.9 | 75.6 | 83.2 | 24.3 |
| αQE | n=10, α=3 (engine default) | 62.2 | 72.0 | 80.2 | 88.0 | 24.1 |
| DBA | k=50, α=0 | 58.7 | 70.9 | 80.3 | 87.3 | 28.5 |
| DBA + αQE | as above | 59.4 | 69.1 | 76.3 | 83.2 | 31.2 |
| k-reciprocal | k1=20, k2=6, λ=0.3 (paper) | 62.9 | 72.5 | 80.2 | 86.4 | 32.4 |
| k-reciprocal | k1=50, k2=10, λ=0.1 (val-tuned) | 62.7 | 72.3 | 79.4 | 85.1 | 33.5 |

DBA and k-reciprocal use the gallery's own neighbour graph. In this leave-one-out protocol every query is also a gallery item, so both see the query offline (a transductive setting that flatters them); αQE only uses the query's own results.
