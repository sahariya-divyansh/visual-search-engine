| embedding | query | R@1 view | R@10 view | R@1 in-scene | R@10 in-scene |
|---|---|---|---|---|---|
| GeM | whole image | 84.2 | 95.2 | 25.8 | 44.8 |
| GeM | box, letterbox | 84.2 | 95.2 | 52.4 | 79.4 |
| GeM | box, centre crop | 84.2 | 95.2 | 75.4 | 91.2 |
| GeM + PCA-w (gallery) | whole image | 85.4 | 97.2 | 34.2 | 63.4 |
| GeM + PCA-w (gallery) | box, letterbox | 85.4 | 97.2 | 62.2 | 84.6 |
| GeM + PCA-w (gallery) | box, centre crop | 85.4 | 97.2 | 79.6 | 94.0 |
| final: scda_ms + supervised whitening (512-d) | whole image | 78.4 | 92.6 | 28.2 | 49.0 |
| final: scda_ms + supervised whitening (512-d) | box, letterbox | 78.4 | 92.6 | 57.6 | 81.6 |
| final: scda_ms + supervised whitening (512-d) | box, centre crop | 78.4 | 92.6 | 71.8 | 89.6 |
| final: scda_ms + supervised whitening (512-d) + verification of top 20 | whole image | 94.4 |  | 52.0 |  |
| final: scda_ms + supervised whitening (512-d) + verification of top 20 | box, letterbox | 94.4 |  | 84.4 |  |
| final: scda_ms + supervised whitening (512-d) + verification of top 20 | box, centre crop | 94.4 |  | 92.4 |  |

Verification moves candidates with at least 15 RANSAC inliers to the top. The exact-match badge needs more. Badge threshold on the query-box lists, all 1,000 queries:

| min inliers | queries with a badge % | source badged % | wrong image badged % | wrong badges in the source's class % |
|---|---|---|---|---|
| 15 | 89.8 | 88.2 | 15.2 | 99.6 |
| 20 | 87.9 | 86.5 | 12.7 | 99.4 |
| 30 | 83.1 | 82.2 | 9.2 | 99.4 |
| 40 | 77.3 | 77.1 | 6.3 | 99.0 |
| 50 | 71.8 | 71.5 | 5.4 | 98.7 |
| 60 | 64.5 | 64.5 | 4.0 | 98.2 |
| 80 | 52.5 | 52.5 | 2.4 | 97.3 |
| 100 | 42.9 | 42.9 | 1.3 | 95.8 |

Chosen on half the queries: 100 inliers (smallest threshold that badges a wrong image for at most 1% of them). On the other half: 1.4% wrong, source badged for 40.8%. Matching and RANSAC cost 45 ms per query on one core for 20 candidates, with all local features precomputed (latency.py measures the whole stage in the engine).
