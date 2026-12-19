20,497 vectors, 512-d (scda_ms + supervised whitening (512-d)); 1,000 queries; single thread.

| index | parameters | bytes/vector | recall@1 | recall@10 | ms/query | build s |
|---|---|---|---|---|---|---|
| Flat (exact) |  | 2048 | 1.000 | 1.000 | 1.98 | 0.0 |
| IVF-Flat | nlist=572, nprobe=1 | 2113 | 0.724 | 0.709 | 0.08 | 17.7 |
| IVF-Flat | nlist=572, nprobe=4 | 2113 | 0.934 | 0.931 | 0.14 | 17.7 |
| IVF-Flat | nlist=572, nprobe=16 | 2113 | 0.989 | 0.988 | 0.32 | 17.7 |
| IVF-Flat | nlist=572, nprobe=64 | 2113 | 1.000 | 0.999 | 0.89 | 17.7 |
| IVF-PQ | m=16 (16 B codes), nprobe=16 | 107 | 0.400 | 0.493 | 0.34 | 34.0 |
| IVF-PQ | m=16 (16 B codes), nprobe=16, refine x10 | 2155 | 0.960 | 0.938 | 0.45 | 35.1 |
| IVF-PQ | m=64 (64 B codes), nprobe=16 | 155 | 0.686 | 0.724 | 0.50 | 53.6 |
| IVF-PQ | m=64 (64 B codes), nprobe=16, refine x10 | 2203 | 0.987 | 0.987 | 0.60 | 53.5 |
| HNSW | M=16, efC=100, ef=16 | 2115 | 0.926 | 0.921 | 0.25 | 26.1 |
| HNSW | M=16, efC=100, ef=32 | 2115 | 0.963 | 0.965 | 0.36 | 26.1 |
| HNSW | M=16, efC=100, ef=64 | 2115 | 0.974 | 0.980 | 0.56 | 26.1 |
| HNSW | M=16, efC=100, ef=128 | 2115 | 0.989 | 0.990 | 0.99 | 26.1 |
