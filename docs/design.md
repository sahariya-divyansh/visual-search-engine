# Design

## What it does

Given a photo, find the most similar images in a gallery. You can search with the whole photo or with one object in it. It works at two levels:

- **category**: "what bird is this?" CUB-200 species are the test bed;
- **instance**: "where is this exact picture/object?" Caltech-101 images photographed again, with synthetic phone-photo degradations.

It is the core loop of a Lens-style product, built from parts I wrote and can measure, on a CPU. It is not a web-scale system. The interesting constraints are the same, though: the query is a messy photo, the object is only part of it, latency matters, and the gallery must not be re-embedded every time something changes.

## Two paths

```
offline (PyTorch)                                   online (onnxruntime + NumPy, no PyTorch)
─────────────────                                   ─────────────────────────────────────────
images ─► ResNet-50 trunk ─► every descriptor       photo ─► proposals ─► user picks / draws a box
          (one pass: MAC, SPoC, GeM, R-MAC, SCDA)            │  rtdet detector (ONNX) + SCDA mask box
                │                                            ▼
                ▼                                    crop ─► embedder.onnx ─► query vector
   choose descriptor + whitening / head                                     │
   on validation classes only                                               ▼
                │                                    ANN index (IVF / IVF-PQ / HNSW / flat)
                ▼                                                           │
   export embedder.onnx  ─────────────────────────►  optional αQE: re-query with the expanded vector
   (trunk + pooling + projection in one graph)                              │
                │                                                           ▼
                ▼                                    optional spatial verification of the top N
   build index dir: embed gallery, train/add index   (RootSIFT + RANSAC, gallery features cached)
                                                                            │
                                                                            ▼
                                                     ranked results, exact matches flagged
```

The split is deliberate. Everything that needs PyTorch (feature extraction for experiments, whitening and head training, export) happens offline. The service only needs `onnxruntime`, OpenCV, NumPy and FastAPI. CI has a job that installs the runtime without PyTorch and runs the test suite, so this cannot silently break.

## Decisions

### Frozen backbone, learned projection

The backbone is an ImageNet ResNet-50 and is never fine-tuned. What is learned sits on top of a frozen pooled descriptor: either a whitening matrix (closed form, seconds) or a small linear head trained with Proxy-Anchor or normalised softmax on cached features (minutes on a CPU).

This gives up accuracy. The Proxy-Anchor paper reaches R@1 68.4 on CUB by fine-tuning end to end. But it means:
- experiments run on cached features in seconds, so each choice can be tuned on a validation split instead of guessed;
- the projection folds into the exported graph (the whitening becomes one `Linear` layer), so serving costs one ResNet-50 pass per scale and nothing else;
- swapping the backbone (for a CLIP or DINO image encoder, say) changes `export.py` and the cached features, nothing else.

Pinterest's 2015 paper made the same bet: pretrained features and good engineering first, training later.

### Choosing the embedding without looking at the test set

CUB is split by class: 0–79 train, 80–99 validation, 100–199 test (zero-shot: the test species are never seen). Every choice is made on validation: descriptor, whitening type, shrinkage, output dimension, head loss, learning rate and epochs. The winner is then re-fit on 0–99, and the test classes are evaluated once. Anything tuned on top of the embedding, like re-ranking parameters, is tuned on a copy fit on 0–79 only, because the re-fit one has seen the validation classes. `experiments/common.py:final_embedding` encodes this rule, and the export, index and serving steps all go through it. MAP@R is reported next to Recall@K, following the Metric Learning Reality Check paper.

### Deploying what validation chose

Validation picked an SCDA descriptor (Table 1). SCDA pools only over the largest connected blob of above-average activation, and "largest connected component" is not an ONNX operator. Two ways to ship it would have been to approximate it in the graph, or to send the raw feature map to NumPy and finish there. Both would make the served descriptor differ from the one that was evaluated. Instead `pooling.largest_component` computes it with tensor ops: every cell starts with its raster index and repeatedly takes the minimum over its 4-neighbours inside the mask, a fixed number of rounds. Then the component sizes are compared, with ties broken the way `scipy.ndimage.label` breaks them. A test checks it against SciPy on 1,200 random masks. The same function runs in the feature extractor and in the exported graph, so the descriptor in the experiments and the one in production are computed by the same code. The graph also returns the mask, which is where the SCDA query box comes from.

### Searching the object, not the photo

A photo of a bird on a branch is mostly branch. The engine offers query regions from two sources:
1. my real-time detector ([rtdet](https://github.com/sahariya-divyansh/realtime-object-detection)), loaded from its ONNX file, which returns letterboxed, decoded boxes with no NMS step to run;
2. the SCDA box: the largest blob of above-average activation in the last conv map. The embedding pass computes it anyway, so it is free. It is class-agnostic, so it also works for objects the detector was never trained on.

The UI shows both as clickable boxes and lets the user drag their own, as Pinterest's Flashlight does. `experiments/query_localization.py` measures whether cropping helps, and by how much each box source closes the gap to a ground-truth box.

### Turning a box into a view

The embedder sees a 256 px square: the standard evaluation view resizes the short side and centre-crops. For a whole photo that is fine. For a box it is not, because the centre crop cuts the ends off anything elongated. A flying bird or a sofa loses half its length.

`data.images.box_region` offers three ways to make a square of a box:
- `crop`: take the box as is and let the centre crop cut it;
- `square`: grow the box into the surrounding image;
- `letterbox`: pad it with a neutral colour, sized so that the centre crop removes exactly the padding.

On CUB validation classes with ground-truth boxes, letterbox wins (Table 6). It keeps the whole object and adds nothing the user did not select. The engine uses it.

It has a cost, which Table 5 shows. Gallery images are embedded with the centre-crop view. When the box is around a picture that is itself in the gallery, `crop` reproduces the gallery's view exactly and letterbox does not. The real fix is to stop centre-cropping altogether: embed every image, gallery and query, at its own aspect ratio and pool over the whole feature map, as the retrieval papers do. That means re-extracting every feature, so it is the first item in the list at the end.

### Indexes I wrote myself

`index/` has flat search, IVF-Flat, IVF-PQ (residual product quantisation, inner-product lookup tables, optional exact re-ranking) and HNSW (the paper's Algorithms 1, 2 and 4). They share one interface: `train`, `add`, `search` and `nbytes`, and they save to a single `.npz`. So `experiments/ann_benchmark.py` can compare them on recall, latency, memory and build time on the real embeddings.

In production I would use Faiss or hnswlib, and the interface is shaped so that either drops in. Writing them was the point: the benchmark numbers mean something to me because I know where the time goes.

The demo default is IVF-Flat, because Table 4 says so. I expected HNSW to win, as it does in the ann-benchmarks plots, but in NumPy it does not. An IVF query is two large matrix products (query against centroids, then against the probed lists), and NumPy runs those at full speed. An HNSW query is a greedy walk of a few hundred small steps, each one Python bookkeeping around a tiny matrix product, so interpreter overhead dominates. At this size IVF-Flat reaches 0.99 recall@10 in a third of the time HNSW needs, at the cost of a 20-second k-means. Compiled HNSW would reverse that, which is why the interface allows dropping in hnswlib. IVF-PQ is the choice when memory per vector matters: 16-byte codes instead of 2 KB, and an exact re-rank of a short list recovers most of the recall (Table 4).

### The index directory is the unit of deployment

```
index/demo/
  config.json    kind, size, dim, image root, build time
  embedder.onnx  the exact model that embedded the gallery
  index.npz      the ANN structure
  gallery.json   id -> path, label, class name
```

The classic failure in embedding search is a query model that no longer matches the model the gallery was embedded with. Here that cannot happen by accident: the embedder is copied into the index directory, and the server loads both from the same place. Image paths are stored relative to a root that can be overridden at load time (`--root`), so the same directory works on a laptop and in a container.

### Re-ranking is optional and staged by cost

- **αQE** costs one extra ANN query and a handful of vector reads. It is the only re-ranking that is cheap enough to leave on by default; Table 3 shows whether it pays off.
- **Spatial verification** (RootSIFT, mutual nearest neighbours with a ratio test, my RANSAC) is the expensive stage. It runs only on the top N, and gallery local features are kept in an LRU cache. A result with at least 15 inliers moves up; the rest keep their similarity order. A separate, much stricter threshold (100 inliers, chosen on half the instance queries) decides the "exact match" badge, because moving a result up and claiming it is the same picture cost different things when wrong. This is the DELF/DELG pipeline with classical local features.
- **k-reciprocal re-ranking** needs the gallery's own neighbour graph. It is evaluated offline (Table 3) but not wired into the online path.

### Making verification affordable

My first RANSAC was the textbook loop: draw a minimal sample, fit, count inliers, and repeat up to 2,000 times with adaptive stopping. Profiling the engine showed it took 80% of verification time. That was about 20 ms per candidate, against 13 ms to extract the candidate's SIFT and 1.5 ms to match. The reason is that most candidates are wrong. A wrong candidate has few matches (median 16) and a low inlier ratio, so adaptive stopping never kicks in and the loop runs all 2,000 iterations in Python.

Two changes fixed it. Hypotheses are now fitted and scored in batches of 256, as array operations. And when there are at most 2,000 minimal samples (up to 24 matches for an affine model), every one of them is tried, which is exact instead of probabilistic. RANSAC now costs 1.5 ms per candidate.

After that, SIFT extraction for the candidates and the query is the main cost. OpenCV releases the GIL, so the engine runs those extractions on a thread pool. Together, these changes took verification of 20 candidates from 758 to 219 ms p50 with a cold cache, and from 490 to 92 ms with a warm one (README, Table 7).

### Threads

The serving path calls onnxruntime once or twice per query and does everything else in NumPy and OpenCV. By default, onnxruntime's worker threads spin for a while after each run, waiting for more work; on a 4-core machine that starves whatever runs next. With spinning turned off (`ort_session.py`), the p50 query time fell from 128 to 82 ms. The index search went from 8.9 to 1.2 ms, and even the embedding step got faster, because its own resizing no longer competes with idle-spinning threads.

The detector repo measured the opposite. Its video loop calls a 6 ms model back to back, and turning spinning off there dropped it from 95 to 66 FPS. The right setting depends on the workload, so each repo uses the one its own measurement picked.

### Timing is part of the response

`/api/search` returns per-stage timings (embedding, search, verification) with every result list, and the UI prints them. Performance regressions show up while using the product, not only in a benchmark.

## Limitations

- **Small galleries.** 20k images. Exact search is still only 2 ms at this size; the indexes matter from the hundreds of thousands up, and there my pure-NumPy HNSW build (26 s here) would become the bottleneck. Adding vectors is supported, but deleting is not.
- **Synthetic instance queries.** The phone-photo queries are generated (crop, perspective, lighting, blur, noise, JPEG, pasting into another image). They are a controlled test, not a substitute for real photos taken of real objects.
- **Fine-grained species are hard for frozen features.** Most of the distance to the published CUB numbers is fine-tuning. The README gives the comparison honestly.
- **Detector vocabulary.** rtdet was trained on the 20 VOC classes. It finds birds, people, cars, chairs and bottles. For anything else, the SCDA box is the fallback.
- **No text queries.** A CLIP-style joint embedding would add "search by words". Out of scope.

## If I kept going

1. Embed at the image's own aspect ratio instead of a centre-cropped square, for the gallery and the query alike (see "Turning a box into a view").
2. Fine-tune the backbone with the Proxy-Anchor loss (the head code already has the loss), and measure how much of the gap it closes.
3. Index detected objects, not whole images, as Pinterest and Bing do. The query-localisation results say how much that is worth.
4. Anisotropic quantisation (ScaNN) for IVF-PQ, and a compiled HNSW build.
5. Real phone photos of a few hundred objects as an instance test set.
6. Store compact local features at index time, so that verification never extracts SIFT from gallery images while a user waits. Table 7 shows that is the difference between the cold and warm rows.
