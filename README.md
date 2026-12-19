# vsearch: a visual search engine built from the papers up

Upload a photo, pick the object you care about, and get the most similar images from a gallery. Exact matches of the same picture are flagged after geometric verification. It is the core loop of a Lens-style product. I built it from ImageNet features up:
- global descriptors from five retrieval papers;
- learned whitening and metric-learning heads;
- my own ANN indexes (IVF-Flat, IVF-PQ, HNSW);
- query expansion and k-reciprocal re-ranking;
- RootSIFT + RANSAC spatial verification;
- object proposals from my [real-time detector](https://github.com/sahariya-divyansh/realtime-object-detection);
- an ONNX-only serving path with a web UI.

![web UI](assets/ui.jpg)

*A synthetic phone photo of a Caltech-101 bonsai pasted over another picture. The detector proposed the plant ("pottedplant", a VOC class) and the salient-region box; clicking the plant searched it, and spatial verification found the exact source image (262 inliers) above other bonsai.*

Everything is measured. The tables below come from scripts in `experiments/` and are saved in `results/`. Every choice is made on held-out validation data, and the test data is evaluated once.

## How a query runs

```
photo ─► proposals (rtdet detector + SCDA salient box) ─► user clicks or drags a box
      ─► letterboxed box ─► embedder.onnx (ResNet-50 ─► SCDA pooling, 2 scales ─► learned whitening) ─► 512-d
      ─► IVF index ─► [αQE re-query] ─► [RootSIFT + RANSAC on the top 20] ─► results, verified matches first
```

Offline, PyTorch extracts every descriptor variant once. The experiments pick the embedding on validation classes, and the winner is exported as a single ONNX graph with pooling and projection baked in. Serving needs only onnxruntime, OpenCV, NumPy and FastAPI. More in [docs/design.md](docs/design.md).

## Results

### 1. Which global descriptor (CUB-200-2011, zero-shot)

CUB-200-2011 is 200 bird species; telling them apart is a fine-grained problem. The split is the standard metric-learning one:
- classes 0–99 for learning: 0–79 train, 80–99 validation;
- classes 100–199, never seen, for testing: 5,924 images, each queried against all the others.

The backbone is an ImageNet ResNet-50, frozen. Whitening is learned on classes 0–99, with its shrinkage and dimension chosen on validation. "Lw" is supervised whitening, after GeM's learned whitening, here using class labels.

| descriptor | dim | R@1 | MAP@R | R@1 PCA-w | MAP@R PCA-w | R@1 Lw | MAP@R Lw |
|---|---|---|---|---|---|---|---|
| MAC | 2048 | 50.5 | 11.4 | 54.8 | 16.9 | 55.4 | 18.6 |
| MAC multi-scale | 2048 | 51.8 | 12.2 | 55.4 | 17.5 | 57.2 | 19.4 |
| SPoC | 2048 | 42.1 | 9.9 | 47.5 | 12.7 | 48.5 | 15.0 |
| SPoC multi-scale | 2048 | 43.1 | 10.3 | 47.4 | 13.0 | 48.4 | 15.2 |
| GeM (p=3) | 2048 | 49.7 | 12.3 | 53.1 | 16.0 | 54.9 | 17.8 |
| GeM (p=3) multi-scale | 2048 | 50.2 | 12.6 | 53.4 | 16.1 | 54.9 | 18.2 |
| R-MAC | 2048 | 51.4 | 13.5 | 55.4 | 16.3 | 58.0 | 18.2 |
| R-MAC multi-scale | 2048 | 52.8 | 13.8 | 56.1 | 16.9 | 59.3 | 19.0 |
| SCDA | 4096 | 53.6 | 14.6 | 59.7 | 19.0 | 61.6 | 20.7 |
| SCDA multi-scale | 4096 | 54.8 | 14.7 | 61.2 | 19.4 | 62.8 | 21.6 |
| SCDA mask + GeM | 2048 | 54.7 | 15.0 | 58.9 | 18.7 | 61.7 | 20.7 |
| SCDA mask + GeM multi-scale | 2048 | 55.2 | 15.0 | 61.0 | 19.2 | 62.7 | 21.5 |

Selected on validation: `scda_ms` + supervised whitening (shrinkage 0.3, 512-d).

- **The baseline is honest.** The Metric Learning Reality Check paper reports P@1 51.05 / MAP@R 14.21 for an ImageNet-pretrained BN-Inception on exactly this split. My raw descriptors land in the same place: GeM 49.7 / 12.3, SCDA 53.6 / 14.6.
- **SCDA wins on birds.** It pools only over the largest blob of above-average activation, which mostly drops the background. That is the paper's claim for fine-grained retrieval, and it holds with a ResNet-50.
- **GeM does not beat MAC once whitened** (17.8 vs 18.6 MAP@R). In the GeM paper p is learned together with a fine-tuned network. With frozen features and p fixed at 3, the advantage does not show up.
- **Supervised whitening is the biggest single gain:** +5 to +7 MAP@R points over the raw descriptors, for one matrix multiply at query time.
- **A second scale (1/√2) helps a little but consistently:** +0.2 to +0.9 MAP@R after whitening, for 1.5× the compute.

### 2. Does a trained head beat whitening?

Same frozen SCDA features. A 512-d linear head is trained on classes 0–79 with each loss, and the learning rate and number of epochs are chosen on 80–99.

| embedding | dim | R@1 | R@2 | R@4 | R@8 | MAP@R |
|---|---|---|---|---|---|---|
| SCDA, no head | 4096 | 53.7 | 66.1 | 76.5 | 85.1 | 14.6 |
| SCDA + supervised whitening (Table 1) | 512 | 61.6 | 73.0 | 82.6 | 89.1 | 20.7 |
| SCDA + Proxy-Anchor head | 512 | 61.5 | 73.0 | 82.5 | 89.5 | 21.1 |
| SCDA + NormSoftmax head | 512 | 60.7 | 72.3 | 81.9 | 88.8 | 20.4 |

No, not by a margin that matters. On validation, whitening scores 62.6 MAP@R, Proxy-Anchor 62.2 and NormSoftmax 61.6. On test, Proxy-Anchor is 0.4 points ahead, which is smaller than what a 20-class validation split can resolve. Whitening ships: it is closed-form, fits in seconds, and has two hyperparameters.

Proxy-Anchor peaks on validation after 3 epochs and NormSoftmax after 7. After that, both decline while the training loss keeps falling. With 80 classes of about 30 images each and a frozen trunk, a linear head can only re-weight what ImageNet features already encode, and whitening already does that well. Proxy-Anchor's published 68.4 R@1 at 512-d comes from training the whole network. Fine-tuning is next on the list in the design notes.

### 3. Re-ranking

On the final embedding (SCDA multi-scale + whitening). Parameters are chosen on validation unless marked otherwise:

| re-ranking | parameters | R@1 | R@2 | R@4 | R@8 | MAP@R |
|---|---|---|---|---|---|---|
| none |  | 62.8 | 74.1 | 83.0 | 89.9 | 21.6 |
| αQE | n=20, α=1 (val-tuned) | 57.2 | 66.9 | 75.6 | 83.2 | 24.3 |
| αQE | n=10, α=3 (engine default, not tuned) | 62.2 | 72.0 | 80.2 | 88.0 | 24.1 |
| DBA | k=50, α=0 (val-tuned) | 58.7 | 70.9 | 80.3 | 87.3 | 28.5 |
| DBA + αQE | as above | 59.4 | 69.1 | 76.3 | 83.2 | 31.2 |
| k-reciprocal | k1=20, k2=6, λ=0.3 (paper) | 62.9 | 72.5 | 80.2 | 86.4 | 32.4 |
| k-reciprocal | k1=50, k2=10, λ=0.1 (val-tuned) | 62.7 | 72.3 | 79.4 | 85.1 | 33.5 |

- **The weighting in αQE matters more than the tuning.** Averaging the query with 20 neighbours at α=1 pulls in more same-species images further down the list. But when the first hit is the wrong species, the average drifts towards it, and R@1 falls by 6 points. With α=3, neighbours count by similarity cubed, so weak ones barely move the query. That gets almost the same MAP@R gain for 0.6 points of R@1. Validation picked α=1 because I tuned on MAP@R alone, and on MAP@R the two are equal. The lesson is to tune on the metric the product needs, which here includes R@1.
- **k-reciprocal keeps R@1 and adds 11 MAP@R points, but the comparison flatters it.** In this leave-one-out protocol every query is also a gallery image, so DBA and k-reciprocal see the query's neighbourhood offline. A new photo is not in anyone's neighbour list, and k-reciprocal's Jaccard distance is computed over the whole candidate set at once. It is a batch method, so it stays an offline result and is not in the serving path.
- **Tuning re-ranking needs an embedding that has not seen the validation classes.** The deployed whitening is fit on classes 0–99, so these parameters are tuned on a copy fit on 0–79 only. My first version tuned on the deployed embedding, where validation neighbours are unrealistically clean.
- **Some validation picks sit at the edges of their grids** (k=50 for DBA, k1=50 for k-reciprocal).

The service exposes αQE as a flag (`expand`, with n=10 and α=3) and leaves it off. A results page lives or dies by its first few results, and I decided the default before seeing this table; the α=3 row says turning it on would cost little.

### 4. Approximate nearest neighbours

All indexes are my own NumPy code. The database is the 20,497 CUB + Caltech-101 gallery embeddings (512-d). The queries are the 1,000 synthetic phone photos from Table 5, which are not in the database, run one at a time on a single thread. Recall is measured against exact search.

| index | parameters | bytes/vector | recall@1 | recall@10 | ms/query | build s |
|---|---|---|---|---|---|---|
| Flat (exact) |  | 2048 | 1.000 | 1.000 | 1.98 | 0.0 |
| IVF-Flat | nlist=572, nprobe=1 | 2113 | 0.724 | 0.709 | 0.08 | 17.7 |
| IVF-Flat | nlist=572, nprobe=4 | 2113 | 0.934 | 0.931 | 0.14 | 17.7 |
| IVF-Flat | nlist=572, nprobe=16 | 2113 | 0.989 | 0.988 | 0.32 | 17.7 |
| IVF-Flat | nlist=572, nprobe=64 | 2113 | 1.000 | 0.999 | 0.89 | 17.7 |
| IVF-PQ | 16-byte codes, nprobe=16 | 107 | 0.400 | 0.493 | 0.34 | 34.0 |
| IVF-PQ | 16-byte codes, nprobe=16, exact re-rank of 10×k | 2155 | 0.960 | 0.938 | 0.45 | 35.1 |
| IVF-PQ | 64-byte codes, nprobe=16 | 155 | 0.686 | 0.724 | 0.50 | 53.6 |
| IVF-PQ | 64-byte codes, nprobe=16, exact re-rank of 10×k | 2203 | 0.987 | 0.987 | 0.60 | 53.5 |
| HNSW | M=16, efC=100, ef=16 | 2115 | 0.926 | 0.921 | 0.25 | 26.1 |
| HNSW | M=16, efC=100, ef=32 | 2115 | 0.963 | 0.965 | 0.36 | 26.1 |
| HNSW | M=16, efC=100, ef=64 | 2115 | 0.974 | 0.980 | 0.56 | 26.1 |
| HNSW | M=16, efC=100, ef=128 | 2115 | 0.989 | 0.990 | 0.99 | 26.1 |

- **IVF-Flat is the best trade-off here, so it is the demo default.** It gets 0.99 recall@10 at 0.32 ms, six times faster than exact search. I expected HNSW to win, but my HNSW is a Python loop of small steps while an IVF query is two large matrix products. The [design notes](docs/design.md#indexes-i-wrote-myself) go into why.
- **Product quantisation is a memory story.** 16-byte codes are 19× smaller than the float vectors, but on their own they find the true nearest neighbour only 40% of the time. Re-ranking a shortlist of 10×k candidates with exact vectors brings that back to 0.96. In a real deployment, those exact vectors would sit on disk and only the shortlist would be read.
- **At 20k vectors, exact search costs only 2 ms.** The indexes are here to be measured. They start to matter from a few hundred thousand vectors up.

### 5. Finding the exact picture (instance retrieval)

This is the "where is this picture from" half of Lens. The gallery is Caltech-101 (8,709 images). The queries are 1,000 synthetic phone photos of gallery images, in two kinds:
- **view**: a partial view with perspective, lighting, blur, noise and JPEG;
- **in-scene**: the picture pasted into another gallery image, covering 25–60% of the frame. These are also searched with the box of the pasted picture, which stands in for the user's click.

A query succeeds if its source image comes back first (R@1) or in the top 10 (R@10). View queries have no box, so their numbers are the same in every row of an embedding.

| embedding | query | R@1 view | R@10 view | R@1 in-scene | R@10 in-scene |
|---|---|---|---|---|---|
| GeM | whole image | 84.2 | 95.2 | 25.8 | 44.8 |
| GeM | box, letterbox | 84.2 | 95.2 | 52.4 | 79.4 |
| GeM | box, centre crop | 84.2 | 95.2 | 75.4 | 91.2 |
| GeM + PCA whitening fit on the gallery | whole image | 85.4 | 97.2 | 34.2 | 63.4 |
| GeM + PCA whitening fit on the gallery | box, letterbox | 85.4 | 97.2 | 62.2 | 84.6 |
| GeM + PCA whitening fit on the gallery | box, centre crop | 85.4 | 97.2 | 79.6 | 94.0 |
| deployed embedding | whole image | 78.4 | 92.6 | 28.2 | 49.0 |
| deployed embedding | box, letterbox (engine) | 78.4 | 92.6 | 57.6 | 81.6 |
| deployed embedding | box, centre crop | 78.4 | 92.6 | 71.8 | 89.6 |
| deployed embedding + verification of top 20 | whole image | 94.4 | | 52.0 | |
| **deployed embedding + verification of top 20** | **box, letterbox (engine)** | **94.4** | | **84.4** | |
| deployed embedding + verification of top 20 | box, centre crop | 94.4 | | 92.4 | |

- **Search the object, not the photo.** When the picture covers a third of the frame, a whole-image query finds it 28% of the time, and a box query 58–72%.
- **The embedding tuned for bird species is worse at finding the same picture.** Supervised whitening learns what separates species and discards the rest, including details that identify one exact photo. Plain GeM with unsupervised whitening beats it by 5–8 points here. A real system would use a separate model per task. I kept one, for a single index.
- **Geometric verification more than makes up for it.** RootSIFT + RANSAC on the top 20 moves candidates with at least 15 inliers to the top. That takes R@1 from 78 to 94 for views and from 58 to 84 for in-scene boxes. It cannot recover what the global search did not put in the top 20.
- **The engine's box view costs 14 points here, and 8 after verification.** Letterboxing a box is the right call for category search: it was chosen on CUB validation classes (Table 6), and it keeps the whole object. But Caltech gallery images are embedded with a centre crop, and when the box is around a picture that is itself in the gallery, a centre crop of the box reproduces the gallery's view exactly. The design notes explain the proper fix, which is to embed at the image's own aspect ratio everywhere.

**When to show "exact match".** Moving a result up and telling the user "this is the same picture" are separate decisions, so they have separate thresholds. Here is the badge threshold on the engine's lists:

| min inliers | queries with a badge % | source badged % | wrong image badged % | wrong badges in the source's class % |
|---|---|---|---|---|
| 15 | 89.8 | 88.2 | 15.2 | 99.6 |
| 30 | 83.1 | 82.2 | 9.2 | 99.4 |
| 50 | 71.8 | 71.5 | 5.4 | 98.7 |
| 80 | 52.5 | 52.5 | 2.4 | 97.3 |
| 100 | 42.9 | 42.9 | 1.3 | 95.8 |

A badge on an image that is not in the photo counts as wrong. The background of an in-scene query is in the photo, so it does not count. The engine uses 100 inliers, chosen on half the queries as the smallest threshold with at most 1% wrong badges. On the other half it gives 1.4% wrong and badges the source 41% of the time.

The trade-off is steep because Caltech-101 has near-duplicates: 96–99.6% of the wrong badges fall in the source's own class. Below are six of the strongest, each pair being a query's source and the image that wrongly got the badge, with its inlier count:

![near-duplicates in Caltech-101](assets/near_duplicates.jpg)

They are the same scorpion photo, once with a caption and once with a frame; one octopus drawing with two different heads; a stegosaurus drawing and a statue render, each recoloured; the same ketch photo cropped differently; and one motorbike render in two paint colours. At lower counts they are the same people against the same wall in *Faces*, and similar side views of motorbikes on white. Against ground truth that knows one source per query they count as errors. For a Lens-style product most of them are right answers, and it would group them as duplicates.

Verification is the most expensive stage by far: 92 ms per query for 20 candidates when their local features are cached, 219 ms when they are not (Table 7). So it is opt-in.

### 6. Searching the object instead of the photo (CUB test)

The query is cut down to a box before it is embedded. The box comes from one of three places:
- SCDA: free and class-agnostic;
- the detector: rtdet's highest-scoring "bird" box, falling back to SCDA when there is none, as the engine does;
- CUB's annotations, as an upper bound.

"Query only" searches whole gallery images with the boxed query, which is what a user cropping a photo does. "Both" also boxes every gallery image the same way, which is what an engine that indexes detected objects does.

| query region | IoU with ground truth | IoU ≥ 0.5 | R@1 query only | MAP@R query only | R@1 both | MAP@R both |
|---|---|---|---|---|---|---|
| whole image | | | 62.8 | 21.6 | 62.8 | 21.6 |
| SCDA box | 0.52 | 55.3% | 62.6 | 21.2 | 64.6 | 22.3 |
| detector box | 0.73 | 92.5% | 64.2 | 21.9 | 64.2 | 22.6 |
| ground-truth box | 1.00 | 100% | 64.7 | 22.6 | 66.8 | 24.0 |

A box still has to become the square image the embedder sees. That was decided first, on the validation classes with ground-truth boxes. There are only 20 of those classes, so the numbers are higher than on the 100 test classes:

| box → view | R@1 | MAP@R |
|---|---|---|
| crop the box, then the usual centre crop | 88.1 | 57.0 |
| grow the box to a square inside the image | 93.1 | 63.5 |
| **letterbox: pad the box to a square** | **94.1** | **64.3** |

- **The view mattered more than where the box came from.** My first version cropped the box and let the embedder's centre crop cut its long side, which takes off a bird's head or tail. That made boxes look harmful. On validation it costs 6 R@1 and 7 MAP@R points against letterboxing. The letterbox margin is sized so that the centre crop removes only padding (`box_region` in `data/images.py`).
- **On birds, a box helps far less than it does for instance search.** Even a perfect box adds only 1.9 R@1 to the query (Table 5 saw +30 for in-scene pictures). CUB photos are already framed on the bird, and SCDA pooling already ignores most of the background. That is also why cropping to the SCDA box changes nothing on its own (62.6 against 62.8).
- **The detector is close to ground truth on the query side.** It finds a bird in 97% of the test images, with a mean IoU of 0.73, and gives 64.2 R@1 against 64.7 for perfect boxes.
- **Indexing objects pays off with good boxes.** Ground-truth boxes on both sides add 4.0 R@1 and 2.4 MAP@R. With automatic boxes the gain is 1.4–1.8 R@1 and 0.7–1.0 MAP@R. The gap between detector and ground-truth boxes is 0.5 R@1 on the query side alone but 2.6 when both sides are boxed, so a better localiser is worth most on the gallery side.

### 7. Latency

This is the real serving path, `SearchEngine.search`, on the 20,497-image demo index (IVF-Flat). It runs 100 synthetic phone photos one at a time, with onnxruntime on 4 threads of a 4-core CPU. Milliseconds, p50 / p95:

| configuration | embed | search | verify | total |
|---|---|---|---|---|
| proposals (detector + SCDA box), on upload | | | | 52.8 / 58.7 |
| global search | 81.2 / 103.7 | 1.2 / 1.6 | | **82.7 / 104.9** |
| + αQE | 88.2 / 97.6 | 2.1 / 2.8 | | 90.4 / 100.0 |
| + verification of the top 20, cold cache | 85.0 / 102.5 | 1.1 / 1.5 | 218.8 / 342.0 | 309.6 / 432.1 |
| + verification of the top 20, warm cache | 91.0 / 104.4 | 1.0 / 1.4 | 91.7 / 181.6 | **186.8 / 277.6** |

- **A query costs about one embedding.** Resizing plus ResNet-50 at two scales takes 80 ms; the index takes 1 ms.
- **Two fixes came out of measuring this table.** Spatial verification used to take 758 ms cold and 490 ms warm. Profiling showed that 80% of it was my RANSAC running 2,000 Python iterations on wrong candidates with a dozen matches. Batched hypotheses, trying every minimal sample when there are few, and a thread pool for SIFT brought it to 219 ms cold and 92 ms warm. Separately, onnxruntime's idle threads were spinning and starving the NumPy work around the model. Turning that off took a plain query from 128 to 82 ms. The [design notes](docs/design.md#making-verification-affordable) have the details.
- **Cold against warm** is whether the candidates' local features are still in the engine's LRU cache. Storing them at index time would make every query warm; that is on the list.

## Quick start

```bash
make install            # pip install -e ".[train,dev]"
make data weights       # CUB-200-2011 + Caltech-101, ImageNet ResNet-50
make features           # every descriptor of every image -> features/ (about 45 min on 4 CPU cores)
make experiments        # the tables above -> results/*.md
make embedder index     # export the validation-chosen embedder, build the CUB + Caltech demo index
make serve              # http://127.0.0.1:8000
```

Serving only, without PyTorch:

```bash
pip install -e .
vsearch build  --embedder artifacts/embedder.onnx --gallery folder=~/Pictures --out index/mine
vsearch search --index index/mine --image query.jpg --auto-box --verify 20
vsearch serve  --index index/mine --detector rtdet_mbv3_320.onnx   # from the detector repo's models/
```

An index directory holds the embedder that built it, so a query can never be embedded by a different model than the gallery (see [design](docs/design.md#the-index-directory-is-the-unit-of-deployment)). `make docker` builds a runtime-only image.

### HTTP API

| | |
|---|---|
| `GET /health` | gallery size, index type, embedding dimension |
| `POST /api/propose` | multipart `file` → candidate boxes from the detector plus the SCDA box |
| `POST /api/search` | multipart `file`, optional `box=x1,y1,x2,y2`, `k`, `verify`, `expand` → ranked results with per-stage timings |
| `GET /api/image/{id}` | gallery thumbnail |

## Layout

```
src/vsearch/
  features/   ResNet-50 trunk, pooling (MAC, SPoC, GeM, R-MAC, SCDA), whitening, metric-learning heads
  index/      k-means, product quantiser, flat, IVF-Flat, IVF-PQ, HNSW; one interface, .npz persistence
  rerank/     αQE, DBA, k-reciprocal, RootSIFT + RANSAC verification
  detect/     object proposals from an rtdet ONNX model
  engine.py   query pipeline: crop, embed, search, expand, verify, with timings
  export.py   embedder to ONNX (pooling + projection in the graph), parity-checked
  build.py    gallery -> index directory
  serve/      FastAPI app and the web UI
  metrics.py  Recall@K, MAP@R
experiments/  one script per table or figure; results/ holds their output
scripts/      dataset and weight download, UI screenshot
docs/         design notes and reading notes for every paper used
```

## Tests

`pytest` (about 45 s; `-m "not slow"` skips the ONNX exports) covers:
- indexes: flat is exact; recall grows with nprobe, PQ code size, refinement and ef; save/load round trips;
- metrics: MAP@R against its definition;
- whitening: decorrelates, and supervised beats PCA on a constructed problem;
- pooling: GeM interpolates between SPoC and MAC; the tensor connected components match SciPy;
- box views: letterboxing keeps the whole box and nothing outside it, a centre crop cuts it;
- re-ranking: RANSAC recovers known transforms and ignores outliers, its batched minimal fits match the one-at-a-time ones, and with few matches it tries every sample; verification separates the same object from a different one;
- export: the ONNX embedder matches the PyTorch maths for GeM, multi-scale MAC and SCDA;
- engine and API: SCDA box mapped back through the letterbox, end-to-end search with verification, separate re-ranking and exact-match thresholds, bad input, thumbnails.

CI runs lint, the tests on Python 3.11 and 3.13, and a runtime-only job without PyTorch.

## Limitations

Galleries of about 20k images, a frozen backbone, synthetic instance queries and a 20-class detector. [docs/design.md](docs/design.md) discusses each limitation and what I would do next. Reading notes for the papers behind every component are in [docs/papers.md](docs/papers.md).
