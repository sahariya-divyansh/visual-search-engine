# Reading notes

The papers I read before writing this repo, grouped by the part of the system they shaped. Numbers are quoted from the papers. Where I did something different, I say so and why.

## Production systems

These told me what the pipeline should look like before any model choice.

**Visual Search at Pinterest**, Jing et al., KDD 2015. [arXiv:1505.07647](https://arxiv.org/abs/1505.07647)
- The main claim is organisational: a small team built and ran a large visual search system with off-the-shelf tools (AWS, Caffe, standard CNN features).
- Two-step object detection: weak text labels (aggregated pin descriptions and board titles) decide which detectors to run, e.g. bags and shoes, and only then do the visual detectors localise the objects.
- Takeaway for me: start from pretrained CNN features plus a good index, and measure. Do not start by training a big model.

**Visual Discovery at Pinterest**, Zhai et al., WWW 2017. [arXiv:1702.04680](https://arxiv.org/abs/1702.04680)
- Introduces the "Flashlight" cropper: the user picks or adjusts the region to search. Object detection proposes the regions.
- Reports that object detection plus an interactive crop UI clearly raised engagement in both search and recommendations.
- This is why the web UI in this repo shows detector boxes as clickable proposals and lets you drag your own box, and why `query_localization.py` exists.

**Learning a Unified Embedding for Visual Search at Pinterest**, Zhai et al., KDD 2019. [arXiv:1908.01707](https://arxiv.org/abs/1908.01707)
- One multi-task embedding replaced several product-specific ones and beat each of them.
- Discusses the domain gap between camera photos and clean catalogue images. My synthetic "phone photo" queries (`data/synthetic.py`) are a cheap stand-in for that gap.

**Visual Search at eBay**, Yang et al., KDD 2017. [arXiv:1706.03154](https://arxiv.org/abs/1706.03154)
- One network predicts the category and a compact binary signature, from a single forward pass.
- Search is restricted to the top predicted categories, then ranked by Hamming distance on the binary codes. The inventory is huge and changes constantly, so the index has to be cheap to update.
- I use compression too (IVF-PQ), but not category routing: my galleries are small enough that searching everything is cheaper than being wrong about the category.

**Web-Scale Responsive Visual Search at Bing**, Hu et al., KDD 2018. [arXiv:1802.04914](https://arxiv.org/abs/1802.04914)
- Tens of billions of images, thousands of features per image, answers in under 200 ms.
- A cascade: an inverted index (L0) using jointly trained k-means, then L1 ranking on PQ-compressed vectors, then a heavier L2 ranker. Detection drives "hotspots" on the query image.
- My engine is the same cascade shape at toy scale: ANN candidates, then optional query expansion, then expensive spatial verification on the top few.

**Visual Search at Alibaba (Pailitao)**, Zhang et al., KDD 2018. [arXiv:2102.04674](https://arxiv.org/abs/2102.04674)
- Category prediction first, then joint detection and feature learning, with weak labels mined from user clicks instead of manual boxes.
- Highlights the gap between real-shot query photos and online catalogue images, the same gap as Pinterest's.

## Global descriptors

**SPoC: Aggregating Local Deep Features for Image Retrieval**, Babenko & Lempitsky, ICCV 2015. [arXiv:1510.07493](https://arxiv.org/abs/1510.07493)
- Sum pooling of the last conv layer, then PCA whitening, beats max pooling and fully connected features for retrieval.
- Optional centring prior: a Gaussian weight that favours the middle of the image. I implement plain SPoC. The centring prior is a dataset bias, and the SCDA mask below is a learned-free way to do better.

**R-MAC: Particular Object Retrieval with Integral Max-Pooling**, Tolias, Sicre, Jégou, ICLR 2016. [arXiv:1511.05879](https://arxiv.org/abs/1511.05879)
- MAC per region over a multi-scale grid, with consecutive regions overlapping as close to 40% as possible. Each region is L2-normalised, PCA-whitened and summed.
- `pooling.rmac_regions` follows the paper's region sampling. I whiten after aggregation, not per region, which keeps one projection for all descriptors in Table 1.

**Fine-tuning CNN Image Retrieval with No Human Annotation (GeM)**, Radenović, Tolias, Chum, TPAMI 2018. [arXiv:1711.02512](https://arxiv.org/abs/1711.02512)
- Generalised mean pooling: (mean x^p)^(1/p). p = 1 is average pooling (SPoC) and p → ∞ is max pooling (MAC). A unit test checks both limits.
- Learned discriminative whitening (Lw), from matching and non-matching pairs, beats PCA whitening. My `Whitening.supervised` is the class-label version: whiten the within-class covariance, then rotate onto the directions of largest remaining variance.
- Multi-scale descriptors at scales 1, 1/√2 and 1/2, combined with the same generalised mean. I extract scales 1 and 1/√2 only, to keep feature extraction on a CPU within half an hour.
- α-query expansion: average the query with its top-n neighbours weighted by (q·x)^α. Implemented in `rerank/qe.py`.
- In their fine-tuned VGG example a single learned p converged to 2.92. I fix p = 3 and do not fine-tune the backbone.

**Selective Convolutional Descriptor Aggregation (SCDA)**, Wei et al., TIP 2017. [arXiv:1604.04994](https://arxiv.org/abs/1604.04994)
- Unsupervised object localisation: sum the last conv map over channels, keep cells above the mean, keep the largest connected component.
- Pool the kept cells with average and max pooling, then concatenate.
- On CUB-200-2011 with off-the-shelf VGG-16, top-1 retrieval is 59.72% for the 1,024-d descriptor, 60.65% with flipping, and 62.29% after SVD and whitening.
- Their protocol is not the zero-shot one: all 200 classes, with each test image queried against the training images. So the numbers are not comparable with my Table 1.
- I use the SCDA mask for two things: as a descriptor (Table 1), and as a free object box that the engine falls back to when the detector finds nothing.

**Revisiting Oxford and Paris**, Radenović et al., CVPR 2018. [arXiv:1803.11285](https://arxiv.org/abs/1803.11285)
- Re-annotated landmark benchmarks with Easy, Medium and Hard protocols, plus a 1M distractor set (R1M), because the old benchmarks were saturated.
- I did not use them: the task here is "find this kind of object", not landmarks. But their point stands: report the protocol exactly, and measure with distractors.

## Local features and spatial verification

**Large-Scale Image Retrieval with Attentive Deep Local Features (DELF)**, Noh et al., ICCV 2017. [arXiv:1612.06321](https://arxiv.org/abs/1612.06321)
- Dense CNN local features with a learned attention score for keypoint selection. Retrieval is followed by geometric verification with RANSAC, and images are re-ranked by inlier count.

**Unifying Deep Local and Global Features (DELG)**, Cao, Araujo, Sim, ECCV 2020. [arXiv:2001.05027](https://arxiv.org/abs/2001.05027)
- One network with a GeM global head and an attentive local head, trained with image-level labels only.
- The pipeline: global search for candidates, then local-feature matching plus RANSAC to re-rank the top of the list.
- My version keeps the pipeline and swaps the learned local features for RootSIFT, because I have no landmark training data. RANSAC (affine or homography, normalised DLT, adaptive iteration count) is my own code in `rerank/geometric.py`, tested against known transforms.

## Re-ranking

**Re-ranking Person Re-identification with k-reciprocal Encoding**, Zhong et al., CVPR 2017. [arXiv:1701.08398](https://arxiv.org/abs/1701.08398)
- Two images are k-reciprocal neighbours when each is in the other's top-k. Neighbourhoods are encoded as sparse vectors and compared with Jaccard distance, mixed with the original distance.
- Defaults: k1 = 20, k2 = 6, λ = 0.3. Table 3 reports both these values and values tuned on my validation classes.
- It needs the gallery-to-gallery neighbour graph, so it fits offline batch evaluation better than an online query. The engine does not use it at query time.

## Nearest-neighbour search

**Billion-scale similarity search with GPUs (Faiss)**, Johnson, Douze, Jégou, 2017. [arXiv:1702.08734](https://arxiv.org/abs/1702.08734)
- IVF-ADC: a coarse k-means quantiser (inverted lists), product quantisation of the residuals, and asymmetric distance computation with per-query lookup tables.
- `index/ivf.py` is this design for inner-product search: residual PQ codes, an inner-product lookup table per probed list, and an optional exact re-ranking of the best candidates.

**The Faiss library**, Douze et al., 2024. [arXiv:2401.08281](https://arxiv.org/abs/2401.08281)
- A survey of the design space: flat, IVF, PQ and graph indexes, and how to choose by memory, accuracy and speed.
- I used its framing for Table 4: each index is a point in (recall, latency, bytes per vector, build time), and there is no single winner.
- Number of inverted lists: with exhaustive coarse quantisation the search cost K + P·N/K is minimised at K = √(P·N), hence the usual K ∝ √N. Their measured optimum is K/√N ≈ 15–20 for 1M–50M vectors. At 20k vectors the coarse step is cheap either way, and I use 4√N.

**Hierarchical Navigable Small World graphs (HNSW)**, Malkov & Yashunin, TPAMI 2018. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
- A multi-layer proximity graph with logarithmic search complexity. Each element gets a random top layer with normalisation mL = 1/ln M. The bottom layer allows Mmax0 = 2M links.
- The neighbour-selection heuristic (Algorithm 4) keeps a candidate only if it is closer to the new element than to any already selected neighbour. It matters for clustered data, which image embeddings are.
- `index/hnsw.py` implements Algorithms 1, 2 and 4, in pure NumPy and Python. It is much slower to build than hnswlib, but the search behaviour (recall vs ef) is the paper's.

**Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)**, Guo et al., ICML 2020. [arXiv:1908.10396](https://arxiv.org/abs/1908.10396)
- For maximum inner product search, quantisation error parallel to the data point matters more than orthogonal error. ScaNN weights the loss accordingly.
- Not implemented. My PQ minimises plain reconstruction error. It is the obvious upgrade if IVF-PQ recall is the bottleneck.

## Metric learning

**Proxy Anchor Loss for Deep Metric Learning**, Kim et al., CVPR 2020. [arXiv:2003.13911](https://arxiv.org/abs/2003.13911)
- One proxy per class. Each proxy acts as an anchor and pulls all its positives and pushes all negatives in the batch, with a log-sum-exp over data points. Defaults: α = 32, δ = 0.1, proxies trained with a 100× larger learning rate.
- CUB split: the first 100 classes (5,864 images) for training and the other 100 (5,924) for testing. I use the same split, with classes 80–99 held out for validation.
- With an end-to-end fine-tuned BN-Inception, R@1 is 61.7 at 64-d and 68.4 at 512-d. My head trains on frozen ResNet-50 features, so it should land well below that.

**A Metric Learning Reality Check**, Musgrave, Belongie, Lim, ECCV 2020. [arXiv:2003.08505](https://arxiv.org/abs/2003.08505)
- Many reported gains in metric learning came from unfair comparisons: tuning on the test set, different backbones and embedding sizes, and weak baselines.
- Proposes MAP@R, which rewards ranking all R relevant items well, not just the first one.
- With a fair protocol on CUB, the ImageNet-pretrained BN-Inception (512-d) gets P@1 51.05 and MAP@R 14.21. The best trained losses reach about 67–68 P@1 and 26–27 MAP@R; normalised softmax gets 65.65 and 25.25.
- My experiments follow its rules: a validation split carved out of the training classes, every choice made on validation, the test classes evaluated once, and MAP@R reported next to Recall@K.

**Classification is a Strong Baseline for Deep Metric Learning (NormSoftmax)**, Zhai & Wu, BMVC 2019. [arXiv:1811.12649](https://arxiv.org/abs/1811.12649)
- A normalised softmax (cosine logits with temperature T = 0.05) plus layer normalisation without affine parameters is as good as pair-based losses, and simpler.
- Implemented as the second head in `features/head.py`.

**Multi-Similarity Loss**, Wang et al., CVPR 2019. [arXiv:1904.06627](https://arxiv.org/abs/1904.06627)
- Weights pairs by self-similarity and relative similarity, with hard pair mining. Defaults: α = 2, β = 50, λ = 1.
- Read, not implemented. The Reality Check paper shows it on par with the two losses I did implement, and the proxy losses need no miner.

## What a modern Lens would add

**Learning Transferable Visual Models From Natural Language Supervision (CLIP)**, Radford et al., 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Contrastive training on 400M image–text pairs gives an embedding that transfers zero-shot and supports text queries in the same space.
- Out of scope here, because the point of this repo is to build the retrieval stack from ImageNet features up. Swapping the embedder for a CLIP image encoder is a one-file change (`export.py`), and the rest of the engine would not notice.
