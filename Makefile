WEIGHTS  ?= weights/resnet50_imagenet.pt
EMBEDDER ?= artifacts/embedder.onnx
INDEX    ?= index/demo
DETECTOR ?= ../realtime-object-detection/models/rtdet_mbv3_320.onnx

.PHONY: install data weights features experiments embedder index latency serve test lint format docker

install:      ## dev install with the training extras
	pip install -e ".[train,dev]"

data:         ## CUB-200-2011 + Caltech-101 into ./data
	./scripts/fetch_data.sh

weights:      ## ImageNet ResNet-50 into ./weights
	python scripts/fetch_weights.py

features:     ## every descriptor of every image, cached in ./features (about 45 min on 4 CPU cores)
	python experiments/extract_features.py

experiments:  ## the README tables, in dependency order (results/*.md)
	python experiments/descriptors.py
	python experiments/learned_head.py
	python experiments/reranking.py
	python experiments/ann_benchmark.py
	python experiments/instance_retrieval.py
	python experiments/near_duplicates.py
	python experiments/query_localization.py

embedder:     ## export the embedding chosen on the validation classes to ONNX
	python experiments/export_final.py --out $(EMBEDDER)

index:        ## demo index over CUB + Caltech-101
	vsearch build --embedder $(EMBEDDER) --gallery cub=data/CUB_200_2011 \
		--gallery caltech101=data/101_ObjectCategories --index ivf_flat --out $(INDEX)

latency:      ## end-to-end query latency on the demo index (results/latency.md)
	python experiments/latency.py --index $(INDEX) --detector $(DETECTOR)

serve:
	vsearch serve --index $(INDEX) --detector $(DETECTOR)

test:
	pytest -q

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

docker:
	docker build -t vsearch .
