# Serving image: onnxruntime + OpenCV + FastAPI, no PyTorch.
# Build the index on a dev machine (`make embedder index`), then mount it with the images:
#   docker run -p 8000:8000 -v $PWD/index:/app/index -v $PWD/data:/data vsearch
# (--root points the server at the mounted images instead of the path recorded at build time.)
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

EXPOSE 8000
ENTRYPOINT ["vsearch"]
CMD ["serve", "--index", "index/demo", "--host", "0.0.0.0", "--root", "/data"]
