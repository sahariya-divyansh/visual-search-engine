#!/usr/bin/env bash
# Download CUB-200-2011 (fine-grained birds, with boxes) and Caltech-101 into ./data.
# Both archives are the copies hosted by fast.ai; the contents are the original releases.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

if [ ! -d data/CUB_200_2011 ]; then
  echo "downloading CUB-200-2011 (~1.1 GB)"
  curl -L --fail https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz | tar -xz -C data
fi

if [ ! -d data/101_ObjectCategories ]; then
  echo "downloading Caltech-101 (~130 MB)"
  curl -L --fail https://s3.amazonaws.com/fast-ai-imageclas/caltech_101.tgz | tar -xz -C data
fi
echo "data ready in ./data"
