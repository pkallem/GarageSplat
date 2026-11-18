#!/bin/sh
# Optional and experimental: prepares the pinned TRELLIS.2 MLX port in its own environment.
set -e
cd "$(dirname "$0")/.."
DIR=$(uv run python -c "from garagesplat.backends.external import checkout; print(checkout('trellis2mlx'))")
cd "$DIR"
uv sync --python 3.12
echo "Now accept the licence at huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m, run 'uv run hf auth login', and download microsoft/TRELLIS.2-4B."
