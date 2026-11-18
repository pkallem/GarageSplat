#!/bin/sh
# Installs everything into this folder. Model weights download on first use (about 2.5 GB).
set -e
cd "$(dirname "$0")/.."
[ "$(uname -m)" = arm64 ] || { echo "GarageSplat needs an Apple Silicon Mac."; exit 1; }
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
command -v npm >/dev/null || { echo "Install Node.js 20 or newer first: https://nodejs.org"; exit 1; }
uv sync --extra vlm --extra sf3d
(cd frontend && npm ci && npm run build)
uv run garagesplat doctor
echo "Ready. Start with: uv run garagesplat serve   then open http://127.0.0.1:8017"
