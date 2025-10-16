#!/usr/bin/env bash
set -euo pipefail
CKPT="${1:-checkpoints/latest.pt}"
python -m src.evaluate --ckpt "$CKPT"
