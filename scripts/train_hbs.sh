#!/usr/bin/env bash
set -euo pipefail
ARCH="${1:-fe_cs_ps}"   # fe | fe_cs | fe_cs_ps
SAMPLING="${2:-L3}"     # L0 | L1 | L2 | L3
DATA_ROOT="${3:-data}"
EPOCHS="${4:-10}"
python -m src.train --arch "$ARCH" --sampling "$SAMPLING" --data-root "$DATA_ROOT" --epochs "$EPOCHS"
