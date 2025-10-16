#!/usr/bin/env python3
"""
ImageNet-1k cats/dogs subset downloader — slim version
- Per-shard temp download → scan with PyArrow → write JPEG bytes
- Keeps resume via SHARD_STATE.json and per-class quotas
- No debug/streaming/PIL paths; minimal logging
"""

import argparse
import json
import os
import os.path as osp
import shutil
import tempfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple, List

# Helpful HF defaults
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_HTTP_TIMEOUT", "60")

from huggingface_hub import list_repo_files, hf_hub_download
from tqdm import tqdm
import pyarrow.parquet as pq

REPO_ID = "ILSVRC/imagenet-1k"
STATE_FILE = "SHARD_STATE.json"

# ---- 20 WNIDs (small/big cats & dogs) ----
S_CATS = ['n02124075','n02123394','n02123159','n02123597','n02123045']
B_CATS = ['n02128925','n02129604','n02128385','n02128757','n02129165']
S_DOGS = ['n02086910','n02086646','n02086079','n02085936','n02087046']
B_DOGS = ['n02105641','n02106382','n02106550','n02105505','n02106662']
TARGET_WNIDS = set(S_CATS + B_CATS + S_DOGS + B_DOGS)

# ----- imagenet int label -> wnid mapping -----
IMAGENET_CLASS_INDEX_URL = (
    "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json"
)
_LABEL_TO_WNID: Optional[Dict[int, str]] = None

def _ensure_label_to_wnid(cache_dir: Path) -> None:
    """Ensure we have int_label -> 'nXXXXXXXX' mapping in _LABEL_TO_WNID (cached under --out)."""
    global _LABEL_TO_WNID
    if _LABEL_TO_WNID is not None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / "imagenet_class_index.json"
    if not fp.exists():
        with urllib.request.urlopen(IMAGENET_CLASS_INDEX_URL, timeout=30) as r:
            fp.write_bytes(r.read())
    idx = json.loads(fp.read_text())
    mapping = {int(k): v[0] for k, v in idx.items()}
    _LABEL_TO_WNID = mapping

# ---------------- utils ----------------
def _parquet_shards(repo_id: str, split: str) -> List[str]:
    files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    shards = []
    for f in files:
        if not f.endswith(".parquet"):
            continue
        base = osp.basename(f)
        parent = osp.basename(osp.dirname(f))
        if parent == split or base.startswith(f"{split}-"):
            shards.append(f)
    shards.sort()
    return shards

def _write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)

def _load_state(out_root: Path) -> dict:
    sf = out_root / STATE_FILE
    if sf.exists():
        try:
            return json.loads(sf.read_text())
        except Exception:
            pass
    return {"train": {"processed": [], "last_index": -1},
            "validation": {"processed": [], "last_index": -1}}

def _save_state(out_root: Path, state: dict) -> None:
    (out_root / STATE_FILE).write_text(json.dumps(state, indent=2))

def _all_quotas_met(counts: Dict[str, int], quota: int) -> bool:
    return all(counts[w] >= quota for w in TARGET_WNIDS)

# -------- per-shard processing (fast path only) --------
def _process_one_shard(
    repo_id: str,
    shard_path: str,
    split: str,
    out_root: Path,
    per_class_quota: int,
    counts: Dict[str, int],
    io_workers: int = 12,
) -> Tuple[bool, int]:
    """
    Download ONE shard to a temp dir, read with PyArrow, write raw JPEG bytes.
    Tries schemas in order: [bytes,label] → [image.bytes,label] → [image,label].
    Returns: (need_more, kept_count)
    """
    tmp_dir = tempfile.mkdtemp(prefix="hf_shard_")
    kept = 0
    try:
        local_fp = hf_hub_download(
            repo_id=repo_id,
            filename=shard_path,
            repo_type="dataset",
            local_dir=tmp_dir,
            cache_dir=tmp_dir,
        )
        pf = pq.ParquetFile(local_fp)
        with ThreadPoolExecutor(max_workers=io_workers) as ex:
            futures = []
            for rg in range(pf.num_row_groups):
                if _all_quotas_met(counts, per_class_quota):
                    break
                # Try flat [bytes,label]
                try:
                    table = pf.read_row_group(rg, columns=["bytes", "label"])
                    labels = table.column("label").to_pylist()
                    blobs  = table.column("bytes").to_pylist()
                except Exception:
                    # Try nested [image.bytes,label]
                    try:
                        table = pf.read_row_group(rg, columns=["image.bytes", "label"])
                        labels = table.column("label").to_pylist()
                        blobs  = table.column("image.bytes").to_pylist()
                    except Exception:
                        # Fallback: [image,label] and extract struct['bytes']
                        table = pf.read_row_group(rg, columns=["image", "label"])
                        labels = table.column("label").to_pylist()
                        image_col = table.column("image")
                        blobs = []
                        for i in range(table.num_rows):
                            val = image_col[i].as_py()
                            blobs.append(val.get("bytes") if isinstance(val, dict) else None)

                for label, blob in zip(labels, blobs):
                    if not blob:
                        continue
                    wnid = _LABEL_TO_WNID.get(label)
                    if not wnid or wnid not in TARGET_WNIDS:
                        continue
                    if counts[wnid] >= per_class_quota:
                        if _all_quotas_met(counts, per_class_quota):
                            break
                        continue
                    fname = f"{wnid}_{counts[wnid]:06d}.jpg"
                    dst = out_root / split / wnid / fname
                    futures.append(ex.submit(_write_bytes, dst, blob))
                    counts[wnid] += 1
                    kept += 1
                    if _all_quotas_met(counts, per_class_quota):
                        break
            # Ensure all writes complete
            for f in futures:
                f.result()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    need_more = not _all_quotas_met(counts, per_class_quota)
    return need_more, kept

def _process_split(
    repo_id: str,
    split: str,
    out_root: Path,
    per_class_quota: int,
    max_shards: Optional[int],
    min_free_gb: float,
    start_index: int,
    resume: bool,
    state: dict,
    io_workers: int = 12,
) -> Dict[str, int]:
    from shutil import disk_usage
    counts = defaultdict(int)
    shards = _parquet_shards(repo_id, split)
    if not shards:
        raise RuntimeError(f"No parquet shards found for split='{split}' in repo {repo_id}")

    split_state = state.get(split, {"processed": [], "last_index": -1})
    processed_set = set(split_state.get("processed", [])) if resume else set()
    auto_start = (split_state.get("last_index", -1) + 1) if resume else 0
    i0 = max(start_index, auto_start)
    print(f"[{split}] start @ {i0}/{len(shards)} -> {shards[i0]}")

    scanned = 0
    for i in tqdm(range(i0, len(shards)), desc=f"{split}: shards"):
        shard = shards[i]

        if resume and shard in processed_set:
            split_state["last_index"] = i
            continue

        free_gb = disk_usage('.').free / (1024**3)
        if free_gb < min_free_gb:
            print(f"[{split}] Low disk space ({free_gb:.2f} GB free). Stopping.")
            break

        need_more, kept = _process_one_shard(
            repo_id, shard, split, out_root, per_class_quota, counts, io_workers=io_workers
        )

        print(f"[{split}] {shard}: kept {kept} | totals: "
              f"{ {k: counts[k] for k in sorted(TARGET_WNIDS)} }")

        split_state.setdefault("processed", []).append(shard)
        split_state["last_index"] = i
        state[split] = split_state
        _save_state(out_root, state)

        scanned += 1
        if not need_more:
            print(f"[{split}] Per-class quotas met. Early stop at shard #{i}.")
            break
        if max_shards is not None and scanned >= max_shards:
            print(f"[{split}] Reached max_shards={max_shards}. Stopping.")
            break

    return dict(counts)

# ---------------- CLI / main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/imagenet_catdog_hf",
                    help="Output dataset root")
    ap.add_argument("--train-per-class", type=int, default=100,
                    help="Target images per class for TRAIN (early stop)")
    ap.add_argument("--val-per-class", type=int, default=50,
                    help="Target images per class for VAL (early stop)")
    ap.add_argument("--use-official-val", action="store_true",
                    help="Also scan 'validation' shards")
    ap.add_argument("--hf-token", type=str, default=None,
                    help="HF access token (else rely on cached login / HF_TOKEN env)")
    ap.add_argument("--max-shards-train", type=int, default=50,
                    help="Max shards to scan for train (<=0 for unlimited)")
    ap.add_argument("--max-shards-val", type=int, default=20,
                    help="Max shards to scan for val (<=0 for unlimited)")
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                    help="Stop early if free disk space falls below this many GB")

    # resume / start-index controls
    ap.add_argument("--resume", action="store_true", default=True,
                    help="Resume from SHARD_STATE.json (default: on)")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="Disable resume for this run")
    ap.add_argument("--start-index-train", type=int, default=0,
                    help="0-based shard index to start from for TRAIN")
    ap.add_argument("--start-index-val", type=int, default=0,
                    help="0-based shard index to start from for VAL")

    ap.add_argument("--io-workers", type=int, default=12,
                    help="Writer thread pool size (default: 12)")

    args = ap.parse_args()

    if args.hf_token and "HF_TOKEN" not in os.environ:
        os.environ["HF_TOKEN"] = args.hf_token

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = _load_state(out)

    # ensure int label -> wnid mapping is available (cached under --out)
    _ensure_label_to_wnid(out)

    meta = {"source": REPO_ID, "target_wnids": sorted(TARGET_WNIDS), "counts": {}}

    print("Processing train split...")
    c_train = _process_split(
        REPO_ID, "train", out, args.train_per_class,
        max_shards=None if args.max_shards_train <= 0 else args.max_shards_train,
        min_free_gb=args.min_free_gb,
        start_index=args.start_index_train,
        resume=args.resume,
        state=state,
        io_workers=args.io_workers,
    )
    print("Train counts:", c_train)
    meta["counts"]["train"] = c_train

    c_val = {}
    if args.use_official_val:
        print("Processing validation split...")
        c_val = _process_split(
            REPO_ID, "validation", out, args.val_per_class,
            max_shards=None if args.max_shards_val <= 0 else args.max_shards_val,
            min_free_gb=args.min_free_gb,
            start_index=args.start_index_val,
            resume=args.resume,
            state=state,
            io_workers=args.io_workers,
        )
        print("Val counts:", c_val)
        meta["counts"]["val"] = c_val

    with open(out / "DATASET_META.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Done. Wrote", out / "DATASET_META.json")

if __name__ == "__main__":
    main()
