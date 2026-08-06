#!/usr/bin/env bash
set -euo pipefail

CKPT_DIR="outputs/ablation_rgb_catseg_finetune"
OUTPUT_ROOT="outputs/eval_ablation/rgb_catseg_finetune_fmb_sweep"
DATA_ROOT="/data/LuxiLi"
GPU="4"
START_ITER="4999"
END_ITER="39999"
STEP="5000"
MODE="rgb"
CONFIG="configs/rgbx_tbf.yaml"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/eval_fmb_checkpoint_sweep.sh [options]

Options:
  --checkpoint-dir PATH   Directory containing model_*.pth checkpoints.
  --output-root PATH      Output root for per-checkpoint eval logs and summary.
  --data-root PATH        DETECTRON2_DATASETS root. Default: /data/LuxiLi
  --gpu ID                CUDA_VISIBLE_DEVICES value. Default: 4
  --start ITER            First checkpoint iter. Default: 4999
  --end ITER              Last checkpoint iter. Default: 39999
  --step N                Iter step. Default: 5000
  --mode rgb|rgbt         Eval mode. Default: rgb
  --config PATH           Config file. Default: configs/rgbx_tbf.yaml
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint-dir)
      CKPT_DIR="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="$2"
      shift 2
      ;;
    --gpu)
      GPU="$2"
      shift 2
      ;;
    --start)
      START_ITER="$2"
      shift 2
      ;;
    --end)
      END_ITER="$2"
      shift 2
      ;;
    --step)
      STEP="$2"
      shift 2
      ;;
    --mode)
      MODE="$2"
      shift 2
      ;;
    --config)
      CONFIG="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

mkdir -p "$OUTPUT_ROOT"

for iter in $(seq "$START_ITER" "$STEP" "$END_ITER"); do
  ckpt=$(printf "%s/model_%07d.pth" "$CKPT_DIR" "$iter")
  name=$(printf "model_%07d" "$iter")
  if [[ ! -f "$ckpt" ]]; then
    echo "[skip] missing $ckpt"
    continue
  fi
  echo "==> evaluating $ckpt"
  CUDA_VISIBLE_DEVICES="$GPU" bash scripts/eval_rgbt_datasets.sh \
    --mode "$MODE" \
    --checkpoint "$ckpt" \
    --config "$CONFIG" \
    --data-root "$DATA_ROOT" \
    --datasets fmb_test_sem_seg \
    --output-root "$OUTPUT_ROOT/$name" \
    --num-gpus 1 \
    --no-summary
done

python - "$OUTPUT_ROOT" "$CKPT_DIR" <<'PY'
import glob
import os
import re
import sys

root = sys.argv[1]
ckpt_dir = sys.argv[2]
rows = []
for out_dir in sorted(glob.glob(os.path.join(root, "model_*"))):
    name = os.path.basename(out_dir)
    log = os.path.join(out_dir, "fmb_test_sem_seg", "log.txt")
    if not os.path.exists(log):
        rows.append((name, None))
        continue
    with open(log, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    miou = None
    for idx, line in enumerate(lines):
        if "copypaste: mIoU,fwIoU,mACC,pACC" not in line:
            continue
        for next_line in lines[idx + 1 : idx + 6]:
            match = re.search(r"copypaste:\s*([0-9.+-]+),", next_line)
            if match:
                miou = float(match.group(1))
                break
        if miou is not None:
            break
    rows.append((name, miou))

valid = [(name, miou) for name, miou in rows if miou is not None]
best = max(valid, key=lambda item: item[1]) if valid else None
summary_path = os.path.join(root, "fmb_checkpoint_sweep_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("checkpoint  mIoU\n")
    f.write("----------  ----\n")
    for name, miou in rows:
        f.write(f"{name:<10}  {'' if miou is None else f'{miou:.4f}'}\n")
    if best:
        f.write(f"\nbest_checkpoint: {os.path.join(ckpt_dir, best[0] + '.pth')}\n")
        f.write(f"best_mIoU: {best[1]:.4f}\n")

with open(summary_path, "r", encoding="utf-8") as f:
    print(f.read(), end="")
print(f"\nwrote {summary_path}")
PY
