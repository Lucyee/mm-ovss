#!/usr/bin/env bash
set -euo pipefail

MODE="rgbt"
CONFIG="configs/rgbx_tbf.yaml"
CHECKPOINT="outputs/tbf_fmb_rgbt_qwen/model_0014999.pth"
DATA_ROOT="/data/LuxiLi"
NUM_GPUS="1"
OUTPUT_ROOT=""
DATASET_FILTER=""
SUMMARY_FILE=""
WRITE_SUMMARY="1"
VIS_SAMPLES="0"
VIS_DIR=""
GATE_STATS="False"
GATE_STATS_DIR=""
EXTRA_OPTS=()

usage() {
  cat <<'EOF'
Usage:
  bash scripts/eval_rgbt_datasets.sh [options] [-- extra detectron2 opts...]

Options:
  --mode rgb|rgbt|both     Evaluation mode. rgbt uses RGB+X/TBF; rgb uses RGB-only. Default: rgbt
  --checkpoint PATH        Model checkpoint. Default: outputs/tbf_fmb_rgbt_qwen/model_0014999.pth
  --config PATH            Config file. Default: configs/rgbx_tbf.yaml
  --data-root PATH         DETECTRON2_DATASETS root. Default: /data/LuxiLi
  --output-root PATH       Output root. Default: outputs/eval_14999_<mode>
  --summary-file PATH      Summary path. Default: <output-root>/summary.txt
  --summary-xlsx PATH      Deprecated alias for --summary-file
  --no-summary             Do not write summary file after evaluation
  --num-gpus N             Number of GPUs for each eval run. Default: 1
  --datasets LIST          Comma-separated dataset names. Default: all RGB-T eval datasets
  --vis-samples N          Save visualizations for the first N samples per dataset. Default: 0
  --vis-dir PATH           Visualization directory. Default: <dataset output>/inference/visualizations
  --gate-stats             Write q/u/g gate statistics for RGB-T evaluation
  --gate-stats-dir PATH    Gate stats directory. Default: <dataset output>/inference
  -h, --help               Show this help

Default dataset list:
  fmb_test_sem_seg
  mfnet_test_sem_seg, mfnet_test_day_sem_seg, mfnet_test_night_sem_seg
  freiburg_thermal_test_sem_seg, freiburg_thermal_day_sem_seg, freiburg_thermal_night_sem_seg
  kp_test_sem_seg, kp_test_day_sem_seg, kp_test_night_sem_seg
  mcubes_test_sem_seg

Examples:
  bash scripts/eval_rgbt_datasets.sh --mode rgbt
  bash scripts/eval_rgbt_datasets.sh --mode rgb
  bash scripts/eval_rgbt_datasets.sh --mode both --summary-file outputs/eval_14999_summary.txt
  CUDA_VISIBLE_DEVICES=2 bash scripts/eval_rgbt_datasets.sh --mode rgbt --checkpoint outputs/tbf_fmb_rgbt_qwen/model_0014999.pth
  bash scripts/eval_rgbt_datasets.sh --mode rgb --datasets mfnet_test_sem_seg --vis-samples 5
  bash scripts/eval_rgbt_datasets.sh --mode rgbt --datasets fmb_test_sem_seg --gate-stats
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --summary-file)
      SUMMARY_FILE="$2"
      shift 2
      ;;
    --summary-xlsx)
      SUMMARY_FILE="$2"
      shift 2
      ;;
    --no-summary)
      WRITE_SUMMARY="0"
      shift
      ;;
    --num-gpus)
      NUM_GPUS="$2"
      shift 2
      ;;
    --datasets)
      DATASET_FILTER="$2"
      shift 2
      ;;
    --vis-samples)
      VIS_SAMPLES="$2"
      shift 2
      ;;
    --vis-dir)
      VIS_DIR="$2"
      shift 2
      ;;
    --gate-stats)
      GATE_STATS="True"
      shift
      ;;
    --gate-stats-dir)
      GATE_STATS_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_OPTS=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

mode_settings() {
  case "$1" in
  rgbt)
    TBF_ENABLED="True"
    INPUT_MODALITY="rgb_thermal"
    ;;
  rgb)
    TBF_ENABLED="False"
    INPUT_MODALITY="rgb"
    ;;
  *)
    echo "--mode must be rgb, rgbt, or both, got: $1" >&2
    exit 2
    ;;
  esac
}

DEFAULT_SPECS=(
  "fmb_test_sem_seg|datasets/FMB.json"
  "mfnet_test_sem_seg|datasets/MFNet.json"
  "mfnet_test_day_sem_seg|datasets/MFNet.json"
  "mfnet_test_night_sem_seg|datasets/MFNet.json"
  "freiburg_thermal_test_sem_seg|datasets/FT.json"
  "freiburg_thermal_day_sem_seg|datasets/FT.json"
  "freiburg_thermal_night_sem_seg|datasets/FT.json"
  "kp_test_sem_seg|datasets/KP.json"
  "kp_test_day_sem_seg|datasets/KP.json"
  "kp_test_night_sem_seg|datasets/KP.json"
  "mcubes_test_sem_seg|datasets/MCubeS.json"
)

contains_dataset() {
  local needle="$1"
  local csv=",$2,"
  [[ "$csv" == *",$needle,"* ]]
}

SPECS=()
if [[ -z "$DATASET_FILTER" ]]; then
  SPECS=("${DEFAULT_SPECS[@]}")
else
  for spec in "${DEFAULT_SPECS[@]}"; do
    dataset_name="${spec%%|*}"
    if contains_dataset "$dataset_name" "$DATASET_FILTER"; then
      SPECS+=("$spec")
    fi
  done
  if [[ ${#SPECS[@]} -eq 0 ]]; then
    echo "No datasets matched --datasets '$DATASET_FILTER'" >&2
    exit 2
  fi
fi

export DETECTRON2_DATASETS="$DATA_ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

if [[ "$MODE" == "both" ]]; then
  MODES=("rgb" "rgbt")
else
  MODES=("$MODE")
fi

SUMMARY_ROOTS=()
for current_mode in "${MODES[@]}"; do
  mode_settings "$current_mode"
  if [[ -z "$OUTPUT_ROOT" ]]; then
    current_output_root="outputs/eval_14999_${current_mode}"
  elif [[ "$MODE" == "both" ]]; then
    current_output_root="${OUTPUT_ROOT}/${current_mode}"
  else
    current_output_root="$OUTPUT_ROOT"
  fi
  SUMMARY_ROOTS+=("$current_output_root")

  for spec in "${SPECS[@]}"; do
    dataset_name="${spec%%|*}"
    class_json="${spec##*|}"
    out_dir="${current_output_root}/${dataset_name}"
    vis_dir="$VIS_DIR"
    if [[ -z "$vis_dir" ]]; then
      vis_dir="${out_dir}/inference/visualizations"
    fi
    gate_stats_dir="$GATE_STATS_DIR"
    if [[ -z "$gate_stats_dir" ]]; then
      gate_stats_dir="${out_dir}/inference"
    fi
    effective_gate_stats="$GATE_STATS"
    if [[ "$current_mode" != "rgbt" ]]; then
      effective_gate_stats="False"
    fi

    echo "==> Evaluating ${dataset_name} (${current_mode}), classes=${class_json}, output=${out_dir}"
    python train_net.py \
      --eval-only \
      --num-gpus "$NUM_GPUS" \
      --config-file "$CONFIG" \
      MODEL.WEIGHTS "$CHECKPOINT" \
      MODEL.TBF_ENABLED "$TBF_ENABLED" \
      INPUT.MODALITY "$INPUT_MODALITY" \
      DATASETS.TEST "('${dataset_name}',)" \
      MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON "$class_json" \
      MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON "$class_json" \
      OUTPUT_DIR "$out_dir" \
      TEST.MAX_SAMPLES 0 \
      TEST.VIS_SAMPLES "$VIS_SAMPLES" \
      TEST.VIS_DIR "$vis_dir" \
      TEST.GATE_STATS "$effective_gate_stats" \
      TEST.GATE_STATS_DIR "$gate_stats_dir" \
      "${EXTRA_OPTS[@]}"
  done
done

if [[ "$WRITE_SUMMARY" == "1" ]]; then
  if [[ -z "$SUMMARY_FILE" ]]; then
    if [[ "$MODE" == "both" ]]; then
      SUMMARY_FILE="${OUTPUT_ROOT:-outputs/eval_14999_both}/summary.txt"
    else
      SUMMARY_FILE="${SUMMARY_ROOTS[0]}/summary.txt"
    fi
  fi
  echo "==> Writing summary: ${SUMMARY_FILE}"
  python scripts/summarize_rgbt_eval.py --output-roots "${SUMMARY_ROOTS[@]}" --output "$SUMMARY_FILE"
fi
