#!/bin/bash
#SBATCH --job-name=post_s40_ft
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# CPU follow-up (args: TAG REPLAY FTSET, default the 20% s40_ft) of config/smscan_ft/SUSY-2019-09_Offshell_WinoBinoPlus_s40_ft.yaml: the fine-tune's OLLL file
# (base = the 40/10/50 retrain's export), small-delta bias of base and fine-tune on the held-out scan points
# and on the base's full test block, and the delta-plot predictions on that test block.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -euo pipefail
BASE=runs/ww_retrain/winobino_plus_tchiwzoff_s40/models/model_with_metadata.onnx
TAG=${1:-s40_ft}; REPLAY=${2:-20%}; FTSET=${3:-2106.01676-winobino-plus-s40-TChiWZoff-smscan-ft}
FT_RUN=runs/smscan_ft/SUSY-2019-09_Offshell_WinoBinoPlus_$TAG
OUT=scratch/zz_paper_s40; mkdir -p $OUT
FT=$OUT/ATLAS-SUSY-2019-09_Offshell_WWdata_WinoBinoPlus_$TAG.onnx
SCANTEST=data/${FTSET}_test.npy
cp $BASE $OUT/ATLAS-SUSY-2019-09_Offshell_WWdata_WinoBinoPlus_s40.onnx
python tools/olll_finetune_publish.py $FT_RUN $BASE $FT --label Offshell-WinoBino-plus-WWdata-TChiWZoffScan \
  --filtering "W. Waltenberger TChiWZoff simplified-model scan of 2026-11-06 (656 mass points, up to 11 signal strengths each from zero signal; SR = background + signal, CRs at the observed counts; rows with max |delta nLL| > 1000 dropped) plus a $REPLAY replay of the base model training and validation blocks (2106.01676-winobino-plus-tchiwzoff-retrain-s40); whole mass points held out, 15% for validation and 15% for test, the same points as V1_20261106 (tools/convert_sm_scan.py, tools/build_finetune_dataset.py --points-like). Fine-tuned from the 40/10/50 retrain of ATLAS-SUSY-2019-09_Offshell_V1_20261009_WWdata_WinoBinoPlus (warm start, its normalisation pinned, constant lr 2.244229e-4, 20000 steps, lowest-validation-loss checkpoint)"
echo "== held-out scan points"
python tools/small_delta_bias.py $OUT/ATLAS-SUSY-2019-09_Offshell_WWdata_WinoBinoPlus_s40.onnx $FT \
  models_onnx/olll/ATLAS-SUSY-2019-09_Offshell_V1_20261009_WWdata_WinoBinoPlus.onnx scratch/zz_paper_ft/ATLAS-SUSY-2019-09_Offshell_V1_20261106_WWdata_WinoBinoPlus.onnx --data $SCANTEST
echo "== base test block (every held-out row of the 40/10/50 split + WW test points)"
python tools/small_delta_bias.py $OUT/ATLAS-SUSY-2019-09_Offshell_WWdata_WinoBinoPlus_s40.onnx $FT \
  --data data/2106.01676-winobino-plus-tchiwzoff-retrain-s40_test.npy
python tools/validation_plots.py $OUT/ATLAS-SUSY-2019-09_Offshell_WWdata_WinoBinoPlus_s40.onnx $FT --max-events 0 \
  --out-dir $OUT/vp_$TAG --test-from $BASE $BASE
ls $OUT/vp_$TAG | grep preds
