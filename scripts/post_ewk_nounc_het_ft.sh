#!/bin/bash
#SBATCH --job-name=post_ewk_het_ft
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# CPU follow-up of config/smscan_ft/SUSY-2018-16_EWKinos_nounc_het_ft{,1204}.yaml: the OLLL files of the
# HETEROSC retrain of EWKinos NoSigUnc (V2_20261221) and of its two fine-tunes (V2_20261125, V2_20261204 WWdata),
# (arg SUF: run-name suffix, e.g. _w10 for the (1,10,1,1) fine-tunes; their files go to scratch/zz_olll_ft_het_w10),
# then small-delta accuracy of new and old models on each fine-tune's held-out scan points and on the base test block.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -euo pipefail
BASE=runs/release_v2/SUSY-2018-16_EWkinos_obs40cut_het/models/model_with_metadata.onnx
SUF=${1:-}
OUT=scratch/zz_olll_ft_het$SUF; mkdir -p $OUT
P=ATLAS-SUSY-2018-16_EWKinos
cp $BASE $OUT/${P}_V2_20261221_NoSigUnc.onnx
TAIL="plus a 10% replay of the base model training and validation blocks (1911.12606-EWKinos-1M-z4-nll400-delta200-obs40cut); whole mass points held out, 15% for validation and 15% for test (tools/convert_sm_scan.py --in-box, tools/build_finetune_dataset.py). Fine-tuned from ${P}_V2_20261221_NoSigUnc (warm start, its normalisation pinned, loss HETEROSC, constant lr 6.744178e-4, 20000 steps, lowest-validation-loss checkpoint)"
SCAN1125="W. Waltenberger TChiWZoff simplified-model scan without signal uncertainty of 2026-11-25 (358 mass points, up to 11 signal strengths each from zero signal; SR = background + signal, CRs = observed counts + signal leakage; only rows inside the base model training box kept: inputs within x_min/x_max, deltas at most y_max, 2900 of 3491)"
SCAN1204="W. Waltenberger TChiWZoff simplified-model scan without signal uncertainty of 2026-12-04 (469 mass points: the 2026-11-25 scan, its 12 extra points of 2026-11-26 redone without signal uncertainty, and 99 new; up to 11 signal strengths each from zero signal; SR = background + signal, CRs = observed counts + signal leakage; only rows inside the base model training box kept: inputs within x_min/x_max, deltas at most y_max, 3704 of 4468)"
python tools/olll_finetune_publish.py runs/smscan_ft/SUSY-2018-16_EWKinos_nounc_het_ft$SUF $BASE \
  $OUT/${P}_V2_20261125_WWdata_NoSigUnc.onnx --label EWKinos-WWdata --filtering "$SCAN1125 $TAIL"
python tools/olll_finetune_publish.py runs/smscan_ft/SUSY-2018-16_EWKinos_nounc_het_ft1204$SUF $BASE \
  $OUT/${P}_V2_20261204_WWdata_NoSigUnc.onnx --label EWKinos-WWdata --filtering "$SCAN1204 $TAIL"
old() { for f in "$@"; do [ -f "$f" ] && echo "$f"; done; return 0; }
OLDB=$(old models_onnx/olll/${P}_V1_20260910_NoSigUnc.onnx)
for s in 1125 1204; do
  set=1911.12606-EWKinos-nounc-smscan-box-ft; [ $s = 1204 ] && set=1911.12606-EWKinos-nounc-smscan1204-box-ft
  echo "== held-out points of the $s scan (new base, this fine-tune, the (1,4,1,1) one if different, old base, old fine-tune)"
  python tools/small_delta_bias.py $OUT/${P}_V2_20261221_NoSigUnc.onnx $OUT/${P}_V2_2026${s}_WWdata_NoSigUnc.onnx \
    $(old scratch/zz_olll_ft_het/${P}_V2_2026${s}_WWdata_NoSigUnc.onnx) $OLDB $(old scratch/zz_olll_ft/${P}_V1_2026${s}_WWdata_NoSigUnc.onnx models_onnx/olll/${P}_V1_2026${s}_WWdata_NoSigUnc.onnx | head -1) \
    --data data/${set}_test.npy
done
echo "== base test block (each base on its own test split; new and old use the same dataset and split)"
python tools/small_delta_bias.py $OUT/${P}_V2_20261221_NoSigUnc.onnx $OLDB
md5sum $OUT/*.onnx
