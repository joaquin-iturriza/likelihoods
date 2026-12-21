#!/bin/bash
#SBATCH --job-name=prep_s40_ft
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# CPU prep for config/smscan_ft/SUSY-2019-09_Offshell_WinoBinoPlus_s40_ft.yaml: export the 40/10/50
# offshell wino/bino(+) + WW retrain to ONNX (generation record rebuilt from the published V1_20261009
# file, same generated data), check --points-like reproduces the published fine-tune set exactly,
# then build the s40 fine-tune set.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -euo pipefail
RUN=runs/ww_retrain/winobino_plus_tchiwzoff_s40
GEN=$RUN/generation_record_from_V1_20261009.json
SCAN=data/2106.01676-winobino-plus-TChiWZoff-smscan.npy
python tools/generation_record_from_onnx.py models_onnx/olll/ATLAS-SUSY-2019-09_Offshell_V1_20261009_WWdata_WinoBinoPlus.onnx $GEN
python export_onnx_from_run.py $RUN --generation $GEN --label Offshell-WinoBino-plus-WWdata \
  --filtering "R. Maselek's offshell wino/bino(+) scan (2106.01676-offshell-winobino-plus-fluct20_-300k) split 40/10/50 with every held-out row in test, plus W. Waltenberger's TChiWZoff points (101 mass points x 11 signal scalings from zero signal; rows with max |delta nLL| > 1000 dropped; whole mass points held out, 15 for validation and 15 for test), oversampled to 10% of the training block (tools/build_retrain_dataset.py --old-split 0.4 0.1 0.5 --test-all-old)"
python tools/build_finetune_dataset.py --old 2106.01676-winobino-plus-tchiwzoff-retrain --new $SCAN \
  --out zz_check_pointslike --old-frac 0.2 --points-like 2106.01676-winobino-plus-tchiwzoff-retrain
python - <<'P'
import numpy as np
for s in ["", "_val", "_test"]:
    a = np.load(f"data/zz_check_pointslike{s}.npy"); b = np.load(f"data/2106.01676-winobino-plus-TChiWZoff-smscan-ft{s}.npy")
    assert a.shape == b.shape and np.array_equal(a, b), f"--points-like does not reproduce the published set ({s or 'train'})"
print("--points-like reproduces the published fine-tune set exactly")
P
rm -f data/zz_check_pointslike.npy data/zz_check_pointslike_val.npy data/zz_check_pointslike_test.npy
python tools/build_finetune_dataset.py --old 2106.01676-winobino-plus-tchiwzoff-retrain-s40 --new $SCAN \
  --out 2106.01676-winobino-plus-s40-TChiWZoff-smscan-ft --old-frac 0.2 --points-like 2106.01676-winobino-plus-tchiwzoff-retrain
python - <<'P'
import numpy as np
a = np.load("data/2106.01676-winobino-plus-s40-TChiWZoff-smscan-ft_test.npy"); b = np.load("data/2106.01676-winobino-plus-TChiWZoff-smscan-ft_test.npy")
print("scan test points identical to the published fine-tune:", np.array_equal(a, b))
P
