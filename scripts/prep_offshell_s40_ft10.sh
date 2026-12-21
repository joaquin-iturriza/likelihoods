#!/bin/bash
#SBATCH --job-name=prep_s40_ft10
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# Fine-tune set of config/smscan_ft/SUSY-2019-09_Offshell_WinoBinoPlus_s40_ft10.yaml: as the s40 set with a 10% replay,
# the held-out scan mass points of the published (20% replay) build kept.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -euo pipefail
python tools/build_finetune_dataset.py --old 2106.01676-winobino-plus-tchiwzoff-retrain-s40 \
  --new data/2106.01676-winobino-plus-TChiWZoff-smscan.npy --out 2106.01676-winobino-plus-s40-TChiWZoff-smscan-ft10 \
  --old-frac 0.1 --points-like-frac 0.2 --points-like 2106.01676-winobino-plus-tchiwzoff-retrain
python - <<'P'
import numpy as np
a = np.load("data/2106.01676-winobino-plus-s40-TChiWZoff-smscan-ft10_test.npy"); b = np.load("data/2106.01676-winobino-plus-TChiWZoff-smscan-ft_test.npy")
assert np.array_equal(a, b), "held-out scan points differ from the published fine-tune"
print("scan test points identical to the published fine-tune")
P
