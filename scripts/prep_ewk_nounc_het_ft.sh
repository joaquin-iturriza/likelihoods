#!/bin/bash
#SBATCH --job-name=prep_ewk_het
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
# CPU prep for config/smscan_ft/SUSY-2018-16_EWKinos_nounc_het_ft{,1204}.yaml: export the HETEROSC retrain of the
# EWKinos NoSigUnc model (generation record rebuilt from the published V1_20260910_NoSigUnc, same generated data) and
# check its training bounds equal the published file's, so the in-box fine-tune sets built for that file apply as they are.
_CCORCH_ROOT="${CCORCH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}}"
source "$_CCORCH_ROOT/sites/activate.sh"
cd "$PROJECT_DIR"
set -euo pipefail
RUN=runs/release_v2/SUSY-2018-16_EWkinos_obs40cut_het
PUB=models_onnx/olll/ATLAS-SUSY-2018-16_EWKinos_V1_20260910_NoSigUnc.onnx
GEN=$RUN/generation_record_from_V1_20260910_NoSigUnc.json
python tools/generation_record_from_onnx.py $PUB $GEN
python export_onnx_from_run.py $RUN --generation $GEN --label EWKinos \
  --filtering "rows with delta nLL_obs > 40 removed from the filtered scan (filtering_applied)"
python - $PUB $RUN/models/model_with_metadata.onnx <<'P'
import json, sys, numpy as np, onnx
a, b = ({p.key: p.value for p in onnx.load(f).metadata_props} for f in sys.argv[1:])
for k in ["x_min", "x_max", "y_min", "y_max", "nLL_exp_mu0", "nLL_obs_mu0", "nLLA_exp_mu0", "nLLA_obs_mu0"]:
    assert np.allclose(json.loads(a[k]), json.loads(b[k]), rtol=0, atol=1e-6), k
print("bounds and baselines equal the published V1_20260910_NoSigUnc: the in-box fine-tune sets apply")
P
for d in 1911.12606-EWKinos-nounc-smscan-box-ft 1911.12606-EWKinos-nounc-smscan1204-box-ft; do test -f data/${d}_test.npy; done
