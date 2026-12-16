# Shared setup for the per-dataset train scripts.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
: "${DATA_ROOT:?Set DATA_ROOT to the dataset root}"
NUM_GPUS=${NUM_GPUS:-2}
SEED=${SEED:-317}
source "$ROOT/scripts/decoder_args.sh"

EXP_ID=${EXP_ID:-${DATASET}_${ANN_NAME:-train}_${DECODER}_s${SEED}}
