# Shared setup for the per-dataset test scripts.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
: "${DATA_ROOT:?Set DATA_ROOT to the dataset root}"
: "${LOAD_MODEL:?Set LOAD_MODEL to a .pth checkpoint}"

source "$ROOT/scripts/decoder_args.sh"

SPLIT=${SPLIT:-test}
case "$SPLIT" in
  halftrain|halfval)
    IMG_SPLIT=train
    ;;
  *)
    IMG_SPLIT="$SPLIT"
    ;;
esac

if [[ "${FUSE:-0}" == "1" ]]; then
  set -- --fuse "$@"
fi
