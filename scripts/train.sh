#!/usr/bin/env bash
# Keep the original dataset argument for existing commands.
set -euo pipefail
case "${1:?Usage: scripts/train.sh bee24|mot17|mot20|dancetrack|sportsmot}" in
  bee24) suffix=bee ;;
  mot17|mot20) suffix=$1 ;;
  dancetrack) suffix=dance ;;
  sportsmot) suffix=sports ;;
  *) echo "Unknown dataset: $1" >&2; exit 1 ;;
esac
shift
source "$(dirname "${BASH_SOURCE[0]}")/train_${suffix}.sh"
