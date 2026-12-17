#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT="$HOME/kw_rl_termprj_2026"
if [[ -e "$ROOT" ]]; then
  echo "Existing project at $ROOT; refusing to overwrite. Use a fresh account or back up the old directory first." >&2
  exit 1
fi
git clone 'https://github.com/lab-dream/kw_rl_termprj_2026.git' "$ROOT"
git -C "$ROOT" checkout --detach '6ebcef6b1016a73b18d10a312cba8c515a702a4d'
git -C "$ROOT" submodule update --init --recursive
cp -a "$HERE/kw_rl_termprj_2026/." "$ROOT/"
echo "Source overlay installed. Follow the official environment installation README, then run bash run_final.sh from $HERE."
