#!/usr/bin/env bash
# Final configuration used in the 20-run evaluation. No source changes.
set -e
ROOT="$HOME/kw_rl_termprj_2026"
cd "$ROOT"
source activate.sh
cd "$ROOT/mission"
export V10_CHECKPOINT="$ROOT/third_party/cyclo_mjlab/logs/rsl_rl/k1_motion_prior_hurdle_v10_original/2026-12-16_17-20-43/model_4000.pt"
export V10_START_FRAME=60 V10_BLEND_SEC=0.2 WALK_RUN_BLEND_SEC=0.4
case "${RL_MODE:-final}" in
 final) SCRIPT=run_full_course_balanced_v11_blend.py ;;
 direct) SCRIPT=run_full_course_balanced_v10_direct.py ;;
 *) echo 'RL_MODE must be final or direct' >&2; exit 2 ;;
esac
exec python -u "$ROOT/mission/k1_high_hurdle_jump_v6/$SCRIPT" \
 --walking "$ROOT/third_party/cyclo_mjlab_locomotion/logs/rsl_rl/k1_velocity_stairs/2026-12-15_13-33-47_stairs_extended_20k_2048/model_13250.pt" \
 --low "$ROOT/mission/logs/rsl_rl/k1_running_hurdle_n5_natural_extended/2026-12-17_11-32-46/model_2000.pt" \
 --jump "$ROOT/mission/logs/rsl_rl/k1_high_hurdle_jump_v4/2026-12-06_21-19-17/model_1499.pt" \
 --recovery "$ROOT/mission/logs/rsl_rl/k1_high_hurdle_jump_v6/2026-12-06_22-25-56/model_100.pt" \
 --rsi "$ROOT/mission/logs/high_hurdle_recovery_v6/rsi_both_touch.pt" \
 --low-speed 2.0 --low-blend 0.5 "$@"
