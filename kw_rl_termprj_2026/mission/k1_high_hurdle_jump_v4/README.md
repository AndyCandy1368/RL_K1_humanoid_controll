# K1 Jump PPO V4 — landing to walking
V3 actor warm-start, same 86/101 observation and 23 actions. Critic and optimizer fresh. Same pre-landing logic and collision/low termination. New post-landing foot height, excessive swing duration, foot lane and velocity shaping. Both individual feet must touch; original V3 recovery gate is a milestone, not a reset. New success requires 3 continuous seconds of stable supported forward walking, at least 1.5m net travel and 4 alternating single-foot touchdowns after a real swing and forward foot placement. Standing, held leg, and repeated same-foot contacts cannot complete the task. The separate training tile is lengthened to 12m and episode to 10s; hurdle relative spawn geometry is preserved. Recovery shaping is reduced after the old gate and a post-gate time penalty discourages camping. No teacher policy tracking or official mission change. Initial reward values and gait thresholds are experimental. CPU synthetic tests only; GPU runtime not tested here.

Run from mission after source activate.sh:
```
python k1_high_hurdle_jump_v4/self_test.py
python -u k1_high_hurdle_jump_v4/train_jump.py --checkpoint logs/rsl_rl/k1_high_hurdle_jump_v3/2026-12-06_20-45-51/model_1499.pt --height 0.35 --num-envs 1024 --iterations 1500 --seed 7 --lr 0.0001
```
TensorBoard: logs/rsl_rl/k1_high_hurdle_jump_v4. Viewer: Cyclo-Velocity-Loco-HighJumpV4-K1-Rev1-v0. New metrics: both_touch_rate, walk_ready_rate, mean_walk_hold_s, mean_walk_distance, mean_alternations, mean_post_foot_height. The old success rate and V4 success rate are not directly comparable.
