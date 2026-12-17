# K1 Landing-to-Walking Recovery V6

Independent specialist. V4 jump model and model_9998 walking model are read-only.
No official mission, robot asset, actuator, collision, or referee files are edited.

Run from ~/kw_rl_termprj_2026/mission after `source activate.sh` from project root.

```
python k1_high_hurdle_jump_v6/self_test.py
python -u k1_high_hurdle_jump_v6/collect_rsi.py \
 --checkpoint logs/rsl_rl/k1_high_hurdle_jump_v4/2026-12-06_21-19-17/model_1499.pt \
 --walking ../third_party/cyclo_mjlab_locomotion/logs/rsl_rl/k1_velocity_stairs/2026-12-04_01-35-06_stairs_resume_1024/model_9998.pt \
 --num-envs 1024 --samples 2048 --seed 7
python -u k1_high_hurdle_jump_v6/train_recovery.py \
 --checkpoint ../third_party/cyclo_mjlab_locomotion/logs/rsl_rl/k1_velocity_stairs/2026-12-04_01-35-06_stairs_resume_1024/model_9998.pt \
 --rsi logs/high_hurdle_recovery_v6/rsi_both_touch.pt \
 --num-envs 1024 --iterations 1500 --seed 7 --lr 0.0001
```

Collection first runs a 16-world native 80D walking audit for three simulated seconds. It must have at least 12/16 worlds alive, forward >0.75m, lateral displacement <0.75m. This is a compatibility sanity check, not a full baseline benchmark. Then runs V4 deterministically on its actual 35cm training terrain. First eligible sample after both separate touchdown events per episode: obstacle cleared, at least one ground contact, pelvis >0.55m, within lane. Captures raw qpos (root translation relative to terrain origin), qvel, ctrl, target joint positions, encoder bias, 3-step action history, foot contact and gait clock. 90/10 randomly partitioned train/holdout. Collection preserves the V4 geometry, dynamics and domain randomization, but solver warm start and randomized friction/COM are not copied between worlds; replay is not an exact same-trajectory guarantee.

Recovery actor takes the original 80 features and adds [world vx, vy, vz, course lateral y, left/right contact]. The added input columns are initialized to zero, so the baseline actor's output is preserved. This is NOT the same 86D feature layout as the V4 jump actor. The gait clock uses the saved phase offset. Joint action scale and offset are unchanged. The state is restored after manager resets to prevent loss of previous action. The native walking actor output and reset errors are checked before PPO. New critic and optimizer; no teacher score or blend at training time. Episodes start after both-touch, not after a simulated jump. No jump reward. The 0.5s readiness milestone and strict three-second walking success gate use the same safe velocity range and failure limits; readiness is not a prerequisite for receiving dense shaping. Full success requires 3s consecutive valid motion, >=1.5m displacement and >=4 genuine alternating touchdown events (air time 0.06–0.5s and forward foot travel >=0.04m). Original fall/lane/hurdle collision limits remain. The weight settings and success thresholds are experimental; actual GPU runtime not tested by author.

```
tensorboard --logdir logs/rsl_rl/k1_high_hurdle_jump_v6 --port 6020 --reload_interval 5
CKPT=$(find logs/rsl_rl/k1_high_hurdle_jump_v6 -name 'model_*.pt' | sort -V | tail -1)
python k1_high_hurdle_jump_v6/play_recovery.py --checkpoint "$CKPT" --num-envs 4 --seed 7
```

Viewer starts at held-out landing states. `--steps 500` uses headless inference instead of viewer; prints each completed episode. It does not yet integrate V4 -> recovery -> walking in the same live run. That handoff needs separate testing on the official course after recovery works. Training and rendering use the independent V4 training terrain, not the official course. Existing checkpoint files are not modified.
