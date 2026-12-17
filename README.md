# RL K1 Humanoid Control

PPO · Kimodo Motion Prior · Smoothstep Action Blending

## Full Course Demonstration

[![Full Course Demo](assets/full_course_demo.gif)](assets/full_course_demo.mp4)

[Watch Full Course Video](assets/full_course_demo.mp4)

| Performance | Official Baseline | Ours |
|---|---:|---:|
| Course Completion | 62.5% | **95.0%** |
| High Hurdle Success | 0% | **80.0%** |
| Average Lap Time | 120.10s | **80.86s** |
| Average Wall Hits | 4.80 | **0.65** |

Official Baseline: 16 trials with respawn.  
Ours: 20 trials with DNF on falling.

---

# 경량 제출본 설치 안내

이 ZIP은 최종 프로젝트 소스, 실행 스크립트, 학습 체크포인트, 기준 모션과 평가 기록을 담은 **공식 저장소 기반 오버레이**입니다. 원본과 동일한 일부 파일 및 최종 실행에 사용하지 않은 역사적 모션 데이터는 제외했습니다. ZIP만 풀어서는 완전한 환경이 구성되지 않습니다.

- 공식 저장소: https://github.com/lab-dream/kw_rl_termprj_2026.git
- 고정 공식 커밋: `6ebcef6b1016a73b18d10a312cba8c515a702a4d`
- 새로운 Ubuntu 환경에서 ZIP을 풀고, 아래 명령으로 공식 원본을 받은 후 제출 코드를 합칩니다. 기존 작업 폴더는 덮어쓰지 않습니다.

```bash
bash setup_project.sh
```

이후 `~/kw_rl_termprj_2026/README.md`의 공식 설치 안내에 따라 고정된 Python 환경과 CUDA 의존성을 설치하고, 이 ZIP을 풀었던 폴더에서 `bash run_final.sh`를 실행합니다. `setup_project.sh`는 기존 프로젝트가 있으면 중단합니다. 원래 학습 과정 중 제외된 실험용 모션은 재현 대상으로 하지 않습니다. 최종 정책 추론과 제공된 Reference Motion 기반 학습이 대상입니다.

---

# K1 강화학습 프로젝트 — Motion Prior와 Action Blending

작성자: 민경준 | 최종 평가 구성: V11 (2026-12-17)

## 1. 프로젝트 개요

기존 Walking/Running 정책으로 높은 허들을 극복하기 어려워 별도의 점프 정책을 학습하였다. 허들 통과 및 충돌 회피 보상만으로 학습한 정책은 시뮬레이션에서 통과에 성공했지만 과도한 몸통 굽힘 및 비틀림이 관찰되었다. 이를 개선하기 위해 텍스트 조건 기반 모션 생성 모델 Kimodo로 생성한 동작을 K1 관절 구조에 retargeting하고, reference motion tracking 기반 PPO 학습을 수행하였다.

독립 학습된 정책을 즉시 전환할 때의 자세·속도 불일치를 완화하기 위해 두 정책의 action을 일정 시간 혼합한다. 실제 로봇 검증은 수행하지 않았으며 동작 품질은 시뮬레이션 영상으로 정성 비교하였다.

## 2. 최종 정책과 설정

| 구간 | 정책 | 학습 방식 | 체크포인트 |
|---|---|---|---|
| 자갈, 계단, 지그재그, 축구 | Walking | Velocity tracking PPO | model_13250.pt |
| 낮은 허들 3개 | Running | 허들 통과·속도 추종·자연스러운 동작 보상 기반 PPO | N5 extended model_2000.pt |
| 높은 허들 (보너스) | Jump | Kimodo reference motion tracking PPO | V10 model_4000.pt |

- Running 명령 속도: 2.0 m/s. 낮은 허들 높이 0.143 m, 높은 허들 높이 0.35 m.
- Walking → Running: 0.4 s; Running → Jump: 0.2 s. Jump reference 시작 frame: 60 (50 Hz).
- 기존 `--low-blend 0.5`는 Running → Walking 관련 내부 설정으로 유지한다.
- Action blending: `a = (1-alpha)*a_old + alpha*a_new`, `alpha = 3*s^2 - 2*s^3`, `s = t/T` (0~1). 로봇 상태를 전환 시 강제 초기화하지 않는 방식이다.
- 과거 V4 jump, V6 recovery 및 RSI 파일은 기존 통합 클래스의 초기화/검증 의존성이므로 함께 제공한다. 정상 V10 전환에서는 Kimodo 정책을 호출한다. V4/V6는 별도 학습 및 비교용 코드도 보존한다.

## 3. 제출 파일 구조

```text
README.md                   이 문서
run_final.sh                최종 V11 렌더링 / headless 실행
evaluate.sh                 최종 및 Direct 반복 평가
summarize.py                공식 CSV 및 로그 집계
kw_rl_termprj_2026/          최종 프로젝트 소스 오버레이
  mission/
    k1_high_hurdle_jump_v6/  V11, V10, Direct, driver 및 기존 통합 의존 코드
    k1_high_hurdle_jump_v4/  Reward-only jump 비교 및 학습 코드
    k1_running_hurdle_v2/    Running 초기 학습 코드
    k1_running_hurdle_n5_natural/  자연스러운 Running 보상 및 학습 코드
    k1_motion_prior_hurdle_v9/     이전 모션 관련 통합 의존 코드
    k1_motion_prior_hurdle_v10/    V10 motion 및 policy 코드
    logs/                   필요한 모델 및 선별 평가 기록
  third_party/              과제 제공 환경 및 Walking/Mimic 학습 코드
  activate.sh               기존 환경 활성화
  requirements.lock.txt     공식 고정 버전
provenance/                 파일 목록, Git 상태, 평가 결과 출처 및 환경 기록
```

오버레이는 공식 저장소 https://github.com/lab-dream/kw_rl_termprj_2026 의 프로젝트 구조를 유지한다. `mission/src/k1_course`와 공식 시뮬레이터는 기존 프로젝트의 원본을 복사하며, 패키징 과정에서는 수정하지 않는다. Git 상태와 추적 파일 변경 사항은 `provenance/`에 기록한다. 가상환경, 전체 학습 로그, 중간 모델 대부분, 녹화 영상은 제외한다. 발표 영상은 별도 PPT에 포함된다.

## 4. 실행 환경 및 설치

- Ubuntu, Python 3.11, NVIDIA CUDA GPU (학습: RTX 5070 Ti Laptop GPU)
- 과제 환경 기준: `mjlab==1.2.0`, `mujoco==3.5.0`, `mujoco-warp==3.5.0`, `warp-lang==1.12.0`.
- 기존 코드의 일부 모듈에 `Path.home()/kw_rl_termprj_2026` 경로가 있으므로 압축을 푼 프로젝트가 `~/kw_rl_termprj_2026`에 있도록 설치한다. 기존 작업 폴더가 있다면 덮어쓰지 말고 백업 또는 별도 계정에서 사용한다.
- 프로젝트 내부 공식 README 및 환경 설치 스크립트에 따라 고정된 의존성을 설치한 뒤 `source activate.sh`를 사용한다. `.venv`는 제출하지 않으므로 새 환경에서 설치가 필요하다.
- 아래 명령은 제출 ZIP을 풀어 `run_final.sh` 등이 있는 폴더에서 실행한다.

```bash
bash run_final.sh
```

Headless 한 회 평가:

```bash
bash run_final.sh --no-viewer --runs 1 --fall dnf --csv "$HOME/kw_rl_termprj_2026/mission/logs/submission_test.csv"
```

공식 코스 기본 크기와 공식 판정을 그대로 사용한다. 전체 실행 코드는 single-environment 기반이므로 반복 평가는 1회씩 순차적으로 실행한다.

## 5. 학습 재현 방법

아래 명령은 프로젝트 내 원래 파일 구조를 기준으로 한다. 체크포인트와 설정은 제출 파일에 있는 실제 `run.json` 또는 학습 설정도 함께 확인한다. 추가 fine-tuning 시 Actor/Critic을 불러오지만 optimizer는 새로 초기화될 수 있다. GPU 및 난수 차이에 따라 동일한 결과가 보장되지는 않는다.

```bash
export ROOT="$HOME/kw_rl_termprj_2026"
cd "$ROOT"; source activate.sh
```

### Walking

공식 stairs 학습 task를 이용하여 추가 학습하였다.

```bash
cd "$ROOT/third_party/cyclo_mjlab_locomotion"
python -u scripts/train.py Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0 \
 --env.scene.num-envs 2048 --agent.resume True \
 --agent.load-run 2026-12-04_01-35-06_stairs_resume_1024 \
 --agent.load-checkpoint model_9998.pt --agent.max-iterations 10000 \
 --agent.algorithm.learning-rate 0.0001 --agent.seed 7 \
 --agent.experiment-name k1_velocity_stairs --agent.run-name stairs_extended_20k_2048
```

### Running

Running 기본 정책은 허들 통과(+8), clean pass(+3), clearance(+1.5), collision(-8) 및 이동 보상으로 학습하였다. 이후 자연스러운 동작을 우선하도록 clean pass와 clearance를 제거하고 collision을 -0.5로 완화하였다. 자세 안정성, 팔·다리 협응, 관절 범위, action 변화량 등 보상을 추가하였다. 세부 구현은 `natural_env.py`, `natural_rewards.py`, `smooth_env.py`, `smooth_rewards.py`를 참조한다.

```bash
cd "$ROOT/mission"
python -u k1_running_hurdle_n5_natural/train_hurdle.py \
 --checkpoint "$ROOT/mission/logs/rsl_rl/k1_running_hurdle_v2/2026-12-14_18-05-38/model_2999.pt" \
 --num-envs 1024 --iterations 3000 --seed 7 --lr 0.00001 \
 --speed 2.0 --height 0.143 --out "$ROOT/mission/logs/retrain_n5"
```

최종 Running은 위 N5 학습 후 추가 fine-tuning에서 선택한 `model_2000.pt`이다. 원래 extended run의 초기 체크포인트/iterations는 함께 보존되는 `run.json`을 기준으로 한다. 출력 경로는 원본 모델을 덮어쓰지 않도록 변경한다.

### Kimodo Jump

Kimodo로 생성한 모션을 K1에 retargeting 및 변환한 후 50 Hz, 231 frames의 `hurdle_v10.npz`를 reference로 사용한다. 생성 모델 자체를 재학습한 것은 아니다. 아래 Motion Tracking PPO는 V9B policy에서 resume한 것이 아니라 V10 reference로 새 학습을 시작한 방식이다. 최종 모델은 중간 체크포인트 4000을 선택하였다.

```bash
cd "$ROOT/third_party/cyclo_mjlab"
python -u -c 'import torch; import runpy; torch.backends.cudnn.enabled=False; runpy.run_path("scripts/reinforcement_learning/train.py", run_name="__main__")' \
 Cyclo-Mimic-K1-Rev1-Dance1 \
 --motion-file "$ROOT/mission/k1_motion_prior_hurdle_v10/motions/hurdle_v10.npz" \
 --env.scene.num-envs 2048 --agent.max-iterations 10000 --agent.seed 7 \
 --agent.algorithm.learning-rate 0.001 --agent.experiment-name k1_motion_prior_hurdle_v10_original
```

별도 생성 환경의 Kimodo/SOMA 설치 및 원본 모션 생성 과정은 해당 소스/데이터가 프로젝트 안에 존재하는 경우에만 포함한다. 이미 변환된 V10 reference를 사용하여 최종 추론과 tracking 학습을 실행할 수 있다.

## 6. 정량 평가

```bash
bash evaluate.sh final 20
bash evaluate.sh direct 20
# 각 실행 마지막에 출력되는 결과 폴더를 집계한다.
python3 summarize.py /path/to/evaluation_folder
```

공식 완주에는 축구 골 및 모든 체크포인트가 포함된다. 높은 허들은 보너스이며 랩타임에 포함되지 않는다. Lap Time은 공식 완주 성공 사례의 평균 ± 모집단 표준편차이다. Wall Hits는 전체 시도 평균이다. Direct와 OURS의 평가에서는 `--fall dnf`, `--runs 1`, `--no-viewer`를 사용하였다. 공식 Reference는 `--fall respawn` 조건으로 평가되었다.

| 평가 | Official Baseline | Direct | OURS (V11) |
|---|---:|---:|---:|
| 평가 횟수 | 16 | 20 | 20 |
| 완주율 | 62.5% (10/16) | 60% (12/20) | 95% (19/20) |
| 보너스 성공률 | 0% (0/16) | 40% (8/20) | 80% (16/20) |
| 평균 Lap Time (s) | 120.10 ± 15.20 | 81.78 ± 4.44 | 80.86 ± 5.53 |
| 평균 Wall Hits | 4.80 | 1.40 | 0.65 |
| 평균 Respawn | 0.80 | 0.00 | 0.00 |

Official Baseline은 과제 공식 GitHub README의 Reference result(16회)이다. 출처: https://github.com/lab-dream/kw_rl_termprj_2026. 공식 Reference와 OURS는 낙상 처리 조건이 다르므로 전체 시스템의 관찰된 성능 비교이며 동일 조건의 통제 실험은 아니다. Direct와 V11은 같은 checkpoint 및 명령 속도로 평가하였으나 초기 난수 상태의 일치 여부는 확인되지 않았다. 따라서 완주율/보너스 성공률 차이를 두 전환 방식의 관찰된 비교 결과로 보고하며, 모든 차이를 blending 단독 효과로 단정하지 않는다. 최종 시연 1회 기록: Lap 83.08 s, Bonus 85.72 s, Wall Hits 0, Respawn 0. 높은 허들 동작 품질은 영상으로 정성 비교하였다.


## 7. 제출 전 규정 확인 (2026-12-17)

작성자가 제공한 로컬 터미널 출력 기준:

- 공식 저장소 main을 fetch한 뒤 보호 대상 파일(`referee.py`, `lap_timer.py`, `viewer.py`, `env_cfg.py`, `third_party/cyclo_mjlab`, `requirements.lock.txt`) 비교: 추적 파일 변경 없음.
- `mission/src/k1_course`, `third_party/cyclo_mjlab`의 비추적 파일 검사: 출력 없음(무시 파일 제외).
- 고정 버전 4개 모두 일치: mjlab 1.2.0, mujoco 3.5.0, mujoco-warp 3.5.0, warp-lang 1.12.0.
- `python -m pytest -q tests`: 17 passed, 3 warnings.
- V11 전환 코드 확인: 0.4초 Smoothstep action 혼합 구현.

위는 패키징 이전 로컬 작업 환경에서의 검증 결과이며, 압축 해제 후 별도의 실행 검증을 대체하지 않는다. 공식 평가 코드나 시뮬레이터에 대한 파일 변경 검사는 사용자 제공 로그 범위에서 확인한 것이며 런타임의 모든 동작에 대한 독립 감사는 아니다.
