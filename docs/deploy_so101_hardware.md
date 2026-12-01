# Deploy trained policies on SO-101 hardware

Audience: engineer with a trained checkpoint (ACT, SmolVLA, Pi0.5, or GR00T N1.7) from this repo who wants to run it on a physical SO-101 arm with the same overhead + side camera setup used by [`dominicdx/so101_overhead`](https://huggingface.co/datasets/dominicdx/so101_overhead).

Two deployment paths are covered:

- **Path A — LeRobot `lerobot-rollout`** — for ACT, SmolVLA, Pi0.5, and the LeRobot-wrapped GR00T N1.7 (checkpoints produced by [docs/act_so101_overhead.md](./act_so101_overhead.md), [docs/vla_smolvla_pi05_so101.md](./vla_smolvla_pi05_so101.md), [docs/groot_so101.md](./groot_so101.md)).
- **Path B — Isaac-GR00T inference server + client** — for GR00T N1.7 checkpoints produced natively via [docs/groot_isaac_so101_overhead.md](./groot_isaac_so101_overhead.md).

---

## 0) Hardware checklist

| Item | Expected |
|------|----------|
| Robot | SO-101 follower arm (5 motors + gripper), USB-serial |
| Cameras | 2× USB (one overhead `top`, one `side`), 640×480 @ 30 fps |
| Workstation | Linux, NVIDIA GPU with CUDA, ≥16 GB VRAM for VLAs (SmolVLA/Pi0.5/GR00T) |
| Permissions | user in `dialout` group (`sudo usermod -aG dialout $USER` + re-login) |
| Workspace | Clear of fragile objects; e-stop or power switch within reach |

The `so101_overhead` dataset has **5 arm DOF + 1 gripper** (`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, gripper` — **no `wrist_roll`**). Any checkpoint trained from it expects a follower arm wired the same way.

## 1) Identify serial ports and cameras

```bash
cd <repo-root>
source ../lerobot/.venv/bin/activate

# Follower arm port (unplug, run, replug when prompted)
lerobot-find-port

# Enumerate cameras — note each one's index + resolution
lerobot-find-cameras opencv
```

Record the follower port (e.g. `/dev/ttyACM0`) and the two camera indices for `top` and `side`.

## 2) Calibrate the follower arm (once per robot)

```bash
cd <repo-root>
source ../lerobot/.venv/bin/activate

lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_overhead_follower
```

Follow the on-screen prompts to drive the arm through its joint limits. Calibration is cached under `~/.cache/huggingface/lerobot/calibration/robots/so101_follower/so101_overhead_follower.json` and is reused by `--robot.id=so101_overhead_follower` in every later command.

## 3) Verify cameras match the training frame

Open the two cameras and confirm the overhead and side views roughly match the dataset frames before you let a policy drive the arm:

```bash
python -c "
import cv2
for idx, name in [(0, 'top'), (2, 'side')]:
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ok, frame = cap.read()
    cap.release()
    cv2.imwrite(f'/tmp/cam_{name}.png', frame)
    print(name, ok, frame.shape if ok else None)
"
```

Compare `/tmp/cam_top.png` and `/tmp/cam_side.png` to a few training frames (e.g. open the HF dataset viewer or any `./data/dominicdx/so101_overhead` episode you downloaded). The overhead camera should see the workspace from above with the same framing; the side camera from the side. **Framing mismatch is the single most common cause of in-distribution checkpoints behaving badly on hardware.**

## 4) Dry-run safety check

Before enabling a policy, teleoperate the arm to confirm motors + calibration are sane:

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_overhead_follower \
  --robot.cameras='{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=so101_overhead_leader \
  --display_data=true
```

If you don't have a leader arm, skip this step and move the arm by hand with the motors torqued off (power via the controller only when ready to run).

---

## Path A — Deploy with `lerobot-rollout` (ACT / SmolVLA / Pi0.5 / LeRobot-GR00T)

`lerobot-rollout` is the single CLI for running a trained policy on a real robot. The checkpoint directory you point `--policy.path` at is the `pretrained_model/` folder written next to each training checkpoint (same path shape used in [docs/open_loop_eval_smolvla_pi05.md](./open_loop_eval_smolvla_pi05.md)).

### A.1 Pick the right checkpoint path

```text
ACT:      ./artifacts/train/act_so101_overhead/checkpoints/<step>/pretrained_model
SmolVLA:  ./artifacts/train/smolvla_dominicdx_so101_overhead_e8/checkpoints/<step>/pretrained_model
Pi0.5:    ./artifacts/train/pi05_dominicdx_so101_overhead_e8/checkpoints/<step>/pretrained_model
GR00T:    ./artifacts/train/groot_dominicdx_so101_overhead_e8/checkpoints/<step>/pretrained_model
```

Open-loop-evaluate (see the eval guide) and pick the checkpoint with the lowest MAE on your held-out episodes before you take it to hardware.

### A.2 Run ACT (sync inference, fast enough for every tick)

```bash
cd <repo-root>
source ../lerobot/.venv/bin/activate

lerobot-rollout \
  --strategy.type=base \
  --policy.path=./artifacts/train/act_so101_overhead/checkpoints/<step>/pretrained_model \
  --inference.type=sync \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_overhead_follower \
  --robot.cameras='{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}' \
  --task="Pick up the target and place it in the flask" \
  --duration=30 \
  --display_data=true
```

### A.3 Run SmolVLA or Pi0.5 (RTC inference — the chunk-level async executor)

VLAs are too slow for one forward pass per 30 Hz tick. Use Real-Time Chunking: the policy predicts an action horizon, the executor plays it while the next chunk is computed. `--inference.rtc.execution_horizon=10` means it replans every 10 actions (≈ 0.33 s at 30 fps).

```bash
# SmolVLA
lerobot-rollout \
  --strategy.type=base \
  --policy.path=./artifacts/train/smolvla_dominicdx_so101_overhead_e8/checkpoints/008594/pretrained_model \
  --inference.type=rtc \
  --inference.rtc.execution_horizon=10 \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_overhead_follower \
  --robot.cameras='{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}' \
  --task="Pick up the target and place it in the flask" \
  --duration=60 \
  --display_data=true
```

```bash
# Pi0.5 — same shape, different checkpoint
lerobot-rollout \
  --strategy.type=base \
  --policy.path=./artifacts/train/pi05_dominicdx_so101_overhead_e8/checkpoints/<step>/pretrained_model \
  --inference.type=rtc \
  --inference.rtc.execution_horizon=10 \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_overhead_follower \
  --robot.cameras='{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}' \
  --task="Pick up the target and place it in the flask" \
  --duration=60 \
  --display_data=true
```

Pick `execution_horizon` from the open-loop eval's `chunk_real_time_factor`:

- `chunk_real_time_factor > 1` → the model computes a new chunk faster than the robot consumes it. Use a small `execution_horizon` (e.g. 5–10) for the tightest closed-loop feedback.
- `chunk_real_time_factor < 1` → the model is slower than real-time; execute more of each chunk before replanning (e.g. 16+). Expect accuracy to degrade along the tail of `per_horizon`.

### A.4 Run LeRobot-wrapped GR00T N1.7

Same CLI as the VLAs. The LeRobot wrapper handles the embodiment-tag plumbing at load time.

```bash
lerobot-rollout \
  --strategy.type=base \
  --policy.path=./artifacts/train/groot_dominicdx_so101_overhead_e8/checkpoints/<step>/pretrained_model \
  --inference.type=rtc \
  --inference.rtc.execution_horizon=10 \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_overhead_follower \
  --robot.cameras='{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}' \
  --task="Pick up the target and place it in the flask" \
  --duration=60 \
  --display_data=true
```

### A.5 Record while rolling out (optional)

Use `--strategy.type=sentry` (continuous recording) or `--strategy.type=episodic` (per-episode with reset prompts) if you want the rollout saved as a LeRobot dataset for later replay / DAgger:

```bash
lerobot-rollout \
  --strategy.type=episodic \
  --policy.path=./artifacts/train/smolvla_dominicdx_so101_overhead_e8/checkpoints/008594/pretrained_model \
  --inference.type=rtc \
  --inference.rtc.execution_horizon=10 \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=so101_overhead_follower \
  --robot.cameras='{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}' \
  --dataset.repo_id=<your-hf-username>/so101_overhead_rollouts \
  --dataset.num_episodes=10 \
  --dataset.single_task="Pick up the target and place it in the flask"
```

---

## Path B — Deploy an Isaac-GR00T native checkpoint

Checkpoints under `./artifacts/train/groot_isaac_so101_overhead_<ts>/checkpoint-<step>/` were produced by the Isaac-GR00T training stack (see [docs/groot_isaac_so101_overhead.md](./groot_isaac_so101_overhead.md)) and are **not** loadable by `lerobot-rollout` as-is. Deploy them with Isaac-GR00T's own inference server + a thin SO-101 client.

### B.1 Start the inference server (holds the model on GPU)

The server is in the Isaac-GR00T repo (sibling checkout). It exposes a ZMQ endpoint that takes an observation dict and returns a predicted action chunk.

```bash
cd "$ISAAC_GR00T_DIR"
source .venv/bin/activate   # or: uv run ...

python scripts/inference_service.py \
  --model_path /path/to/aiet2-il/artifacts/train/groot_isaac_so101_overhead_<ts>/checkpoint-<step> \
  --embodiment_tag new_embodiment \
  --data_config so101_overhead \
  --port 5555 \
  --server
```

The `data_config` must be the modality config registered against `NEW_EMBODIMENT` in [scripts/groot_isaac/so101_overhead_config.py](../scripts/groot_isaac/so101_overhead_config.py) — the Isaac-GR00T training doc installs it; the server imports it from the same module path.

Smoke-test the server from a second shell before touching hardware:

```bash
cd "$ISAAC_GR00T_DIR"
source .venv/bin/activate
python scripts/inference_service.py --client --port 5555 --host 127.0.0.1
```

A successful client call prints a 16×6 action chunk (16 horizon × 5 arm + gripper).

### B.2 Robot client — read SO-101 state + cameras, call server, apply action

The LeRobot stack owns the SO-101 I/O; Isaac-GR00T owns the policy. Bridge them from a Python script in this repo. A minimal loop:

```python
# scripts/deploy_groot_isaac_so101.py (sketch — adapt to your paths)
import time
import numpy as np
import cv2

from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from gr00t.eval.service import ExternalRobotInferenceClient  # from Isaac-GR00T venv

TASK = "Pick up the target and place it in the flask"
FPS = 30
EXECUTION_HORIZON = 8  # replan every 8 of 16 predicted actions

robot = SO101Follower(SO101FollowerConfig(
    port="/dev/ttyACM0",
    id="so101_overhead_follower",
))
cams = {
    "top":  OpenCVCamera(OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=FPS)),
    "side": OpenCVCamera(OpenCVCameraConfig(index_or_path=2, width=640, height=480, fps=FPS)),
}
robot.connect()
for c in cams.values(): c.connect()

policy = ExternalRobotInferenceClient(host="127.0.0.1", port=5555)

try:
    while True:
        state = robot.get_observation()                    # dict incl. 5 joint + gripper
        joints = np.array([state[k] for k in (
            "shoulder_pan.pos", "shoulder_lift.pos",
            "elbow_flex.pos",   "wrist_flex.pos",
        )], dtype=np.float32)
        gripper = np.array([state["gripper.pos"]], dtype=np.float32)

        obs = {
            "video.top":    cams["top"].async_read()[None],   # (1, H, W, 3) uint8
            "video.side":   cams["side"].async_read()[None],
            "state.single_arm": joints[None],                  # (1, 4)
            "state.gripper":    gripper[None],                 # (1, 1)
            "annotation.human.task_description": [TASK],
        }
        action_chunk = policy.get_action(obs)                  # (16, 5)

        for step in range(EXECUTION_HORIZON):
            a = action_chunk[step]
            robot.send_action({
                "shoulder_pan.pos":  float(a[0]),
                "shoulder_lift.pos": float(a[1]),
                "elbow_flex.pos":    float(a[2]),
                "wrist_flex.pos":    float(a[3]),
                "gripper.pos":       float(a[4]),
            })
            time.sleep(1.0 / FPS)
finally:
    robot.disconnect()
    for c in cams.values(): c.disconnect()
```

Run from the **LeRobot venv** (it has `lerobot.robots`, and the inference call goes over the network to the Isaac-GR00T venv process):

```bash
cd <repo-root>
source ../lerobot/.venv/bin/activate
pip install pyzmq   # if not already present
python scripts/deploy_groot_isaac_so101.py
```

Notes on the shapes above:

- The `so101_overhead` modality config (see [scripts/groot_isaac/so101_overhead_modality.json](../scripts/groot_isaac/so101_overhead_modality.json)) defines `state.single_arm` as dims 0–3 (4 dims — the 4 arm joints) and `state.gripper` as dim 4 (1 dim). Action layout matches. Do not add a 6th `wrist_roll` dim — the policy was never trained with one.
- Images arrive as HWC `uint8`, no normalization — the policy's processor handles it.
- `annotation.human.task_description` must match the training task string.

---

## 5) Safety

- Start with the arm **slow** — in `lerobot-rollout`, use `--duration=10` first and watch, then extend.
- Keep hands clear and the e-stop reachable. The gripper on a predicted-poorly action can close hard.
- The policy will do whatever it thinks matches the camera input. If the lighting / background / object differs from training, expect erratic motion. Stop immediately and re-check framing (step 3).
- For VLAs, the first forward pass after model load can take 10–30 s (CUDA JIT + weight shuffle). The arm sits idle during this; it is not stuck.

## 6) Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Arm drifts straight to a joint limit on start | Calibration mismatch | Re-run step 2; delete stale cached calibration |
| Arm freezes between actions | VLA inference slower than tick rate | Use `--inference.type=rtc`; increase `execution_horizon` |
| Actions look right but gripper never closes | Gripper range mismatch between training and current robot | Re-calibrate; confirm `gripper.pos` units match the dataset |
| Policy ignores the task string | Wrong `--task=` on `lerobot-rollout`, or missing `annotation.human.task_description` in Path B | Use the exact dataset task: `"Pick up the target and place it in the flask"` |
| `OpenCV camera index not found` | Index shifted after replug | Re-run `lerobot-find-cameras opencv`; prefer the stable `/dev/v4l/by-id/...` path if available |
| Isaac-GR00T server: `Cosmos-Reason2-2B` gated | HF token missing/expired | `hf auth login` in the Isaac-GR00T venv (`uv run hf auth login`) |
| Isaac-GR00T server: modality not registered | `so101_overhead_config` not imported | Launch server with `PYTHONPATH=<repo-root>/scripts` so `groot_isaac.so101_overhead_config` resolves |

## 7) Related docs

- [docs/act_so101_overhead.md](./act_so101_overhead.md) — ACT training
- [docs/vla_smolvla_pi05_so101.md](./vla_smolvla_pi05_so101.md) — SmolVLA + Pi0.5 training
- [docs/groot_so101.md](./groot_so101.md) — GR00T N1.7 via LeRobot wrapper
- [docs/groot_isaac_so101_overhead.md](./groot_isaac_so101_overhead.md) — GR00T N1.7 via Isaac-GR00T directly
- [docs/open_loop_eval_smolvla_pi05.md](./open_loop_eval_smolvla_pi05.md) — pick the right checkpoint before deploying
- [docs/groot_finetune_lessons.md](./groot_finetune_lessons.md) — why your GR00T checkpoint behaves the way it does
