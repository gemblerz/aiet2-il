# aiet2-il

## Train ACT policy with LeRobot (SO101)

- Guide: [docs/act_so101_overhead.md](./docs/act_so101_overhead.md)
- Install script: [scripts/install_lerobot.sh](./scripts/install_lerobot.sh)
- Train script: [scripts/train_act_so101_overhead.sh](./scripts/train_act_so101_overhead.sh)

## Train VLA policies with LeRobot (SO101)

- Guide: [docs/vla_smolvla_pi05_so101.md](./docs/vla_smolvla_pi05_so101.md)
- Generic VLA train script: [scripts/train_vla_policy.sh](./scripts/train_vla_policy.sh)
- Sequential runner: [scripts/train_vla_duo_8epochs.sh](./scripts/train_vla_duo_8epochs.sh)

## Train GR00T N1.7 with LeRobot (SO101)

- Guide: [docs/groot_so101.md](./docs/groot_so101.md)
- Training script (supports embodiment prompt): [scripts/train_vla_policy.sh](./scripts/train_vla_policy.sh)

## Train GR00T N1.7 with Isaac-GR00T (SO101 overhead)

- Guide: [docs/groot_isaac_so101_overhead.md](./docs/groot_isaac_so101_overhead.md)
- Finetune script: [scripts/finetune_groot_isaac_so101.sh](./scripts/finetune_groot_isaac_so101.sh)

## Open-loop evaluation (SmolVLA + Pi0.5)

- Guide: [docs/open_loop_eval_smolvla_pi05.md](./docs/open_loop_eval_smolvla_pi05.md)
- Eval script: [scripts/open_loop_eval.py](./scripts/open_loop_eval.py)

## Deploy trained policies on SO-101 hardware

- Guide: [docs/deploy_so101_hardware.md](./docs/deploy_so101_hardware.md)

## Benchmarking VLA fidelity vs success rate

- Design doc: [benchmark.md](./docs/benchmark-draft/benchmark.md)

## AIET cross-testbed benchmarking framework (PHY / NU / FAMU)

- Action plan: [benchmark-actions.md](./docs/benchmark-draft/benchmark-actions.md)
- Implementation (v0.1, SO-101 pilot): [docs/benchmark_framework_implementation.md](./docs/benchmark_framework_implementation.md)
- Harness package: [aiet_bench/](./aiet_bench/) · protocol files: [bench/](./bench/)
