"""Load site profile (A2), task spec (A4), taxonomy (A6) and benchmark config (A3).

A *benchmark config* is one policy checkpoint plus one control stack. It is translated
into the exact ``lerobot-rollout`` flags, so the harness drives LeRobot's own engine.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Policy-config field that holds the denoising-step count, per LeRobot policy type.
DENOISING_FIELD = {
    "smolvla": "num_steps",
    "pi0": "num_inference_steps",
    "pi05": "num_inference_steps",
    "groot": "num_inference_timesteps",
}

# Control-stack fields that must be present in every config (A3). ``None`` is allowed
# where the value is "checkpoint default" and is then resolved from the loaded policy.
REQUIRED_CONTROL_STACK = (
    "inference",            # sync | rtc
    "fps",                  # action-execution rate
    "interpolation_multiplier",
    "runtime",              # eager | torch_compile
    "device",
    "placement",            # on_device | edge_server | cloud
    "denoising_steps",      # None = checkpoint default
)


def _read_yaml(path: str | Path) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return data


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def data_digest(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return "sha256:" + hashlib.sha256(blob).hexdigest()


@dataclass
class LoadedDoc:
    path: str
    digest: str
    data: dict

    @classmethod
    def load(cls, path: str | Path) -> LoadedDoc:
        path = Path(path)
        return cls(path=str(path), digest=file_digest(path), data=_read_yaml(path))

    def ref(self) -> dict:
        return {"path": self.path, "digest": self.digest}


@dataclass
class BenchConfig:
    """A3: one checkpoint + one fully specified control stack."""

    doc: LoadedDoc
    config_id: str
    policy_path: str
    policy_family: str
    control_stack: dict
    lerobot_overrides: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, policy_path_override: str | None = None) -> BenchConfig:
        doc = LoadedDoc.load(path)
        d = doc.data
        cs = dict(d.get("control_stack") or {})
        missing = [k for k in REQUIRED_CONTROL_STACK if k not in cs]
        if missing:
            raise ValueError(f"{path}: control_stack missing required fields {missing} (A3)")
        if cs["inference"] not in ("sync", "rtc"):
            raise ValueError(f"{path}: control_stack.inference must be sync|rtc")
        if cs["inference"] == "rtc":
            for k in ("execution_horizon", "queue_threshold"):
                if k not in cs:
                    raise ValueError(f"{path}: rtc control_stack requires '{k}'")
        policy = d.get("policy") or {}
        ppath = policy_path_override or policy.get("path")
        if not ppath:
            raise ValueError(f"{path}: policy.path is required (or pass --policy-path)")
        return cls(
            doc=doc,
            config_id=d["config_id"],
            policy_path=str(ppath),
            policy_family=policy.get("family", "unknown"),
            control_stack=cs,
            lerobot_overrides=dict(d.get("lerobot_overrides") or {}),
        )


def _robot_args(site: dict, mock: bool) -> list[str]:
    emb = site["embodiment"]
    cams = site.get("cameras") or {}
    if mock:
        spec = {
            "camera_names": list(cams.keys()),
            "camera_shapes": {k: [int(v["height"]), int(v["width"])] for k, v in cams.items()},
        }
        return [
            "--robot.type=aiet_mock_so101",
            f"--robot.id={emb.get('robot_id', 'mock')}",
            f"--robot.camera_names={json.dumps(spec['camera_names'])}",
            f"--robot.camera_shapes={json.dumps(spec['camera_shapes'])}",
        ]
    args = [
        f"--robot.type={emb['robot_type']}",
        f"--robot.port={emb['port']}",
        f"--robot.id={emb['robot_id']}",
    ]
    if cams:
        args.append(f"--robot.cameras={json.dumps(cams)}")
    if emb.get("max_relative_target") is not None:
        args.append(f"--robot.max_relative_target={emb['max_relative_target']}")
    return args


def build_lerobot_args(cfg: BenchConfig, site: dict, task: dict, mock: bool = False) -> list[str]:
    """Translate (site, task, config) into ``lerobot-rollout`` CLI flags."""
    cs = cfg.control_stack
    args = [
        f"--policy.path={cfg.policy_path}",
        "--strategy.type=base",
        f"--inference.type={cs['inference']}",
        f"--fps={cs['fps']}",
        f"--interpolation_multiplier={cs['interpolation_multiplier']}",
        f"--device={cs['device']}",
        f"--task={task['instruction']}",
        "--duration=0",
        "--display_data=false",
        "--play_sounds=false",
        f"--use_torch_compile={'true' if cs['runtime'] == 'torch_compile' else 'false'}",
    ]
    if cs["inference"] == "rtc":
        args += [
            f"--inference.rtc.execution_horizon={cs['execution_horizon']}",
            f"--inference.queue_threshold={cs['queue_threshold']}",
        ]
    if cs.get("denoising_steps") is not None:
        fld = DENOISING_FIELD.get(cfg.policy_family)
        if fld is None:
            raise ValueError(
                f"denoising_steps set but policy family '{cfg.policy_family}' has no known field; "
                f"known: {sorted(DENOISING_FIELD)}"
            )
        args.append(f"--policy.{fld}={cs['denoising_steps']}")
    for k, v in cfg.lerobot_overrides.items():
        if isinstance(v, bool):
            v = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            v = json.dumps(v)
        args.append(f"--{k}={v}")
    args += _robot_args(site, mock)
    return args


def load_taxonomy(path: str | Path) -> LoadedDoc:
    doc = LoadedDoc.load(path)
    codes = [m["code"] for m in doc.data["modes"]]
    if len(set(codes)) != len(codes):
        raise ValueError(f"{path}: duplicate failure-mode codes")
    return doc
