"""配置加载、参数范围随机化与仿真假设清单。

所有配置都来自 config/default.yaml；训练时的域随机化只替换
randomization.ranges 里列出的缺测参数，并把本回合的采样值记录到
cfg["_sampled"]，便于复现和审计。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "config" / "default.yaml"

# 缺测、需在真机短测后替换的参数。文档与报告会引用这份清单。
SIM_ASSUMPTIONS: list[tuple[str, str, str]] = [
    ("sim.dt", "0.05 s", "仿真步长；无真机时钟依据"),
    ("sim.decision_period", "0.20 s", "策略决策周期；端到端时延未实测"),
    ("g1.startup_delay", "0.20–0.45 s", "起步等待；PRD H9–11 待实测"),
    ("g1.v_max", "0.70–1.00 m/s", "高层前进速度上限；待实测"),
    ("g1.stop_time", "0.30–0.60 s", "停车惯性；空场短测待记"),
    ("g1.yaw_rate_max", "0.85–1.25 rad/s", "原地转向率上限；待实测"),
    ("g1.lateral_ratio", "0.12–0.25", "侧移/前进比；右移结果待记"),
    ("camera.near_blind", "0.45 m", "近处盲区；头部相机安装关系未实测"),
    ("camera.obs_delay", "0.10–0.22 s", "观测到达延迟；A1 待实测"),
    ("camera.drop_prob", "0.01–0.05", "随机漏检概率；A2 待实测"),
    ("camera.bearing_sigma", "0.010–0.035 rad", "方位扰动；A1/A2 待实测"),
    ("camera.distance_sigma", "0.020–0.070 m", "测距扰动；A1 目标 ≤0.20 m"),
    ("camera.depth_missing_prob", "0.010–0.040", "对齐深度缺失；RGB-D 链路待建"),
    ("kt.v_max", "1.10–1.45 m/s", "车手约定最大外跑速度；现场约定待确认"),
    ("leash.length", "2.60 m", "有效绳长；现场量测待补"),
    ("leash.comfort_min/max", "0.85 / 1.75 m", "舒适距离带；由绳长与延迟推算"),
    ("shield.max_obs_age", "0.60 s", "可靠观测最大年龄；PRD A4 要求 0.5 s 内撤销行走"),
]


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict:
    """读取 yaml，返回普通嵌套 dict；overrides 用点分路径覆盖。"""
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(p)
    cfg["_sampled"] = {}
    if overrides:
        for dotted, value in overrides.items():
            set_dotted(cfg, dotted, value)
    return cfg


def get_dotted(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = cfg
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def randomize_config(cfg: dict, rng: np.random.Generator | None = None,
                     enabled: bool | None = None) -> dict:
    """深拷贝配置并做范围随机化。enabled=False 时不采样（评估默认）。"""
    out = copy.deepcopy(cfg)
    out.pop("_config_path", None)
    rng = rng or np.random.default_rng(int(out["sim"]["seed"]))
    do_it = cfg["randomization"]["enabled"] if enabled is None else enabled
    sampled: dict[str, float] = {}
    if do_it:
        for dotted, (lo, hi) in cfg["randomization"]["ranges"].items():
            val = float(rng.uniform(float(lo), float(hi)))
            set_dotted(out, dotted, val)
            sampled[dotted] = round(val, 6)
    out["_sampled"] = sampled
    return out


def save_config(cfg: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = copy.deepcopy(cfg)
    clean.pop("_config_path", None)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        with open(p, "w", encoding="utf-8") as f:
            yaml.safe_dump(clean, f, allow_unicode=True, sort_keys=False)


def assumptions_markdown() -> str:
    rows = "\n".join(f"| `{k}` | {v} | {why} |" for k, v, why in SIM_ASSUMPTIONS)
    return "| 参数 | 首版取值 | 依据 / 待补证据 |\n| --- | --- | --- |\n" + rows
