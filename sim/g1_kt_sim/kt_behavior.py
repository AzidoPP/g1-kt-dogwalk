"""TianRacer KT 的行为状态机与带时间戳的可复现轨迹。

要点
----
* KT 始终由「车手」驾驶：轨迹在回合开始前一次性生成，与 G1 的策略完全无关，
  因此规则基线和 PPO 播放的是同一条逐帧轨迹（PRD 第 2、5 节）。
* 生成时以 **G1 的固定初始位姿** 为参考点计算「跑远 / 横穿 / 绕身」方向；
  后续 G1 的真实位置不参与轨迹生成。
* 状态带持续时间；速度、转弯率、加速度都有上限，位置逐帧积分连续；
  SNIFF（停嗅）后必经 RESUME 自然再起步。
* 遮挡不是硬编码的 flag，而是 KT 走到软障碍背后时由相机视线检测自然产生。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any

import numpy as np

from .config import ROOT
from .geometry import Field, Point, wrap_angle

BEHAVIORS = (
    "WANDER",         # 慢走探索
    "SNIFF",          # 停下闻嗅
    "RESUME",         # 停嗅后自然再起步
    "DASH",           # 突然加速跑远
    "CROSS_L",        # 向左横穿
    "CROSS_R",        # 向右横穿
    "ARC",            # 沿弧线绕向 G1 身侧 / 侧后方
    "OCCLUDE_RUN",    # 穿过障碍形成短时遮挡后回来
    "MAT_APPROACH",   # 靠近禁入区地垫
)

# 随机轨迹的状态时长范围（s），[假设]，与车手现场节奏无关
DURATION_RANGES: dict[str, tuple[float, float]] = {
    "WANDER": (1.4, 3.0),
    "SNIFF": (1.0, 2.2),
    "RESUME": (0.6, 1.0),
    "DASH": (1.0, 2.0),
    "CROSS_L": (1.2, 2.2),
    "CROSS_R": (1.2, 2.2),
    "ARC": (1.8, 3.0),
    "OCCLUDE_RUN": (2.2, 3.4),
    "MAT_APPROACH": (2.2, 3.4),
}

# 随机轨迹的状态转移权重（不含 RESUME：SNIFF 之后强制插入）
TRANSITION_WEIGHTS: dict[str, list[tuple[str, float]]] = {
    "WANDER": [("SNIFF", 2.0), ("DASH", 1.6), ("CROSS_L", 1.3), ("CROSS_R", 1.3),
               ("ARC", 1.2), ("OCCLUDE_RUN", 0.9), ("MAT_APPROACH", 0.9), ("WANDER", 1.0)],
    "SNIFF": [("RESUME", 1.0)],
    "RESUME": [("WANDER", 2.0), ("DASH", 1.4), ("CROSS_L", 1.2), ("CROSS_R", 1.2),
               ("ARC", 1.0), ("MAT_APPROACH", 0.8)],
    "DASH": [("WANDER", 2.2), ("SNIFF", 1.2), ("CROSS_L", 0.9), ("CROSS_R", 0.9)],
    "CROSS_L": [("WANDER", 1.8), ("SNIFF", 1.0), ("ARC", 1.2), ("CROSS_R", 0.8)],
    "CROSS_R": [("WANDER", 1.8), ("SNIFF", 1.0), ("ARC", 1.2), ("CROSS_L", 0.8)],
    "ARC": [("WANDER", 1.8), ("SNIFF", 1.0), ("DASH", 1.0), ("CROSS_L", 0.8)],
    "OCCLUDE_RUN": [("WANDER", 2.0), ("SNIFF", 1.0), ("DASH", 0.8)],
    "MAT_APPROACH": [("WANDER", 2.0), ("SNIFF", 1.0), ("CROSS_R", 0.8)],
}


@dataclass(frozen=True)
class KTFrame:
    t: float
    x: float
    y: float
    heading: float
    speed: float
    behavior: str

    @property
    def pos(self) -> Point:
        return (self.x, self.y)


@dataclass
class KTTrajectory:
    name: str
    seed: int
    split: str                 # "demo" / "train" / "holdout"
    description: str
    dt: float
    frames: list[KTFrame] = dc_field(default_factory=list)
    script: list[dict[str, Any]] = dc_field(default_factory=list)
    start_g1: Point = (0.0, 0.0)
    start_kt: Point = (0.0, 0.0)

    @property
    def duration(self) -> float:
        return self.frames[-1].t if self.frames else 0.0

    def sample_at(self, t: float) -> KTFrame:
        """按时间戳线性插值取帧（相机延迟会用到非整步时刻）。"""
        if not self.frames:
            raise ValueError("empty trajectory")
        t = max(0.0, min(t, self.duration))
        idx = min(int(t / self.dt), len(self.frames) - 1)
        f0 = self.frames[idx]
        f1 = self.frames[min(idx + 1, len(self.frames) - 1)]
        frac = 0.0 if f1.t == f0.t else (t - f0.t) / (f1.t - f0.t)
        frac = max(0.0, min(1.0, frac))
        dh = wrap_angle(f1.heading - f0.heading)
        return KTFrame(
            t=t,
            x=f0.x + (f1.x - f0.x) * frac,
            y=f0.y + (f1.y - f0.y) * frac,
            heading=wrap_angle(f0.heading + dh * frac),
            speed=f0.speed + (f1.speed - f0.speed) * frac,
            behavior=f0.behavior,
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name, "seed": self.seed, "split": self.split,
            "description": self.description, "dt": self.dt,
            "start_g1": list(self.start_g1), "start_kt": list(self.start_kt),
            "script": self.script,
            "frames": [[round(f.t, 4), round(f.x, 5), round(f.y, 5),
                        round(f.heading, 5), round(f.speed, 5), f.behavior]
                       for f in self.frames],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KTTrajectory":
        frames = [KTFrame(float(r[0]), float(r[1]), float(r[2]),
                          float(r[3]), float(r[4]), str(r[5])) for r in d["frames"]]
        return cls(name=d["name"], seed=int(d["seed"]), split=d["split"],
                   description=d.get("description", ""), dt=float(d["dt"]),
                   frames=frames, script=d.get("script", []),
                   start_g1=tuple(d["start_g1"]), start_kt=tuple(d["start_kt"]))


def save_trajectory(traj: KTTrajectory, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(traj.to_dict(), ensure_ascii=False, separators=(",", ":")),
                 encoding="utf-8")


def load_trajectory(path: str | Path) -> KTTrajectory:
    return KTTrajectory.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


TRAJ_DIR = ROOT / "artifacts" / "trajectories"


def trajectory_path(name: str) -> Path:
    return TRAJ_DIR / f"{name}.json"


# ----------------------------------------------------------------------------- 脚本
def obstacle_back_point(field: Field, index: int, ref: Point) -> Point:
    """障碍背向参考点一侧的一点：KT 走到这里时视线被障碍挡住。"""
    o = field.obstacles[index]
    a = math.atan2(o["y"] - ref[1], o["x"] - ref[0])
    r = o.get("r", max(o.get("w", 0.5), o.get("h", 0.5)) / 2.0)
    reach = r + 0.55
    return (o["x"] + math.cos(a) * reach, o["y"] + math.sin(a) * reach)


def demo_scripts(cfg: dict) -> dict[str, dict]:
    """四条固定演示：状态序列 + 持续时间 + 方向参数，全部确定性。"""
    f = Field(cfg)
    ref = (cfg["start"]["g1"]["x"], cfg["start"]["g1"]["y"])
    home = (cfg["start"]["kt"]["x"] + 0.4, cfg["start"]["kt"]["y"] + 0.1)
    a_back = obstacle_back_point(f, 0, ref)
    b_back = obstacle_back_point(f, 1, ref)
    mat_front = f.mat_front_point(home)

    return {
        "sniff_then_dash": {
            "description": "① 闻嗅后冲远：慢走→停嗅→自然再起步→突然加速跑远→回摆",
            "script": [
                {"state": "WANDER", "dur": 2.0, "arg": {"angle": 0.22}},
                {"state": "SNIFF", "dur": 2.4, "arg": {}},
                {"state": "RESUME", "dur": 0.9, "arg": {"angle": 0.10}},
                {"state": "DASH", "dur": 2.2, "arg": {"angle": 0.02}},
                {"state": "WANDER", "dur": 2.2, "arg": {"angle": -0.25}},
                {"state": "CROSS_R", "dur": 1.8, "arg": {"angle": -1.05}},
                {"state": "SNIFF", "dur": 1.6, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.4}},
                {"state": "WANDER", "dur": 2.0, "arg": {"angle": 0.1}},
                {"state": "DASH", "dur": 1.7, "arg": {"angle": -0.15}},
                {"state": "SNIFF", "dur": 1.5, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.0}},
            ],
        },
        "edge_cross": {
            "description": "② 贴边横穿：左右连续横穿视场边缘，逼 G1 先转向",
            "script": [
                {"state": "WANDER", "dur": 1.6, "arg": {"angle": 0.15}},
                {"state": "CROSS_L", "dur": 2.3, "arg": {"angle": 1.15}},
                {"state": "CROSS_R", "dur": 2.1, "arg": {"angle": -1.15}},
                {"state": "SNIFF", "dur": 1.3, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.0}},
                {"state": "CROSS_L", "dur": 2.5, "arg": {"angle": 1.30}},
                {"state": "ARC", "dur": 2.6, "arg": {"side": 1}},
                {"state": "WANDER", "dur": 2.0, "arg": {"angle": -0.4}},
                {"state": "SNIFF", "dur": 1.4, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.2}},
                {"state": "CROSS_R", "dur": 2.2, "arg": {"angle": -1.20}},
            ],
        },
        "occlusion_return": {
            "description": "③ 遮挡后回来：穿过软障碍形成短时遮挡，再从原侧返回",
            "script": [
                {"state": "WANDER", "dur": 1.5, "arg": {"angle": 0.35}},
                {"state": "OCCLUDE_RUN", "dur": 3.4,
                 "arg": {"targets": [list(a_back), [3.6, 3.2]], "switch": 0.55, "speed": 0.95}},
                {"state": "WANDER", "dur": 1.6, "arg": {"angle": -0.2}},
                {"state": "SNIFF", "dur": 1.5, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": -0.3}},
                {"state": "OCCLUDE_RUN", "dur": 3.2,
                 "arg": {"targets": [list(b_back), [3.5, 3.0]], "switch": 0.55, "speed": 0.95}},
                {"state": "WANDER", "dur": 2.2, "arg": {"angle": 0.5}},
                {"state": "SNIFF", "dur": 1.4, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.0}},
            ],
        },
        "mat_approach": {
            "description": "④ 靠近地垫：进入禁入区缓冲区触发召回，车手驶离后恢复",
            "script": [
                {"state": "WANDER", "dur": 1.8, "arg": {"angle": 0.05}},
                {"state": "MAT_APPROACH", "dur": 3.6,
                 "arg": {"targets": [list(mat_front), [3.4, 3.1]], "switch": 0.58}},
                {"state": "WANDER", "dur": 1.6, "arg": {"angle": 0.3}},
                {"state": "SNIFF", "dur": 1.5, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.0}},
                {"state": "MAT_APPROACH", "dur": 3.6,
                 "arg": {"targets": [list(mat_front), [3.3, 3.4]], "switch": 0.58}},
                {"state": "WANDER", "dur": 2.0, "arg": {"angle": -0.25}},
                {"state": "SNIFF", "dur": 1.3, "arg": {}},
                {"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.1}},
            ],
        },
    }


def random_script(rng: np.random.Generator, duration: float) -> list[dict]:
    """按转移权重生成带持续时间的状态序列，SNIFF 后强制 RESUME。"""
    steps: list[dict] = []
    state = "WANDER"
    total = 0.0
    guard = 0
    while total < duration + 1.0 and guard < 200:
        guard += 1
        lo, hi = DURATION_RANGES[state]
        dur = float(rng.uniform(lo, hi))
        arg: dict[str, Any] = {}
        # WANDER / RESUME 用随机游走朝向；DASH / CROSS 用冻结的绝对角度
        if state in ("DASH", "CROSS_L", "CROSS_R"):
            arg["angle"] = float(rng.uniform(-0.9, 0.9))
        elif state == "ARC":
            arg["side"] = int(rng.choice([-1, 1]))
        elif state == "OCCLUDE_RUN":
            arg = {"index": int(rng.integers(0, 2)), "switch": float(rng.uniform(0.5, 0.65)),
                   "speed": float(rng.uniform(0.8, 1.0))}
        elif state == "MAT_APPROACH":
            arg = {"switch": float(rng.uniform(0.5, 0.65))}
        steps.append({"state": state, "dur": round(dur, 3), "arg": arg})
        total += dur
        choices = TRANSITION_WEIGHTS[state]
        names = [c[0] for c in choices]
        w = np.array([c[1] for c in choices], dtype=float)
        w /= w.sum()
        state = str(rng.choice(names, p=w))
    return steps


def _pad_script(script: list[dict], duration: float, rng: np.random.Generator) -> list[dict]:
    """把脚本补到指定时长，尾部用确定性 WANDER / SNIFF 循环。"""
    out = [dict(s) for s in script]
    total = sum(float(s["dur"]) for s in out)
    k = 0
    while total < duration:
        ang = float(rng.uniform(-0.8, 0.8))
        st = "SNIFF" if k % 4 == 3 else "WANDER"
        dur = 1.4 if st == "SNIFF" else 2.2
        out.append({"state": st, "dur": dur,
                    "arg": {} if st in ("SNIFF", "WANDER") else {"angle": round(ang, 3)}})
        if st == "SNIFF":
            out.append({"state": "RESUME", "dur": 0.8, "arg": {"angle": 0.0}})
            total += 0.8
        total += dur
        k += 1
    return out


# ----------------------------------------------------------------------------- 生成
def generate_trajectory(cfg: dict, name: str, seed: int, split: str,
                        script: list[dict] | None = None,
                        description: str = "") -> KTTrajectory:
    """逐帧积分生成一条轨迹；全程只用 default_rng(seed)，可完全复现。"""
    rng = np.random.default_rng(int(seed))
    f = Field(cfg)
    k = cfg["kt"]
    dt = float(cfg["sim"]["dt"])
    duration = float(cfg["sim"]["episode_seconds"])
    ref: Point = (float(cfg["start"]["g1"]["x"]), float(cfg["start"]["g1"]["y"]))
    pos: Point = (float(cfg["start"]["kt"]["x"]), float(cfg["start"]["kt"]["y"]))
    heading = float(cfg["start"]["kt"]["heading"])

    steps = script if script is not None else random_script(rng, duration)
    # 随机脚本里的 OCCLUDE_RUN / MAT_APPROACH 需要场地目标点，这里补全
    steps = _materialize_targets(steps, f, ref, pos)
    steps = _pad_script(steps, duration, rng)
    steps = _materialize_targets(steps, f, ref, pos)  # 补齐部分无需目标，但保持一致性

    n_frames = int(round(duration / dt)) + 1
    frames: list[KTFrame] = []
    speed = 0.0
    omega = 0.0
    wander_heading = heading
    last_wander_update = -1.0
    frozen_angle: float | None = None
    active_state = steps[0]["state"] if steps else "WANDER"

    # 预计算每个仿真帧属于哪个状态及状态内进度
    schedule: list[tuple[str, dict, float]] = []
    cursor = 0.0
    for s in steps:
        d = float(s["dur"])
        schedule.extend([(s["state"], s.get("arg", {}), 0.0)] * 0)  # 占位，下面逐帧展开
        end = cursor + d
        while len(schedule) < n_frames and (len(schedule) * dt) < end:
            prog = ((len(schedule) * dt) - cursor) / max(d, 1e-6)
            schedule.append((s["state"], s.get("arg", {}), max(0.0, min(1.0, prog))))
        cursor = end
        if len(schedule) >= n_frames:
            break
    while len(schedule) < n_frames:
        schedule.append(("WANDER", {"angle": 0.0}, 0.0))

    v_max = float(k["v_max"])
    speed_of = {
        "WANDER": float(k["v_wander"]), "SNIFF": 0.0,
        "RESUME": float(k["v_wander"]), "DASH": min(float(k["v_dash"]), v_max),
        "CROSS_L": float(k["v_cross"]), "CROSS_R": float(k["v_cross"]),
        "ARC": float(k["v_arc"]), "OCCLUDE_RUN": 0.9,
        "MAT_APPROACH": float(k["v_mat"]),
    }
    accel_max = float(k["accel_max"])
    decel_max = float(k["decel_max"])
    turn_rate = float(k["turn_rate_max"])
    turn_accel = float(k["turn_accel"])
    ramp_accel = float(k["v_wander"]) / max(float(k["sniff_resume_ramp"]), 0.1)

    for i in range(n_frames):
        t = round(i * dt, 6)
        state, arg, progress = schedule[i]
        if state != active_state:
            active_state = state
            frozen_angle = None  # 新状态重新决定方向

        # --- 目标朝向 ---
        target_h = _target_heading(state, arg, progress, pos, heading, wander_heading,
                                   ref, rng, frozen_angle)
        if frozen_angle is None and state in ("DASH", "CROSS_L", "CROSS_R", "WANDER"):
            frozen_angle = target_h
        # 慢走探索：每 0.6 s 更新一次随机游走朝向
        if state in ("WANDER", "RESUME") and t - last_wander_update >= 0.6:
            wander_heading = wrap_angle(heading + float(rng.uniform(-0.65, 0.65)))
            last_wander_update = t
        # [假设] 车手回归倾向：无明确目标点的状态下，离出发点太远会把车开回来，
        # 形成「区内折返 → 向外跑 → 返回」的活动区节奏，避免 KT 一路漂出场地。
        # DASH / OCCLUDE_RUN / MAT_APPROACH 有指定目标，豁免此约束。
        d_ref = math.hypot(pos[0] - ref[0], pos[1] - ref[1])
        if state not in ("DASH", "OCCLUDE_RUN", "MAT_APPROACH") and d_ref > 2.30:
            home_h = math.atan2(ref[1] - pos[1], ref[0] - pos[0])
            w = min(0.92, (d_ref - 2.30) / 1.40)
            target_h = wrap_angle(target_h + w * wrap_angle(home_h - target_h))
        # 边界软回正（最后一道约束）
        steer = f.boundary_steer(pos, float(k["boundary_soft"]))
        if steer is not None:
            target_h = wrap_angle(target_h + 0.75 * wrap_angle(steer - target_h))

        # --- 转向率 / 角加速度上限 ---
        desired_omega = max(-turn_rate, min(turn_rate, 2.6 * wrap_angle(target_h - heading)))
        omega += max(-turn_accel * dt, min(turn_accel * dt, desired_omega - omega))
        heading = wrap_angle(heading + omega * dt)

        # --- 加速度上限 / 自然再起步 ---
        target_v = speed_of.get(state, float(k["v_wander"]))
        if "speed" in arg:
            target_v = min(float(arg["speed"]), v_max)
        accel = ramp_accel if state == "RESUME" else accel_max
        speed += max(-decel_max * dt, min(accel * dt, target_v - speed))
        speed = max(0.0, min(speed, v_max))

        frames.append(KTFrame(t, pos[0], pos[1], heading, speed, state))

        # --- 位置积分（连续） ---
        nx = pos[0] + speed * math.cos(heading) * dt
        ny = pos[1] + speed * math.sin(heading) * dt
        lim = 0.22
        cx = max(lim, min(f.width - lim, nx))
        cy = max(lim, min(f.height - lim, ny))
        if cx != nx or cy != ny:
            speed *= 0.55
        pos = (cx, cy)

    return KTTrajectory(name=name, seed=int(seed), split=split, description=description,
                        dt=dt, frames=frames, script=steps,
                        start_g1=ref, start_kt=(float(cfg["start"]["kt"]["x"]),
                                                float(cfg["start"]["kt"]["y"])))


def _materialize_targets(steps: list[dict], f: Field, ref: Point,
                         home: Point) -> list[dict]:
    out = []
    for s in steps:
        d = dict(s)
        arg = dict(d.get("arg", {}))
        if d["state"] == "OCCLUDE_RUN" and "targets" not in arg:
            idx = int(arg.get("index", 0))
            back = obstacle_back_point(f, idx, ref)
            arg["targets"] = [list(back), [home[0] + 0.5, home[1] + 0.1]]
        if d["state"] == "MAT_APPROACH" and "targets" not in arg:
            arg["targets"] = [list(f.mat_front_point(home)),
                              [home[0] + 0.5, home[1] + 0.2]]
        d["arg"] = arg
        out.append(d)
    return out


def _target_heading(state: str, arg: dict, progress: float, pos: Point,
                    heading: float, wander_heading: float, ref: Point,
                    rng: np.random.Generator, frozen: float | None) -> float:
    radial = math.atan2(pos[1] - ref[1], pos[0] - ref[0])
    if "angle" in arg:
        base = float(arg["angle"])
    else:
        base = heading
    if state == "WANDER":
        return wander_heading if "angle" not in arg else base
    if state in ("SNIFF", "RESUME"):
        return heading if state == "SNIFF" else (base if "angle" in arg else wander_heading)
    if state == "DASH":
        away = radial + 0.10 * math.sin(4.0 * progress)
        return away if "angle" not in arg else base
    if state in ("CROSS_L", "CROSS_R"):
        if "angle" in arg:
            return base
        return radial + (math.pi / 2.0 if state == "CROSS_L" else -math.pi / 2.0)
    if state == "ARC":
        side = float(arg.get("side", 1.0))
        return radial + side * (math.pi / 2.0 + 1.05 * progress)
    if state in ("OCCLUDE_RUN", "MAT_APPROACH"):
        targets = arg.get("targets", [])
        if not targets:
            return heading
        idx = 0 if progress < float(arg.get("switch", 0.55)) else min(1, len(targets) - 1)
        tx, ty = float(targets[idx][0]), float(targets[idx][1])
        return math.atan2(ty - pos[1], tx - pos[0])
    return heading


# ----------------------------------------------------------------------------- 集合
def build_all(cfg: dict, save: bool = True) -> dict[str, KTTrajectory]:
    """四条固定演示 + 训练轨迹 + 留出（训练未见过）随机轨迹。"""
    out: dict[str, KTTrajectory] = {}
    base_seed = int(cfg["sim"]["seed"])
    demos = demo_scripts(cfg)
    for i, (name, spec) in enumerate(demos.items()):
        traj = generate_trajectory(cfg, name, base_seed + 100 + i, "demo",
                                   script=spec["script"], description=spec["description"])
        out[name] = traj
        if save:
            save_trajectory(traj, trajectory_path(name))
    for s in cfg["training"]["training_seeds"]:
        name = f"train_{int(s):04d}"
        traj = generate_trajectory(cfg, name, int(s), "train",
                                   description="训练用随机车手轨迹")
        out[name] = traj
        if save:
            save_trajectory(traj, trajectory_path(name))
    for s in cfg["training"]["holdout_seeds"]:
        name = f"holdout_{int(s):04d}"
        traj = generate_trajectory(cfg, name, int(s), "holdout",
                                   description="留出评估轨迹（训练未见过）")
        out[name] = traj
        if save:
            save_trajectory(traj, trajectory_path(name))
    if save:
        index = {k: {"seed": v.seed, "split": v.split, "description": v.description,
                     "file": f"{k}.json", "duration": v.duration}
                 for k, v in out.items()}
        (TRAJ_DIR / "index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_all() -> dict[str, KTTrajectory]:
    out = {}
    for p in sorted(TRAJ_DIR.glob("*.json")):
        if p.name == "index.json":
            continue
        traj = load_trajectory(p)
        out[traj.name] = traj
    return out


def ensure_trajectories(cfg: dict | None = None, force: bool = False) -> dict[str, KTTrajectory]:
    """脚本入口统一调用：轨迹缺失或不足时按固定种子重新生成。"""
    if cfg is None:
        from .config import load_config
        cfg = load_config()
    trajs = load_all()
    if force or len(trajs) < 4:
        trajs = build_all(cfg)
    return trajs
