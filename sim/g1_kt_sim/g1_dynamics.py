"""G1 平面运动学：位姿 (x, y, yaw)、起步等待、加减速、转向率上限、停车惯性。

首版「先转向再前进」：转向过程中前进被抑制；侧移参数保留但默认不启用，
便于以后换入真机实测值（PRD 第 2、5 节）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import Field, Point, wrap_angle

# 离散动作（规则与 PPO 共用同一动作空间 / 同一动作限制层）
ACTION_WAIT = 0
ACTION_TURN_LEFT = 1
ACTION_TURN_RIGHT = 2
ACTION_FORWARD_LOW = 3
ACTION_STOP = 4
ACTION_NAMES = ("等待", "左转", "右转", "低速前进", "停步")
ACTION_NAMES_EN = ("WAIT", "TURN_LEFT", "TURN_RIGHT", "FORWARD_LOW", "STOP")
N_ACTIONS = 5


@dataclass
class MotionCommand:
    v_target: float = 0.0
    omega_target: float = 0.0
    lateral_target: float = 0.0
    brake: bool = False
    name: str = "WAIT"


@dataclass
class G1State:
    x: float
    y: float
    yaw: float
    v: float = 0.0            # 前向速度 m/s
    omega: float = 0.0        # 实际角速度 rad/s（左正）
    lateral_v: float = 0.0
    t: float = 0.0
    startup_timer: float = 0.0   # 连续前进命令已等待的时间
    braking_since: float | None = None
    last_settle_time: float | None = None
    mode: str = "idle"           # idle / starting / moving / turning / stopping
    last_command: str = "WAIT"

    @property
    def pose(self) -> Point:
        return (self.x, self.y)

    @property
    def stopped(self) -> bool:
        return abs(self.v) < 0.03 and abs(self.omega) < 0.05


def command_for(action: int, cfg: dict) -> MotionCommand:
    """把离散动作翻译成运动意图；所有意图都必须经过 ActionShield。"""
    g = cfg["g1"]
    if action == ACTION_TURN_LEFT:
        return MotionCommand(0.0, float(g["yaw_rate_max"]), 0.0, False, "TURN_LEFT")
    if action == ACTION_TURN_RIGHT:
        return MotionCommand(0.0, -float(g["yaw_rate_max"]), 0.0, False, "TURN_RIGHT")
    if action == ACTION_FORWARD_LOW:
        return MotionCommand(float(g["v_low"]), 0.0, 0.0, False, "FORWARD_LOW")
    if action == ACTION_STOP:
        return MotionCommand(0.0, 0.0, 0.0, True, "STOP")
    return MotionCommand(0.0, 0.0, 0.0, False, "WAIT")


class G1Dynamics:
    def __init__(self, cfg: dict, field: Field | None = None):
        self.cfg = cfg
        self.g = cfg["g1"]
        self.field = field

    def reset(self) -> G1State:
        s = self.cfg["start"]["g1"]
        return G1State(x=float(s["x"]), y=float(s["y"]), yaw=float(s["yaw"]))

    def step(self, st: G1State, cmd: MotionCommand, dt: float) -> dict:
        """推进一个仿真步（0.05 s），原地修改 st，返回诊断信息。"""
        g = self.g
        v_max = float(g["v_max"])
        yaw_rate = float(g["yaw_rate_max"])
        eps = float(g["stop_speed_eps"])
        accel = v_max / max(float(g["accel_time"]), 0.05)
        stop_time = float(g["brake_time"] if cmd.brake else g["stop_time"])
        decel = v_max / max(stop_time, 0.05)

        # --- 起步等待：从静止发出前进命令后需连续等待 startup_delay ---
        if cmd.v_target > 0.0:
            if st.v < eps:
                st.startup_timer = min(st.startup_timer + dt, float(g["startup_delay"]))
            else:
                st.startup_timer = float(g["startup_delay"])
        else:
            st.startup_timer = 0.0
        pending = cmd.v_target > 0.0 and st.startup_timer < float(g["startup_delay"]) - 1e-9
        v_eff = 0.0 if pending else cmd.v_target

        # --- 首版「先转向再前进」：仍在转向时抑制前进 ---
        if (bool(g.get("turn_then_forward", True)) and v_eff > 0.0
                and abs(st.omega) > float(g["align_omega_gate"])):
            v_eff *= 0.25

        # --- 线速度：加 / 减速度上限 ---
        if v_eff > st.v:
            st.v = min(v_eff, st.v + accel * dt)
        else:
            st.v = max(v_eff, st.v - decel * dt)
        st.v = max(0.0, min(st.v, v_max))

        # --- 角速度：转向率与角加速度上限 ---
        omega_t = max(-yaw_rate, min(yaw_rate, cmd.omega_target))
        yaw_accel = float(g["yaw_accel"])
        st.omega += max(-yaw_accel * dt, min(yaw_accel * dt, omega_t - st.omega))
        st.omega = max(-yaw_rate, min(yaw_rate, st.omega))

        # --- 侧移（参数可配置，首版策略不产生侧移命令） ---
        lat_cap = min(float(g["lateral_v_max"]), float(g["lateral_ratio"]) * v_max)
        lat_t = max(-lat_cap, min(lat_cap, cmd.lateral_target))
        st.lateral_v += max(-accel * dt, min(accel * dt, lat_t - st.lateral_v))

        # --- 位置积分；机体左向 = yaw + 90° ---
        c, s = math.cos(st.yaw), math.sin(st.yaw)
        nx = st.x + (st.v * c - st.lateral_v * s) * dt
        ny = st.y + (st.v * s + st.lateral_v * c) * dt
        st.yaw = wrap_angle(st.yaw + st.omega * dt)

        collision = None
        if self.field is not None:
            collision = self.field.collision((nx, ny))
        if collision:
            # 碰撞：位置回退、速度归零，事件交给环境计数
            st.v = 0.0
            st.lateral_v = 0.0
        else:
            st.x, st.y = nx, ny

        st.t += dt
        st.last_command = cmd.name

        # --- 实际停稳耗时：从发出停步/等待到 |v| < eps ---
        new_settle: float | None = None
        if cmd.v_target > 0.0:
            st.braking_since = None
        elif st.braking_since is None and st.v > eps:
            st.braking_since = st.t
        if st.v <= eps and st.braking_since is not None:
            st.last_settle_time = st.t - st.braking_since
            new_settle = st.last_settle_time   # 只在「本次真正停稳」时返回
            st.braking_since = None

        if pending:
            st.mode = "starting"
        elif st.v > eps:
            st.mode = "moving"
        elif abs(st.omega) > 0.08:
            st.mode = "turning"
        elif st.v > 0.0 or st.braking_since is not None:
            st.mode = "stopping"
        else:
            st.mode = "idle"

        return {
            "v": st.v, "omega": st.omega, "collision": collision,
            "settle_time": new_settle, "startup_pending": pending,
            "mode": st.mode, "lateral_v": st.lateral_v,
        }
