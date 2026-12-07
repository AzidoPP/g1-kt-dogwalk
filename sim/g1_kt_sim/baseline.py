"""规则基线：带迟滞的「舒适区等待 → 贴边先转向 → 跑远再跟进 → 进入舒适区后停」。

与 PPO 完全对称：只看模拟传感器字段（SensorView），经过同一个 ActionShield，
在同一个 Gymnasium 环境里播放同一条 KT 轨迹。
"""
from __future__ import annotations

from dataclasses import dataclass

from .g1_dynamics import (ACTION_FORWARD_LOW, ACTION_STOP, ACTION_TURN_LEFT,
                          ACTION_TURN_RIGHT, ACTION_WAIT)


@dataclass
class SensorView:
    """策略可见的传感器快照；不含 KT 真实位置、行为状态或未来轨迹。"""
    t: float
    seen: bool
    bearing: float
    distance: float
    distance_valid: bool
    obs_age: float
    clearance: float
    clearance_hit: str
    v: float

    @classmethod
    def from_info(cls, info: dict) -> "SensorView":
        return cls(
            t=float(info["t"]), seen=bool(info["visible"]),
            bearing=float(info["bearing"]),
            distance=float(info["distance_measured"]),
            distance_valid=bool(info["distance_valid"]),
            obs_age=float(info["obs_age"]),
            clearance=float(info["clearance"]),
            clearance_hit=str(info["clearance_hit"]),
            v=float(info["g1"].v),
        )


class RuleBaseline:
    def __init__(self, cfg: dict):
        self.b = dict(cfg["baseline"])
        self.max_age = float(cfg["shield"]["max_obs_age"])
        self.comfort_min = float(cfg["leash"]["comfort_min"])
        self.wrap_bearing = float(cfg["leash"]["wrap_bearing"])
        self.reset()

    def reset(self) -> None:
        self.mode = "WAIT"          # WAIT / FOLLOW
        self.settle_timer = 0.0
        self.dt_dec = 0.2
        self.decisions: dict[str, int] = {}
        self.last_action = ACTION_WAIT

    def predict(self, info: dict) -> int:
        s = SensorView.from_info(info)
        b = self.b
        stale = s.obs_age > self.max_age * 0.8

        # P0 找车与丢失：静止，撤销行走意图
        if not s.seen or stale or not s.distance_valid:
            self.mode = "WAIT"
            self.settle_timer = 0.0
            return self._pick(ACTION_STOP, "lost")

        # P0 防绕绳：目标已到侧后方，方向不确定则停住
        if abs(s.bearing) > self.wrap_bearing:
            return self._pick(ACTION_STOP, "wrap")

        # 贴边先转向：舒适区等待时目标逼近视场边缘，先原地对正（不前进）
        if self.mode == "WAIT" and abs(s.bearing) > float(b["edge_band"]):
            a = ACTION_TURN_LEFT if s.bearing > 0 else ACTION_TURN_RIGHT
            return self._pick(a, "edge_align")
        # 「先转向再前进」：方位偏差大时原地对正
        if abs(s.bearing) > float(b["align_band"]):
            a = ACTION_TURN_LEFT if s.bearing > 0 else ACTION_TURN_RIGHT
            return self._pick(a, "align")

        d = s.distance
        # 迟滞：启动门限 > 恢复门限
        if d > float(b["follow_start"]):
            self.mode = "FOLLOW"
            self.settle_timer = 0.0
        elif self.mode == "FOLLOW" and d < float(b["follow_stop"]):
            self.settle_timer += self.dt_dec
            if self.settle_timer >= float(b["settle_hold"]):
                self.mode = "WAIT"
                self.settle_timer = 0.0
        else:
            self.settle_timer = 0.0

        if self.mode == "FOLLOW":
            return self._pick(ACTION_FORWARD_LOW, "follow")
        return self._pick(ACTION_WAIT, "wait")

    def _pick(self, action: int, reason: str) -> int:
        self.decisions[reason] = self.decisions.get(reason, 0) + 1
        self.last_action = action
        return action
