"""分项奖励：每项单独记账，便于检查策略有没有靠「一直站住」或「一直旋转」刷分。

正奖励：舒适区内自由探索、保持可见、牵引绳松弛、距离缩短。
负奖励：超绳长、碰撞、绕身风险、目标丢失期间继续行走、频繁起停、
        该跟不跟（站桩）、连续旋转（转圈）、KT 进入禁入区。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardContext:
    dt_dec: float
    seen: bool
    obs_age: float
    comfort: bool
    distance: float
    true_distance: float    # 仅评分可用的真实距离（用于堵站桩刷分漏洞）
    prev_distance: float
    slack: float
    leash_len: float
    overrun: bool
    overrun_rising: bool
    collision_rising: bool
    wrap_risk: bool
    wrap_rising: bool
    v: float
    action: int
    prev_action: int
    spin_count: int
    kt_in_mat: bool
    obs_stale: bool


class RewardShaper:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.w = dict(cfg["reward"])
        self.dt = float(cfg["sim"]["decision_period"])
        self.totals: dict[str, float] = {}

    def reset(self) -> None:
        self.totals = {}

    def step(self, c: RewardContext) -> tuple[float, dict[str, float]]:
        w = self.w
        dt = self.dt if w.get("dt_scale", True) else 1.0
        terms: dict[str, float] = {}

        # --- 正奖励 ---
        terms["comfort_free"] = w["comfort_free"] * dt if (c.comfort and c.seen and c.v < 0.05) else 0.0
        terms["visible"] = w["visible"] * dt if c.seen else 0.0
        terms["slack"] = w["slack"] * dt * max(0.0, min(1.0, c.slack / max(c.leash_len, 0.1)))
        progress = c.prev_distance - c.distance
        terms["follow_progress"] = (w["follow_progress"] * max(0.0, progress)
                                    if (c.seen and c.distance > float(self.cfg["leash"]["comfort_max"])
                                        and progress > 0.0) else 0.0)

        # --- 安全惩罚 ---
        terms["overrun_step"] = w["overrun_step"] * dt if c.overrun else 0.0
        terms["overrun_event"] = w["overrun_event"] if c.overrun_rising else 0.0
        terms["collision_event"] = w["collision_event"] if c.collision_rising else 0.0
        terms["wrap_risk"] = w["wrap_risk"] * dt if c.wrap_risk else 0.0
        terms["wrap_event"] = w["wrap_event"] if c.wrap_rising else 0.0
        terms["mat_entry"] = w["mat_entry"] * dt if c.kt_in_mat else 0.0

        # --- 行为约束 ---
        terms["walk_while_lost"] = (w["walk_while_lost"] * dt
                                    if (c.v > 0.05 and (not c.seen or c.obs_stale)) else 0.0)
        terms["action_switch"] = w["action_switch"] if c.action != c.prev_action else 0.0
        comfort_max = float(self.cfg["leash"]["comfort_max"])
        if w.get("idle_exploit_true_distance", False):
            # v2：判定只看「KT 是否真的远」与「G1 是否真的没动」，与可见性无关。
            # 否则策略把目标转出视野就能绕过该惩罚（首轮实测中确实发生）。
            idle_cond = c.v < 0.05 and c.true_distance > comfort_max
        else:
            idle_cond = c.seen and c.v < 0.05 and c.distance > comfort_max
        terms["idle_exploit"] = w["idle_exploit"] * dt if idle_cond else 0.0
        terms["spin_exploit"] = (w["spin_exploit"] * dt
                                 if c.spin_count >= int(w["spin_window"]) else 0.0)

        total = float(sum(terms.values()))
        for k, v in terms.items():
            self.totals[k] = self.totals.get(k, 0.0) + float(v)
        self.totals["total"] = self.totals.get("total", 0.0) + total
        return total, terms

    def summary(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.totals.items()}
