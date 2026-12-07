"""唯一运动出口：规则基线与 PPO 共用的动作限制层。

PRD 第 3 节 P0、第 4 节「唯一运动出口复核接管、净空和新鲜度」：
观测过期、方向受阻或距离无效时禁止继续前进，并记录限制原因。
转向（原地小角度搜索）与停步始终允许。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field as dc_field

from .g1_dynamics import ACTION_FORWARD_LOW, ACTION_STOP, ACTION_NAMES_EN


@dataclass
class ShieldContext:
    t: float
    seen: bool
    obs_age: float
    distance_valid: bool
    clearance: float
    clearance_hit: str
    kt_in_mat: bool = False
    takeover: bool = False


@dataclass
class ShieldDecision:
    action: int
    original: int
    blocked: bool
    reasons: list[str] = dc_field(default_factory=list)

    @property
    def reason_text(self) -> str:
        return " / ".join(self.reasons) if self.reasons else "—"


class ActionShield:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.s = cfg["shield"]
        self.block_counts: Counter[str] = Counter()
        self.n_total = 0
        self.n_blocked = 0
        self.last_reason = "—"

    def reset(self) -> None:
        self.block_counts.clear()
        self.n_total = 0
        self.n_blocked = 0
        self.last_reason = "—"

    def apply(self, action: int, ctx: ShieldContext) -> ShieldDecision:
        self.n_total += 1
        reasons: list[str] = []
        safe = int(action)

        if ctx.takeover:
            # 人工接管：撤权后不得再产生新的自主速度命令
            reasons.append("人工接管 · 运动许可撤销")
            safe = ACTION_STOP

        if safe == ACTION_FORWARD_LOW:
            if not ctx.seen:
                reasons.append("目标丢失 · 禁止继续前进")
                safe = ACTION_STOP
            elif ctx.obs_age > float(self.s["max_obs_age"]):
                reasons.append(f"观测过期 {ctx.obs_age:.2f}s · 禁止继续前进")
                safe = ACTION_STOP
            elif not ctx.distance_valid:
                reasons.append("距离无效 · 禁止继续前进")
                safe = ACTION_STOP
            elif ctx.clearance_hit == "mat" and ctx.clearance < float(self.s["min_clearance_mat"]):
                reasons.append(f"禁入区方向受阻 · 净空 {ctx.clearance:.2f}m")
                safe = ACTION_STOP
            elif ctx.clearance < float(self.s["min_clearance"]):
                reasons.append(f"方向受阻 · 净空 {ctx.clearance:.2f}m")
                safe = ACTION_STOP
            elif ctx.kt_in_mat:
                reasons.append("召回 · 等待车手驶离")
                safe = ACTION_STOP

        blocked = safe != int(action) or bool(reasons)
        if blocked:
            self.n_blocked += 1
            for r in reasons:
                self.block_counts[r.split(" · ")[0]] += 1
        self.last_reason = " / ".join(reasons) if reasons else "—"
        return ShieldDecision(safe, int(action), blocked, reasons)

    def summary(self) -> dict:
        return {
            "total": self.n_total,
            "blocked": self.n_blocked,
            "block_rate": (self.n_blocked / self.n_total) if self.n_total else 0.0,
            "by_reason": dict(self.block_counts),
        }
