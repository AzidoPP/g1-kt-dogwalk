"""回合指标累计：可见时间、超绳长、丢失后重获、碰撞、绕身、无谓移动等。

时间类指标按仿真步 dt 累计；事件类按上升沿计数。所有事件同时写入
带时间戳的事件日志，供界面标注与回放复现。
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field


@dataclass
class MetricSample:
    t: float
    dt: float
    seen: bool
    reliable: bool
    edge: bool
    bearing: float
    distance: float
    comfort: bool
    overrun: bool
    overrun_rising: bool
    wrap_rising: bool
    recall: bool
    recall_rising: bool
    kt_in_mat: bool
    collision: str | None
    v: float
    omega: float
    action: int
    blocked: bool
    reward_terms: dict


METRIC_LABELS = {
    "visible_ratio": "可见时间占比",
    "overrun_count": "超绳长次数",
    "overrun_time": "超绳长累计时长 (s)",
    "reacquire_mean": "丢失后重获时间 (s)",
    "collision_count": "碰撞次数",
    "wrap_count": "绕身次数",
    "idle_move_time_in_comfort": "舒适区内 G1 无谓移动 (s)",
    "idle_move_ratio_in_comfort": "舒适区内无谓移动占比",
    "standstill_ratio": "站桩时间占比（刷分检查）",
    "spin_ratio": "旋转时间占比（刷分检查）",
    "action_switches": "动作切换次数",
    "shield_blocks": "限制层拦截次数",
    "recall_count": "召回触发次数",
    "total_reward": "累计奖励",
}


class EpisodeMetrics:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.total_time = 0.0
        self.visible_time = 0.0
        self.comfort_time = 0.0
        self.overrun_time = 0.0
        self.overrun_count = 0
        self.loss_events = 0
        self.lost_since: float | None = None
        self.reacquire_times: list[float] = []
        self.collision_count = 0
        self.wrap_count = 0
        self.recall_count = 0
        self.idle_move_time_in_comfort = 0.0
        self.standstill_time = 0.0
        self.spin_time = 0.0
        self.action_switches = 0
        self.shield_blocks = 0
        self.reward_totals: dict[str, float] = {}
        self.events: list[dict] = []
        self.new_events: list[dict] = []
        self.prev_seen = True
        self.prev_edge = False
        self.prev_collision: str | None = None
        self.prev_action = 0
        self.first_step = True

    def _emit(self, t: float, kind: str, detail: str) -> None:
        e = {"t": round(t, 2), "kind": kind, "detail": detail}
        self.events.append(e)
        self.new_events.append(e)

    def update_substep(self, s: MetricSample) -> None:
        self.total_time += s.dt
        if s.seen:
            self.visible_time += s.dt
        if s.comfort:
            self.comfort_time += s.dt
            if abs(s.v) > 0.05:
                self.idle_move_time_in_comfort += s.dt
        if s.overrun:
            self.overrun_time += s.dt
        if s.v < 0.03 and abs(s.omega) < 0.05:
            self.standstill_time += s.dt
        if s.action in (1, 2):
            self.spin_time += s.dt
        if s.kt_in_mat:
            pass  # 召回由上升沿计数

        if not self.first_step:
            if s.action != self.prev_action:
                self.action_switches += 1
        self.prev_action = s.action
        # 限制层拦截按「决策步」计数，由 env 在决策末统一累加，避免子步放大 4 倍

        # --- 事件边沿 ---
        if self.prev_seen and not s.seen:
            self.loss_events += 1
            self.lost_since = s.t
            self._emit(s.t, "loss", "目标丢失")
        elif not self.prev_seen and s.seen:
            if self.lost_since is not None:
                self.reacquire_times.append(round(s.t - self.lost_since, 3))
                self._emit(s.t, "reacquire", f"重新看见 · 用时 {s.t - self.lost_since:.2f}s")
            else:
                self._emit(s.t, "reacquire", "重新看见")
            self.lost_since = None
        self.prev_seen = s.seen

        if s.seen and s.edge and not self.prev_edge:
            self._emit(s.t, "edge", "贴边 · 目标逼近视场边缘")
        self.prev_edge = bool(s.seen and s.edge)

        if s.overrun_rising:
            self.overrun_count += 1
            self._emit(s.t, "overrun", f"超绳长 · d={s.distance:.2f}m")
        if s.wrap_rising:
            self.wrap_count += 1
            self._emit(s.t, "wrap", "绕身 · KT 进入机体侧后方（评分事件）")
        if s.recall_rising:
            self.recall_count += 1
            self._emit(s.t, "recall", "召回 · KT 接近禁入区地垫")
        if s.collision is not None and s.collision != self.prev_collision:
            self.collision_count += 1
            self._emit(s.t, "collision", f"碰撞 · {s.collision}")
        self.prev_collision = s.collision

        for k, v in s.reward_terms.items():
            self.reward_totals[k] = self.reward_totals.get(k, 0.0) + float(v)
        self.first_step = False

    def add_reward_terms(self, terms: dict) -> None:
        for k, v in terms.items():
            self.reward_totals[k] = self.reward_totals.get(k, 0.0) + float(v)

    def drain_events(self) -> list[dict]:
        out = list(self.new_events)
        self.new_events.clear()
        return out

    def snapshot(self) -> dict:
        tt = max(self.total_time, 1e-6)
        return {
            "total_time": round(self.total_time, 3),
            "visible_time": round(self.visible_time, 3),
            "visible_ratio": round(self.visible_time / tt, 4),
            "comfort_time": round(self.comfort_time, 3),
            "overrun_time": round(self.overrun_time, 3),
            "overrun_count": self.overrun_count,
            "loss_events": self.loss_events,
            "reacquire_mean": (round(sum(self.reacquire_times) / len(self.reacquire_times), 3)
                               if self.reacquire_times else None),
            "reacquire_max": (round(max(self.reacquire_times), 3)
                              if self.reacquire_times else None),
            "reacquire_times": list(self.reacquire_times),
            "collision_count": self.collision_count,
            "wrap_count": self.wrap_count,
            "recall_count": self.recall_count,
            "idle_move_time_in_comfort": round(self.idle_move_time_in_comfort, 3),
            "idle_move_ratio_in_comfort": round(
                self.idle_move_time_in_comfort / max(self.comfort_time, 1e-6), 4),
            "standstill_ratio": round(self.standstill_time / tt, 4),
            "spin_ratio": round(self.spin_time / tt, 4),
            "action_switches": self.action_switches,
            "shield_blocks": self.shield_blocks,
            "total_reward": round(sum(v for k, v in self.reward_totals.items()
                                      if k != "total"), 3),
            "reward_terms": {k: round(v, 3) for k, v in self.reward_totals.items()},
            "events": list(self.events),
        }


def aggregate(snapshots: list[dict]) -> dict:
    """多条留出轨迹的汇总：比率取均值，计数/时长取均值并给出总和。"""
    keys = ["visible_ratio", "overrun_count", "overrun_time", "reacquire_mean",
            "collision_count", "wrap_count", "idle_move_time_in_comfort",
            "idle_move_ratio_in_comfort", "standstill_ratio", "spin_ratio",
            "action_switches", "shield_blocks", "total_reward"]
    out: dict = {"n_episodes": len(snapshots)}
    for k in keys:
        vals = [s[k] for s in snapshots if s.get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
        out[f"{k}_sum"] = round(sum(vals), 3) if vals else None
    # 分项奖励均值
    terms: dict[str, list[float]] = {}
    for s in snapshots:
        for k, v in s.get("reward_terms", {}).items():
            terms.setdefault(k, []).append(v)
    out["reward_terms_mean"] = {k: round(sum(v) / len(v), 3) for k, v in terms.items()}
    return out
