"""虚拟牵引绳：舒适距离带、松弛/拉紧、超绳长失败事件、绕身风险估计。

关键约束（PRD 第 3 节）：KT 轨迹照常播放，**绝不把 KT 位置截在绳长上**；
超出有效绳长只计为失败事件，由评分与界面呈现。

绕身有两层，严格分开：
  * wrap_risk —— 策略可见的风险信号，只用检测方位历史估计
                 （目标逼近视场边缘 + 相对方位持续同向变化 = 可能绕背）；
  * wrap_rising —— 评分事件，用 KT 真实方位判断是否真的进入机体侧后方，
                   真实位置只供仿真与评分，不进入 observation。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .geometry import Field, Point, wrap_angle


@dataclass
class LeashState:
    distance: float
    slack: float
    tension: float          # 0 松弛 → 1 接近拉紧
    comfort: bool
    overrun: bool
    overrun_rising: bool    # 本步是否新进入超绳长
    wrap_risk: bool         # 传感器侧风险（可能绕背）
    wrap_rising: bool       # 评分类：目标实际进入侧后方且持续变化
    wrap_true: bool         # 目标当前在机体侧后方
    recall: bool            # KT 进入禁入区缓冲区
    recall_rising: bool
    mat_enter: bool         # KT 真正压到地垫
    bearing: float
    kt_pos: Point


class LeashModel:
    def __init__(self, cfg: dict, field: Field):
        self.cfg = cfg
        self.l = cfg["leash"]
        self.field = field
        self.edge_band = (math.radians(float(cfg["camera"]["hfov_deg"])) / 2.0
                          * float(cfg["camera"]["edge_ratio"]))
        self.bearing_hist: deque[tuple[float, float]] = deque()
        self.true_hist: deque[tuple[float, float]] = deque()
        self.prev_overrun = False
        self.prev_wrap = False
        self.prev_recall = False
        self.wrap_since: float | None = None

    def reset(self) -> None:
        self.bearing_hist.clear()
        self.true_hist.clear()
        self.prev_overrun = False
        self.prev_wrap = False
        self.prev_recall = False
        self.wrap_since = None

    @staticmethod
    def _drift(hist: deque[tuple[float, float]], t: float, window: float) -> tuple[float, bool, float]:
        while hist and hist[0][0] < t - window:
            hist.popleft()
        diffs = [wrap_angle(hist[i][1] - hist[i - 1][1]) for i in range(1, len(hist))]
        drift = sum(diffs)
        persistent = (len(diffs) >= 3
                      and (all(x > 0 for x in diffs[-3:]) or all(x < 0 for x in diffs[-3:])))
        last = hist[-1][1] if hist else 0.0
        return drift, persistent, last

    def update(self, t: float, g1: Point, kt: Point, bearing_obs: float,
               bearing_true: float, seen: bool) -> LeashState:
        L = float(self.l["length"])
        d = math.hypot(kt[0] - g1[0], kt[1] - g1[1])
        slack = L - d
        tension = min(1.0, max(0.0, 1.0 - slack / max(float(self.l["slack_ref"]), 0.1)))
        comfort = float(self.l["comfort_min"]) <= d <= float(self.l["comfort_max"])
        overrun = d > L
        overrun_rising = overrun and not self.prev_overrun
        self.prev_overrun = overrun

        window = float(self.l["wrap_window"])
        thr = float(self.l["wrap_rate_threshold"]) * window

        # --- 传感器侧风险：只在可见时累积检测方位 ---
        if seen:
            self.bearing_hist.append((t, bearing_obs))
        drift, persistent, last_b = self._drift(self.bearing_hist, t, window)
        wrap_risk = bool(seen and abs(last_b) > self.edge_band
                         and abs(drift) > thr and persistent)

        # --- 评分类绕身：KT 真实方位进入侧后方且持续变化 ---
        self.true_hist.append((t, bearing_true))
        tdrift, tpersistent, last_true = self._drift(self.true_hist, t, window)
        wrap_true = abs(last_true) > float(self.l["wrap_bearing"])
        wrap_active = bool(wrap_true and abs(tdrift) > thr and tpersistent)
        if wrap_active:
            if self.wrap_since is None:
                self.wrap_since = t
        else:
            self.wrap_since = None
        confirmed = wrap_active and self.wrap_since is not None and t - self.wrap_since >= 0.2
        wrap_rising = confirmed and not self.prev_wrap
        self.prev_wrap = confirmed

        recall = self.field.in_mat(kt, float(self.field.mat_buffer))
        recall_rising = recall and not self.prev_recall
        self.prev_recall = recall
        mat_enter = self.field.in_mat(kt, 0.0)

        return LeashState(
            distance=d, slack=slack, tension=tension, comfort=comfort,
            overrun=overrun, overrun_rising=overrun_rising,
            wrap_risk=wrap_risk, wrap_rising=wrap_rising, wrap_true=wrap_true,
            recall=recall, recall_rising=recall_rising, mat_enter=mat_enter,
            bearing=bearing_obs, kt_pos=kt,
        )
