"""G1 头部 RGB 视锥的模拟观测。

只输出策略能看到的数据：是否看见 KT、相对方位、距离及其有效性、
观测年龄、最近几步观测。真实 KT 位置仅保存在 Detection.kt_xy 里，
供仿真、评分和可视化使用，**不进入 observation**。

延迟用「历史世界帧」实现：到达的画面是 obs_delay 秒前的 G1 位姿与 KT 位置，
因此 G1 转身后看到的仍是旧方位，和真机链路更接近。
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import Field, Point, wrap_angle


@dataclass
class Detection:
    t_arrival: float
    t_capture: float
    seen: bool
    bearing: float          # rad，机体坐标，左正；不可见时为 0
    distance: float         # m；不可见时为 0
    distance_valid: bool    # 对齐深度有效性独立标志
    depth_ratio: float      # 有效深度像素占比的模拟量
    reason: str             # in_view / near_blind / occluded / out_of_range / outside_fov / dropped
    edge: bool              # 目标是否逼近视场边缘
    kt_xy: Point            # 真实 KT 位置（仅仿真 / 评分 / 渲染用）
    blocked_by: str | None = None

    @property
    def reliable(self) -> bool:
        return self.seen and self.distance_valid


class Camera:
    def __init__(self, cfg: dict, field: Field, rng: np.random.Generator):
        self.cfg = cfg
        self.c = cfg["camera"]
        self.field = field
        self.rng = rng
        self.half_fov = math.radians(float(self.c["hfov_deg"])) / 2.0
        self.frames: list[tuple] = []
        self.frame_ts: list[float] = []
        self.history: deque[Detection] = deque(maxlen=int(self.c["history_len"]))
        self.last_reliable_t = 0.0
        self.last_detection: Detection | None = None
        self.n_frames_seen = 0
        self.n_frames_total = 0

    def reset(self, t0: float = 0.0) -> None:
        self.frames.clear()
        self.frame_ts.clear()
        self.history.clear()
        # 用空检测填满历史，保证观测形状固定
        empty = Detection(t0, t0, False, 0.0, 0.0, False, 0.0, "no_frame", False, (0.0, 0.0))
        for _ in range(int(self.c["history_len"])):
            self.history.append(empty)
        self.last_reliable_t = t0
        self.last_detection = empty
        self.n_frames_seen = 0
        self.n_frames_total = 0

    def push_world_frame(self, t: float, g1_x: float, g1_y: float,
                         g1_yaw: float, kt: Point) -> None:
        """每个仿真步记录一帧世界状态，供延迟观测取用。"""
        self.frame_ts.append(t)
        self.frames.append((g1_x, g1_y, g1_yaw, kt[0], kt[1]))
        if len(self.frames) > 400:
            self.frame_ts.pop(0)
            self.frames.pop(0)

    def sense(self, t_now: float) -> Detection:
        """生成 t_now 时刻「到达」的一帧检测。"""
        delay = float(self.c["obs_delay"])
        t_cap = max(0.0, t_now - delay)
        if not self.frames:
            d = Detection(t_now, t_cap, False, 0.0, 0.0, False, 0.0,
                          "no_frame", False, (0.0, 0.0))
            self.last_detection = d
            return d
        idx = max(0, bisect.bisect_right(self.frame_ts, t_cap) - 1)
        gx, gy, gyaw, kx, ky = self.frames[idx]
        dx, dy = kx - gx, ky - gy
        raw_d = math.hypot(dx, dy)
        raw_b = wrap_angle(math.atan2(dy, dx) - gyaw)

        seen = True
        reason = "in_view"
        blocked = None
        if raw_d < float(self.c["near_blind"]):
            seen, reason = False, "near_blind"
        elif raw_d > float(self.c["max_range"]):
            seen, reason = False, "out_of_range"
        elif abs(raw_b) > self.half_fov:
            seen, reason = False, "outside_fov"
        else:
            blocked = self.field.blocking_obstacle((gx, gy), (kx, ky))
            if blocked is not None:
                seen, reason = False, "occluded"
            elif self.rng.random() < float(self.c["drop_prob"]):
                seen, reason = False, "dropped"

        edge = abs(raw_b) >= float(self.c["edge_ratio"]) * self.half_fov
        bearing = 0.0
        distance = 0.0
        distance_valid = False
        depth_ratio = 0.0
        if seen:
            bearing = raw_b + float(self.rng.normal(0.0, float(self.c["bearing_sigma"])))
            distance = max(0.0, raw_d + float(self.rng.normal(0.0, float(self.c["distance_sigma"]))))
            # 深度缺失：基础概率 + 视场边缘 / 远距离额外缺失。
            # 无可靠深度时保留检测（seen=True），只把距离标为无效。
            miss = float(self.c["depth_missing_prob"])
            if edge:
                miss += float(self.c["depth_missing_edge_boost"])
            if raw_d > float(self.c["depth_max_range"]):
                miss += 0.35
            if abs(raw_b) > 0.90 * self.half_fov:
                miss += float(self.c["depth_missing_edge_boost"]) * 0.5
            depth_valid = (self.rng.random() >= miss
                           and raw_d <= float(self.c["depth_max_range"]))
            distance_valid = bool(depth_valid)
            depth_ratio = float(np.clip(1.0 - miss, 0.0, 1.0))
            if distance_valid:
                self.last_reliable_t = t_now

        d = Detection(t_now, t_cap, bool(seen), bearing, distance, distance_valid,
                      depth_ratio, reason, bool(edge), (kx, ky), blocked)
        self.last_detection = d
        self.n_frames_total += 1
        if d.seen:
            self.n_frames_seen += 1
        return d

    def record_history(self, det: Detection) -> None:
        self.history.append(det)

    def obs_age(self, t_now: float) -> float:
        return max(0.0, t_now - self.last_reliable_t)

    def history_features(self, leash_len: float) -> list[float]:
        """最近 N 个决策时刻的 (seen, bearing, distance, valid)，用于观测向量。"""
        out: list[float] = []
        for d in self.history:
            out.extend([
                1.0 if d.seen else 0.0,
                float(np.clip(d.bearing / self.half_fov, -1.0, 1.0)),
                float(np.clip(d.distance / leash_len, 0.0, 1.0)),
                1.0 if d.distance_valid else 0.0,
            ])
        return out
