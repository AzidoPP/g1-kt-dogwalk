"""场地几何：软障碍、禁入区地垫、视线遮挡、前向净空与碰撞。

坐标约定：世界 x 向右、y 向上（数学右手系）；yaw 从 +x 轴逆时针为正，
正方位 = 左，与 docs/PRD.md 第 4 节一致。渲染层负责把 y 翻转到屏幕坐标。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

Point = tuple[float, float]


def wrap_angle(a: float) -> float:
    """把角度归一化到 (-pi, pi]。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ray_circle(p0: Point, p1: Point, c: Point, r: float) -> bool:
    """线段与圆是否相交（用于软障碍遮挡）。"""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    fx, fy = p0[0] - c[0], p0[1] - c[1]
    a = dx * dx + dy * dy
    if a < 1e-12:
        return fx * fx + fy * fy <= r * r
    b = 2.0 * (fx * dx + fy * dy)
    cc = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * a * cc
    if disc < 0:
        return False
    s = math.sqrt(disc)
    for t in ((-b - s) / (2.0 * a), (-b + s) / (2.0 * a)):
        if 0.0 <= t <= 1.0:
            return True
    # 起点已在圆内
    return cc <= 0.0


def ray_rect(p0: Point, p1: Point, cx: float, cy: float, w: float, h: float) -> bool:
    """线段与轴对齐矩形是否相交（slab 法）。"""
    x0, x1 = cx - w / 2.0, cx + w / 2.0
    y0, y1 = cy - h / 2.0, cy + h / 2.0
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    tmin, tmax = 0.0, 1.0
    for p, d, lo, hi in ((p0[0], dx, x0, x1), (p0[1], dy, y0, y1)):
        if abs(d) < 1e-12:
            if p < lo or p > hi:
                return False
            continue
        ta, tb = (lo - p) / d, (hi - p) / d
        if ta > tb:
            ta, tb = tb, ta
        tmin, tmax = max(tmin, ta), min(tmax, tb)
        if tmin > tmax:
            return False
    return True


def point_rect_dist(p: Point, cx: float, cy: float, w: float, h: float) -> float:
    """点到矩形边界的距离（点在内部返回 0）。"""
    dx = max(abs(p[0] - cx) - w / 2.0, 0.0)
    dy = max(abs(p[1] - cy) - h / 2.0, 0.0)
    return math.hypot(dx, dy)


@dataclass(frozen=True)
class Clearance:
    distance: float
    hit: str  # "obstacle" / "mat" / "boundary" / "free"


class Field:
    def __init__(self, cfg: dict):
        f = cfg["field"]
        self.width = float(f["width"])
        self.height = float(f["height"])
        self.margin = float(f["margin"])
        self.obstacles: list[dict] = [dict(o) for o in f["obstacles"]]
        self.mat = dict(f["mat"])
        self.mat_buffer = float(f.get("mat_buffer", 0.45))
        self.body_radius = float(cfg["g1"]["body_radius"])

    # ---------- 禁入区 ----------
    def in_mat(self, p: Point, buffer: float = 0.0) -> bool:
        m = self.mat
        return (abs(p[0] - m["x"]) <= m["w"] / 2.0 + buffer
                and abs(p[1] - m["y"]) <= m["h"] / 2.0 + buffer)

    def mat_front_point(self, from_p: Point) -> Point:
        """地垫靠近侧的一个引导点，供 KT 生成「靠近地垫」轨迹。"""
        m = self.mat
        return (m["x"] - m["w"] / 2.0 - self.mat_buffer,
                min(max(from_p[1], m["y"] - m["h"] / 2.0), m["y"] + m["h"] / 2.0))

    # ---------- 遮挡 ----------
    def segment_blocked(self, p0: Point, p1: Point, include: Iterable[str] | None = None) -> bool:
        """相机视线是否被软障碍挡住。地垫是平的，不参与遮挡。"""
        for o in self.obstacles:
            if include and o.get("label") not in include:
                continue
            if o["type"] == "circle":
                if ray_circle(p0, p1, (o["x"], o["y"]), o["r"]):
                    return True
            else:
                if ray_rect(p0, p1, o["x"], o["y"], o["w"], o["h"]):
                    return True
        return False

    def blocking_obstacle(self, p0: Point, p1: Point) -> str | None:
        for o in self.obstacles:
            if o["type"] == "circle":
                hit = ray_circle(p0, p1, (o["x"], o["y"]), o["r"])
            else:
                hit = ray_rect(p0, p1, o["x"], o["y"], o["w"], o["h"])
            if hit:
                return str(o.get("label", "?"))
        return None

    # ---------- 净空 / 碰撞 ----------
    def clearance_ahead(self, p: Point, yaw: float, max_dist: float = 2.0,
                        step: float = 0.04) -> Clearance:
        """沿朝向射线扫描，返回到最近障碍 / 禁入区 / 边界的距离。"""
        cx, cy = math.cos(yaw), math.sin(yaw)
        r = self.body_radius
        n = max(1, int(math.ceil(max_dist / step)))
        for i in range(1, n + 1):
            s = i * step
            q = (p[0] + cx * s, p[1] + cy * s)
            if self.in_mat(q, buffer=r):
                return Clearance(s, "mat")
            if self.collision(q, r) is not None:
                return Clearance(s, "obstacle")
            if (q[0] < self.margin or q[0] > self.width - self.margin
                    or q[1] < self.margin or q[1] > self.height - self.margin):
                return Clearance(s, "boundary")
        return Clearance(max_dist, "free")

    def collision(self, p: Point, radius: float | None = None) -> str | None:
        """G1 机体是否碰撞。返回碰撞类型，不修改位置（由调用方回退）。"""
        r = self.body_radius if radius is None else radius
        m = self.margin
        if p[0] < m or p[0] > self.width - m or p[1] < m or p[1] > self.height - m:
            return "boundary"
        if self.in_mat(p, buffer=r * 0.5):
            return "mat"
        for o in self.obstacles:
            if o["type"] == "circle":
                if math.hypot(p[0] - o["x"], p[1] - o["y"]) < o["r"] + r:
                    return "obstacle"
            elif point_rect_dist(p, o["x"], o["y"], o["w"], o["h"]) < r:
                return "obstacle"
        return None

    def ray_hit_distance(self, p: Point, angle: float, max_d: float) -> float:
        """解析求射线到最近软障碍 / 场地边界的距离，用于绘制被遮挡的视锥。"""
        ux, uy = math.cos(angle), math.sin(angle)
        best = max_d
        # 场地边界
        for t in ((0.0 - p[0]) / ux if abs(ux) > 1e-9 else float("inf"),
                  (self.width - p[0]) / ux if abs(ux) > 1e-9 else float("inf"),
                  (0.0 - p[1]) / uy if abs(uy) > 1e-9 else float("inf"),
                  (self.height - p[1]) / uy if abs(uy) > 1e-9 else float("inf")):
            if t > 0:
                best = min(best, t)
        for o in self.obstacles:
            if o["type"] == "circle":
                fx, fy = p[0] - o["x"], p[1] - o["y"]
                b = fx * ux + fy * uy
                cc = fx * fx + fy * fy - o["r"] ** 2
                disc = b * b - cc
                if disc >= 0:
                    t = -b - math.sqrt(disc)
                    if 0 < t < best:
                        best = t
                    elif cc <= 0:
                        best = 0.0
            else:
                x0, x1 = o["x"] - o["w"] / 2, o["x"] + o["w"] / 2
                y0, y1 = o["y"] - o["h"] / 2, o["y"] + o["h"] / 2
                tmin, tmax = 0.0, float("inf")
                for pj, uj, lo, hi in ((p[0], ux, x0, x1), (p[1], uy, y0, y1)):
                    if abs(uj) < 1e-9:
                        if pj < lo or pj > hi:
                            tmin = float("inf")
                            break
                        continue
                    ta, tb = (lo - pj) / uj, (hi - pj) / uj
                    if ta > tb:
                        ta, tb = tb, ta
                    tmin, tmax = max(tmin, ta), min(tmax, tb)
                if 0 < tmin < tmax and tmin < best:
                    best = tmin
        return max(0.0, best)

    def boundary_steer(self, p: Point, soft: float = 0.55) -> float | None:
        """KT 靠近边界时给一个朝场地中心的建议朝向；否则返回 None。"""
        x, y = p
        tx, ty = self.width / 2.0, self.height / 2.0
        if (x < soft or x > self.width - soft or y < soft or y > self.height - soft):
            return math.atan2(ty - y, tx - x) + 0.35 * math.sin(3.0 * x + 2.0 * y)
        return None
