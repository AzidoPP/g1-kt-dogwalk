"""可录屏的俯视「2D 游戏」界面。

左侧规则基线、右侧 PPO，同步播放同一条 KT 轨迹。画面包含：
G1 朝向 / 头部 RGB 视锥（含近处盲区与障碍遮挡）/ KT 连续轨迹 /
虚拟牵引绳（松弛→拉紧）/ 软障碍 / 禁入区地垫 / 事件飘字 /
当前距离、可见性、实际动作、限制原因与停稳时间 / 四张关卡任务卡。

录屏用 imageio-ffmpeg 直接把每帧 RGB 写进 MP4，不需要系统 ffmpeg。
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pygame

from .camera import Detection
from .geometry import Field, Point, wrap_angle
from .g1_dynamics import ACTION_NAMES
from .kt_behavior import KTTrajectory

# ---------------------------------------------------------------- 主题
BG = (12, 17, 27)
PANEL = (22, 29, 43)
PANEL_EDGE = (48, 62, 86)
FLOOR = (30, 40, 56)
GRID = (42, 55, 75)
BOUND = (96, 124, 162)
G1_BLUE = (80, 172, 255)
G1_DARK = (28, 78, 140)
KT_ORANGE = (255, 162, 72)
KT_TRAIL = (255, 198, 120)
MAT_RED = (220, 78, 78)
OBST_PURPLE = (146, 124, 186)
TEXT = (232, 240, 255)
MUTED = (138, 158, 190)
ACCENT = (255, 208, 92)
GREEN = (96, 222, 158)
RED = (244, 88, 88)
CYAN = (120, 220, 255)

SCENE_CARDS = [
    ("①", "闻嗅后冲远", "慢走 → 停嗅 → 自然再起步 → 突然加速跑远\n看 G1 是否先对正再跟进", "sniff_then_dash"),
    ("②", "贴边横穿", "左右连续横穿视场边缘\n看 G1 是否贴边先转向、不逐帧追", "edge_cross"),
    ("③", "遮挡后回来", "穿过软障碍形成短时遮挡后从原侧返回\n看目标丢失后的停车与重获", "occlusion_return"),
    ("④", "靠近地垫", "进入禁入区缓冲区触发召回，车手驶离\n看召回提示与恢复等待", "mat_approach"),
]

_FONT_CACHE: dict[tuple[int, bool], pygame.font.Font] = {}


def font(size: int, bold: bool = False) -> pygame.font.Font:
    key = (size, bold)
    if key not in _FONT_CACHE:
        path = None
        for name in ("Microsoft YaHei", "SimHei", "PingFang SC",
                     "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Arial Unicode MS"):
            try:
                path = pygame.font.match_font(name, bold=bold)
            except Exception:
                path = None
            if path:
                break
        try:
            _FONT_CACHE[key] = pygame.font.Font(path, size) if path else pygame.font.Font(None, size)
        except Exception:
            _FONT_CACHE[key] = pygame.font.Font(None, size)
    return _FONT_CACHE[key]


def text(surf, s: str, xy: tuple[int, int], size: int = 18,
         color: tuple[int, int, int] = TEXT, bold: bool = False,
         anchor: str = "lt") -> None:
    f = font(size, bold)
    img = f.render(str(s), True, color)
    r = img.get_rect()
    if anchor == "lt":
        r.topleft = xy
    elif anchor == "mt":
        r.midtop = xy
    elif anchor == "mm":
        r.center = xy
    elif anchor == "rt":
        r.topright = xy
    elif anchor == "lm":
        r.midleft = xy
    surf.blit(img, r)


def lerp_color(a, b, t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


# ---------------------------------------------------------------- 坐标变换
class WorldView:
    def __init__(self, rect: tuple[int, int, int, int], field: Field):
        x, y, w, h = rect
        pad = 12
        self.scale = min((w - 2 * pad) / (field.width + 0.4),
                         (h - 2 * pad) / (field.height + 0.4))
        self.ox = x + (w - field.width * self.scale) / 2.0
        self.oy = y + (h - field.height * self.scale) / 2.0
        self.field = field
        self.rect = rect

    def p(self, q: Point) -> tuple[int, int]:
        return (int(round(self.ox + q[0] * self.scale)),
                int(round(self.oy + (self.field.height - q[1]) * self.scale)))

    def m(self, v: float) -> float:
        return v * self.scale


def rotated_poly(view: WorldView, center: Point, pts: list[tuple[float, float]],
                 angle: float) -> list[tuple[int, int]]:
    c, s = math.cos(angle), math.sin(angle)
    out = []
    for px, py in pts:
        wx, wy = center[0] + px * c - py * s, center[1] + px * s + py * c
        out.append(view.p((wx, wy)))
    return out


def ray_distance(field: Field, p: Point, angle: float, max_d: float) -> float:
    """视锥射线：遇软障碍或场地边界即止，形成遮挡阴影（解析求交，O(1)）。"""
    return field.ray_hit_distance(p, angle, max_d)


# ---------------------------------------------------------------- 场地绘制
def draw_field(surf, view: WorldView, field: Field) -> None:
    x, y, w, h = view.rect
    pygame.draw.rect(surf, FLOOR, (x, y, w, h))
    # 0.5 m 网格
    gx = 0.0
    while gx <= field.width + 1e-6:
        px, _ = view.p((gx, 0))
        pygame.draw.line(surf, GRID, (px, y), (px, y + h), 1)
        gx += 0.5
    gy = 0.0
    while gy <= field.height + 1e-6:
        _, py = view.p((0, gy))
        pygame.draw.line(surf, GRID, (x, py), (x + w, py), 1)
        gy += 0.5
    tl = view.p((0, field.height))
    br = view.p((field.width, 0))
    pygame.draw.rect(surf, BOUND, (tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]), 3)

    # 禁入区地垫 + 缓冲区
    m = field.mat
    corners = [view.p((m["x"] - m["w"] / 2 - field.mat_buffer, m["y"] - m["h"] / 2 - field.mat_buffer)),
               view.p((m["x"] + m["w"] / 2 + field.mat_buffer, m["y"] + m["h"] / 2 + field.mat_buffer))]
    pygame.draw.rect(surf, (90, 52, 52),
                     (corners[0][0], corners[0][1],
                      corners[1][0] - corners[0][0], corners[1][1] - corners[0][1]), 2)
    a = view.p((m["x"] - m["w"] / 2, m["y"] + m["h"] / 2))
    b = view.p((m["x"] + m["w"] / 2, m["y"] - m["h"] / 2))
    rect = (a[0], a[1], b[0] - a[0], b[1] - a[1])
    pygame.draw.rect(surf, (96, 40, 44), rect)
    pygame.draw.rect(surf, MAT_RED, rect, 2)
    old_clip = surf.get_clip()
    surf.set_clip(rect)
    for i in range(-rect[3], rect[2] + rect[3], 12):
        xx = a[0] + i
        pygame.draw.line(surf, (150, 60, 60), (xx, a[1]), (xx + rect[3], b[1]), 1)
    surf.set_clip(old_clip)
    text(surf, "禁入区 · 召回", ((a[0] + b[0]) // 2, a[1] + 8), 16, (255, 190, 190), True, "mt")

    # 软障碍
    for o in field.obstacles:
        if o["type"] == "circle":
            c = view.p((o["x"], o["y"]))
            r = int(view.m(o["r"]))
            pygame.draw.circle(surf, (58, 48, 78), c, r)
            pygame.draw.circle(surf, OBST_PURPLE, c, r, 3)
            pygame.draw.line(surf, OBST_PURPLE, (c[0] - r // 2, c[1] - r // 2),
                             (c[0] + r // 2, c[1] + r // 2), 2)
        else:
            a = view.p((o["x"] - o["w"] / 2, o["y"] + o["h"] / 2))
            b = view.p((o["x"] + o["w"] / 2, o["y"] - o["h"] / 2))
            rr = (a[0], a[1], b[0] - a[0], b[1] - a[1])
            pygame.draw.rect(surf, (58, 48, 78), rr)
            pygame.draw.rect(surf, OBST_PURPLE, rr, 3)
        c = view.p((o["x"], o["y"]))
        text(surf, "软障碍", (c[0], c[1] - 6), 13, (196, 178, 226), False, "mm")


def draw_fov(surf, view: WorldView, field: Field, cfg: dict,
             g1, det: Detection) -> None:
    half = math.radians(float(cfg["camera"]["hfov_deg"])) / 2.0
    max_r = float(cfg["camera"]["max_range"])
    p = (g1.x, g1.y)
    n = 34
    pts = [view.p(p)]
    for i in range(n + 1):
        a = g1.yaw - half + 2 * half * i / n
        d = ray_distance(field, p, a, max_r)
        pts.append(view.p((p[0] + math.cos(a) * d, p[1] + math.sin(a) * d)))
    vx, vy, vw, vh = view.rect
    local = [(px - vx, py - vy) for px, py in pts]
    alpha = pygame.Surface((vw, vh), pygame.SRCALPHA)
    col = (110, 210, 255, 42) if det.seen else (150, 160, 175, 26)
    pygame.draw.polygon(alpha, col, local)
    pygame.draw.lines(alpha, (130, 220, 255, 90), True, local, 1)
    surf.blit(alpha, (vx, vy))
    # 近处盲区
    c = view.p(p)
    r = int(view.m(float(cfg["camera"]["near_blind"])))
    blind = pygame.Surface((vw, vh), pygame.SRCALPHA)
    cc = (c[0] - vx, c[1] - vy)
    pygame.draw.circle(blind, (220, 80, 80, 45), cc, r)
    pygame.draw.circle(blind, (220, 90, 90, 110), cc, r, 2)
    surf.blit(blind, (vx, vy))
    text(surf, "盲区", (c[0], c[1] + r + 2), 12, (230, 150, 150), False, "mt")


def draw_trail(surf, view: WorldView, traj: KTTrajectory, t: float,
               seconds: float = 6.0) -> None:
    if not traj.frames:
        return
    dt = traj.dt
    start = max(0.0, t - seconds)
    i0 = int(start / dt)
    i1 = min(int(t / dt), len(traj.frames) - 1)
    step = max(1, (i1 - i0) // 90)
    pts = [view.p((traj.frames[i].x, traj.frames[i].y)) for i in range(i0, i1 + 1, step)]
    if len(pts) < 2:
        return
    for i in range(1, len(pts)):
        a = i / len(pts)
        c = lerp_color((90, 76, 66), KT_TRAIL, a)
        pygame.draw.line(surf, c, pts[i - 1], pts[i], max(1, int(1 + 2 * a)))


def draw_leash(surf, view: WorldView, p0: tuple[int, int], p1: tuple[int, int],
               leash, t: float) -> None:
    tension = leash.tension
    col = lerp_color(GREEN, RED, tension)
    sag = max(0.0, (1.0 - tension) * 26.0)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / L, dx / L
    mx = (p0[0] + p1[0]) / 2 + nx * sag
    my = (p0[1] + p1[1]) / 2 + ny * sag
    pts = []
    for i in range(21):
        u = i / 20.0
        a = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * mx + u * u * p1[0]
        b = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * my + u * u * p1[1]
        pts.append((int(a), int(b)))
    width = 2 + int(3 * tension)
    if leash.overrun and int(t * 6) % 2 == 0:
        col = (255, 255, 255)
        width = 4
    pygame.draw.lines(surf, col, False, pts, width)


def draw_g1(surf, view: WorldView, g1, cfg: dict, takeover: bool) -> None:
    c = view.p((g1.x, g1.y))
    r = int(view.m(float(cfg["g1"]["body_radius"])))
    pygame.draw.circle(surf, G1_DARK, c, r + 3)
    pygame.draw.circle(surf, G1_BLUE, c, r)
    tri = rotated_poly(view, (g1.x, g1.y),
                       [(0.36, 0.0), (-0.14, 0.15), (-0.14, -0.15)], g1.yaw)
    pygame.draw.polygon(surf, (230, 246, 255), tri)
    text(surf, "G1", (c[0], c[1] - r - 20), 15, G1_BLUE, True, "mt")
    if takeover:
        text(surf, "接管", (c[0], c[1] + r + 16), 14, RED, True, "mt")


def draw_kt(surf, view: WorldView, kt, det: Detection, t: float) -> None:
    c = view.p((kt.x, kt.y))
    w = max(10, int(view.m(0.34)))
    h = max(7, int(view.m(0.20)))
    body = rotated_poly(view, (kt.x, kt.y),
                        [(-0.17, -0.10), (0.17, -0.10), (0.17, 0.10), (-0.17, 0.10)],
                        kt.heading)
    pygame.draw.polygon(surf, KT_ORANGE, body)
    pygame.draw.polygon(surf, (255, 226, 176), body, 2)
    if det.seen:
        box = (c[0] - w, c[1] - h, 2 * w, 2 * h)
        pygame.draw.rect(surf, GREEN if det.distance_valid else ACCENT, box, 2)
        label = (f"{det.distance:.2f}m / {math.degrees(det.bearing):+.0f}°"
                 if det.distance_valid else "深度无效")
        text(surf, label, (c[0], c[1] - h - 22), 14,
             GREEN if det.distance_valid else ACCENT, True, "mt")
    else:
        # 上次观测位置（延迟帧真实位置）用虚线十字标出
        last = view.p(det.kt_xy)
        pygame.draw.line(surf, (160, 170, 190), (last[0] - 8, last[1]), (last[0] + 8, last[1]), 2)
        pygame.draw.line(surf, (160, 170, 190), (last[0], last[1] - 8), (last[0], last[1] + 8), 2)
        text(surf, "目标丢失", (c[0], c[1] - h - 22), 14, RED, True, "mt")
    text(surf, "KT", (c[0], c[1] + h + 16), 14, KT_ORANGE, True, "mt")


# ---------------------------------------------------------------- 单面板
def make_snap(info: dict, sub: dict | None = None) -> dict:
    """把决策 info 与某个渲染子帧合并成统一的渲染快照。"""
    snap = dict(info)
    if sub is not None:
        for k in ("t", "g1", "kt_frame", "detection", "leash", "clearance",
                  "clearance_hit", "collision"):
            if k in sub:
                snap[k] = sub[k]
    return snap


def draw_scene_surface(env, width: int = 780, height: int = 640,
                       snap: dict | None = None, popups: list | None = None) -> pygame.Surface:
    """单面板 surface（供 env.render / rgb_array 使用）。"""
    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()
    surf = pygame.Surface((width, height))
    surf.fill(PANEL)
    draw_panel(surf, (0, 0, width, height), env, snap or env.last_info,
               env.cfg, env.policy_label, popups or [])
    return surf


def draw_panel(surf, rect: tuple[int, int, int, int], env, snap: dict, cfg: dict,
               label: str, popups: list[dict]) -> None:
    x, y, w, h = rect
    pygame.draw.rect(surf, PANEL, (x, y, w, h))
    pygame.draw.rect(surf, PANEL_EDGE, (x, y, w, h), 2)

    # 标题条
    pygame.draw.rect(surf, (28, 38, 56), (x + 2, y + 2, w - 4, 38))
    text(surf, label, (x + 14, y + 10), 20, ACCENT, True)
    reward = snap.get("reward", 0.0)
    cum = snap.get("metrics", {}).get("total_reward", 0.0)
    text(surf, f"累计 {cum:+.1f}  本步 {reward:+.2f}",
         (x + w - 14, y + 12), 15, TEXT, False, "rt")

    # 世界视图
    world_rect = (x + 10, y + 46, w - 20, h - 132)
    view = WorldView(world_rect, env.field)
    field = env.field
    g1 = snap["g1"]
    kt = snap["kt_frame"]
    det: Detection = snap["detection"]
    leash = snap["leash"]

    clip = surf.get_clip()
    surf.set_clip(world_rect)
    draw_field(surf, view, field)
    draw_fov(surf, view, field, cfg, g1, det)
    draw_trail(surf, view, env.trajectory, snap["t"])
    p0 = view.p((g1.x, g1.y))
    p1 = view.p((kt.x, kt.y))
    draw_leash(surf, view, p0, p1, leash, snap["t"])
    draw_g1(surf, view, g1, cfg, bool(snap.get("takeover", False)))
    draw_kt(surf, view, kt, det, snap["t"])

    # 事件飘字
    for i, pop in enumerate(popups[-3:]):
        age = max(0.0, snap["t"] - pop["t"])
        if age > 3.0:
            continue
        alpha = max(0, min(255, int(255 * (1 - age / 3.0))))
        s = pygame.Surface((190, 26), pygame.SRCALPHA)
        s.fill((12, 18, 28, min(210, alpha)))
        col = tuple(pop["color"]) + (alpha,)
        img = font(15, True).render(pop["text"], True, col)
        s.blit(img, (6, 4))
        surf.blit(s, (min(max(world_rect[0], p1[0] - 95),
                         world_rect[0] + world_rect[2] - 190),
                     max(world_rect[1] + 4, p1[1] - 54 - i * 28)))
    surf.set_clip(clip)

    # HUD
    hy = y + h - 80
    pygame.draw.rect(surf, (18, 25, 38), (x + 10, hy, w - 20, 72))
    seen = det.seen
    d = leash.distance
    c1 = GREEN if seen else RED
    text(surf, f"距离 {d:.2f} m", (x + 20, hy + 8), 18, TEXT, True)
    text(surf, f"可见 {'是' if seen else '否'} · 深度 {'有效' if det.distance_valid else '无效'}",
         (x + 20, hy + 36), 15, c1)
    text(surf, f"观测年龄 {snap.get('obs_age', 0.0):.2f}s · 净空 {snap.get('clearance', 0.0):.2f}m",
         (x + 20, hy + 54), 14, MUTED)

    action_name = snap.get("action_name", "等待")
    blocked = snap.get("shield_blocked", False)
    text(surf, f"实际动作  {action_name}", (x + w // 2 + 10, hy + 8), 18,
         ACCENT if not blocked else RED, True)
    reason = snap.get("shield_reason", "—")
    text(surf, f"限制原因  {reason}", (x + w // 2 + 10, hy + 36), 14,
         RED if blocked else MUTED)
    settle = snap.get("settle_time")
    text(surf, f"实际停稳  {settle:.2f}s" if settle else "实际停稳  —",
         (x + w // 2 + 10, hy + 54), 14, MUTED)

    # 张力条
    bx, by = x + w - 175, hy + 10
    text(surf, "绳张力", (bx, by), 14, MUTED)
    pygame.draw.rect(surf, (50, 60, 78), (bx, by + 22, 150, 12))
    col = lerp_color(GREEN, RED, leash.tension)
    pygame.draw.rect(surf, col, (bx, by + 22, int(150 * leash.tension), 12))
    st = "超绳长!" if leash.overrun else ("舒适区" if leash.comfort else "过渡")
    text(surf, st, (bx + 150, by + 40), 14,
         RED if leash.overrun else (GREEN if leash.comfort else ACCENT), True, "rt")


def draw_info_panel(surf, rect: tuple[int, int, int, int], snap: dict,
                    cfg: dict) -> None:
    """单策略模式的右侧「G1 观察窗口」：把传感器读数、决策依据、分项奖励、
    事件时间轴摊开给观众看，回答「它为什么现在动或等」。"""
    x, y, w, h = rect
    pygame.draw.rect(surf, PANEL, rect)
    pygame.draw.rect(surf, PANEL_EDGE, rect, 2)
    pygame.draw.rect(surf, (28, 38, 56), (x + 2, y + 2, w - 4, 38))
    text(surf, "G1 观察窗口 · 决策依据", (x + 14, y + 10), 20, CYAN, True)

    det = snap["detection"]
    leash = snap["leash"]
    g1 = snap["g1"]
    yy = y + 50

    text(surf, "① 模拟传感器读数（策略唯一可见）", (x + 16, yy), 16, ACCENT, True)
    yy += 28
    rows = [
        ("是否看见 KT", "是" if det.seen else "否", GREEN if det.seen else RED),
        ("相对方位", f"{math.degrees(det.bearing):+.1f}°（左正）" if det.seen else "—"),
        ("测距 / 有效性", f"{det.distance:.2f} m / {'有效' if det.distance_valid else '无效'}"
         if det.seen else "—", GREEN if det.distance_valid else ACCENT),
        ("距上次可靠观测", f"{snap.get('obs_age', 0.0):.2f} s"),
        ("G1 速度 / 角速度", f"{g1.v:.2f} m/s / {math.degrees(g1.omega):+.0f}°/s"),
        ("前方净空", f"{snap.get('clearance', 0.0):.2f} m ({snap.get('clearance_hit', 'free')})"),
        ("牵引绳 距离 / 张力", f"{leash.distance:.2f} m / {leash.tension:.2f}",
         RED if leash.overrun else (GREEN if leash.comfort else ACCENT)),
    ]
    for label, val, *rest in rows:
        c = rest[0] if rest else TEXT
        text(surf, label, (x + 22, yy), 15, MUTED)
        text(surf, str(val), (x + 245, yy), 15, c, True)
        yy += 23

    yy += 8
    text(surf, "② 当前决策依据（带迟滞规则）", (x + 16, yy), 16, ACCENT, True)
    yy += 26
    b = cfg["baseline"]
    stage = ("目标丢失 / 停步" if not det.seen else
             "贴边先转向" if abs(det.bearing) > b["align_band"] else
             "跑远再跟进" if det.distance > b["follow_start"] else
             "舒适区等待")
    text(surf, f"阶段  {stage}", (x + 22, yy), 17, CYAN, True)
    yy += 24
    text(surf, f"门限  启动 {b['follow_start']:.2f} m > 恢复 {b['follow_stop']:.2f} m"
               f"  ·  舒适带 {cfg['leash']['comfort_min']:.2f}–{cfg['leash']['comfort_max']:.2f} m",
         (x + 22, yy), 14, MUTED)
    yy += 22
    text(surf, f"限制层  {snap.get('shield_reason', '—')}",
         (x + 22, yy), 14, RED if snap.get("shield_blocked") else MUTED)
    yy += 26

    text(surf, "③ 分项奖励（绿=加分 / 红=扣分）", (x + 16, yy), 16, ACCENT, True)
    yy += 26
    summary = snap.get("reward_summary", {})
    items = [(k, v) for k, v in summary.items() if k != "total" and abs(v) > 0.01]
    items.sort(key=lambda kv: -abs(kv[1]))
    cx = x + w // 2
    for k, v in items[:5]:
        label = {"comfort_free": "舒适区自由活动", "visible": "保持可见", "slack": "绳松弛",
                 "follow_progress": "跟进距离", "overrun_step": "超绳长", "overrun_event": "超绳长事件",
                 "collision_event": "碰撞", "wrap_risk": "绕身风险", "wrap_event": "绕身事件",
                 "walk_while_lost": "丢失后行走", "action_switch": "动作切换",
                 "idle_exploit": "该跟不跟", "spin_exploit": "连续旋转", "mat_entry": "进入禁入区",
                 }.get(k, k)
        text(surf, label, (x + 22, yy), 13, MUTED)
        bar = max(-140, min(140, v * 45))
        col = GREEN if v > 0 else RED
        pygame.draw.rect(surf, (44, 54, 72), (cx - 140, yy + 3, 280, 9))
        pygame.draw.rect(surf, col, (cx, yy + 3, bar, 9) if bar >= 0 else (cx + bar, yy + 3, -bar, 9))
        text(surf, f"{v:+.2f}", (x + w - 20, yy), 13, col, False, "rt")
        yy += 19

    yy += 10
    text(surf, "④ 事件时间轴（最近 5 条）", (x + 16, yy), 16, ACCENT, True)
    yy += 26
    evs = snap.get("metrics", {}).get("events", [])[-5:]
    if not evs:
        text(surf, "暂无事件", (x + 22, yy), 14, MUTED)
    for e in evs:
        col = EVENT_COLORS.get(e["kind"], MUTED)
        text(surf, f"{e['t']:5.1f}s", (x + 22, yy), 13, MUTED)
        text(surf, e["detail"][:34], (x + 88, yy), 13, col)
        yy += 19

    text(surf, "观众/评分可见（策略不可见）：KT 行为 = "
               f"{snap.get('kt_behavior', '—')}  真实距离 = {leash.distance:.2f} m",
         (x + 16, y + h - 22), 13, (190, 170, 210))


def draw_header(surf, cfg: dict, scene: dict, t: float, paused: bool,
                speed: float, mode: str) -> None:
    pygame.draw.rect(surf, (18, 25, 39), (0, 0, surf.get_width(), 74))
    pygame.draw.line(surf, PANEL_EDGE, (0, 74), (surf.get_width(), 74), 2)
    text(surf, "G1 遛 TianRacer KT · 2D 强化学习仿真", (18, 12), 26, TEXT, True)
    text(surf, f"{mode}  |  DDC 2026 黑客松 · 纯仿真（未接真机）", (18, 46), 14, MUTED)
    text(surf, f"关卡 {scene['no']} {scene['name']}", (surf.get_width() // 2, 12),
         22, ACCENT, True, "mt")
    text(surf, f"轨迹 {scene['key']} · 同轨迹同种子", (surf.get_width() // 2, 46),
         14, MUTED, False, "mt")
    status = "暂停" if paused else "播放"
    text(surf, f"t = {t:05.2f} / {cfg['sim']['episode_seconds']:.2f} s   {status}  {speed:.1f}×",
         (surf.get_width() - 18, 20), 20, CYAN, True, "rt")
    text(surf, "20 Hz 仿真 · 5 Hz 决策 · 69° 头部视锥", (surf.get_width() - 18, 48),
         14, MUTED, False, "rt")


def draw_cards(surf, cfg: dict, active_key: str) -> None:
    W = surf.get_width()
    y = 750
    text(surf, "任务关卡（按 1–4 切换，规则与 PPO 播放同一条 KT 轨迹）",
         (18, 726), 16, MUTED)
    cw = (W - 20 - 3 * 12) // 4
    for i, (no, name, desc, key) in enumerate(SCENE_CARDS):
        x = 10 + i * (cw + 12)
        active = key == active_key
        col = ACCENT if active else PANEL_EDGE
        pygame.draw.rect(surf, (30, 40, 58) if active else (20, 27, 40), (x, y, cw, 132))
        pygame.draw.rect(surf, col, (x, y, cw, 132), 3 if active else 2)
        text(surf, no, (x + 14, y + 10), 28, col, True)
        text(surf, name, (x + 58, y + 14), 21, TEXT if active else MUTED, True)
        for j, line in enumerate(desc.split("\n")):
            text(surf, line, (x + 14, y + 56 + j * 24), 14, MUTED)
        if active:
            text(surf, "▶ 当前关卡", (x + cw - 14, y + 106), 14, ACCENT, True, "rt")
    text(surf, "[1–4] 切关卡   [空格] 暂停   [R] 重播   [T] 模拟人工接管   "
               "[S] 截图   [+/-] 速度   [ESC] 退出",
         (W // 2, 898), 15, MUTED, False, "mt")


def scene_info(key: str, traj: KTTrajectory) -> dict:
    for no, name, desc, k in SCENE_CARDS:
        if k == key:
            return {"no": no, "name": name, "desc": desc, "key": key,
                    "description": traj.description}
    return {"no": "◎", "name": "留出评估轨迹", "desc": "训练未见过", "key": key,
            "description": traj.description}


EVENT_COLORS = {
    "loss": RED, "reacquire": GREEN, "edge": ACCENT, "overrun": RED,
    "wrap": (255, 120, 200), "recall": (255, 150, 90), "collision": RED,
    "shield": (255, 190, 120), "stop": CYAN,
}


# ---------------------------------------------------------------- 主循环
class Viewer:
    def __init__(self, cfg: dict, trajectories: dict[str, KTTrajectory],
                 controllers: list[dict], scene_key: str,
                 record: str | None = None, headless: bool = False,
                 speed: float = 1.0, loop: bool = False,
                 max_seconds: float | None = None, seed: int = 20261207):
        self.cfg = cfg
        self.trajectories = trajectories
        self.controllers = controllers
        self.scene_key = scene_key
        self.record = record
        self.headless = headless
        self.speed = speed
        self.loop = loop
        self.max_seconds = max_seconds
        self.seed = seed
        self.W, self.H = 1600, 920
        self.paused = False
        self.takeover = False
        self.popups: list[list[dict]] = [[] for _ in controllers]
        self.envs: list[Any] = []
        self.last_obs: list[Any] = []
        self.screen = None
        self.writer = None
        self.clock = None
        self.frames_written = 0
        self.frames_rendered = 0

    def setup(self) -> None:
        from .env import G1KTEnv
        if not self.headless:
            pygame.init()
            self.screen = pygame.display.set_mode((self.W, self.H))
            pygame.display.set_caption("G1 遛 TianRacer KT · 2D 仿真")
        else:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            pygame.init()
            self.screen = pygame.display.set_mode((self.W, self.H))
        self.clock = pygame.time.Clock()
        for c in self.controllers:
            env = G1KTEnv(self.cfg, self.trajectories[self.scene_key],
                          render_mode=None, randomize=False,
                          policy_label=c["label"])
            self.envs.append(env)
        self.reset_all()
        if self.record:
            import imageio_ffmpeg
            p = Path(self.record)
            p.parent.mkdir(parents=True, exist_ok=True)
            self.writer = imageio_ffmpeg.write_frames(
                str(p), (self.W, self.H), fps=20, codec="libx264",
                quality=7, pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                macro_block_size=1,
                output_params=["-movflags", "+faststart"])
            self.writer.send(None)

    def reset_all(self) -> None:
        self.last_infos = []
        self.last_obs = []
        self.takeover = False
        self.popups = [[] for _ in self.controllers]
        for env in self.envs:
            env.trajectory = self.trajectories[self.scene_key]
            env.set_takeover(False)
            obs, info = env.reset(seed=self.seed)
            self.last_infos.append(info)
            self.last_obs.append(obs)
        for c in self.controllers:
            if c.get("on_reset"):
                c["on_reset"]()

    def switch_scene(self, key: str) -> None:
        if key in self.trajectories:
            self.scene_key = key
            self.reset_all()

    def handle_key(self, key: int) -> bool:
        if key == pygame.K_ESCAPE:
            return False
        if key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.reset_all()
        elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            idx = key - pygame.K_1
            if idx < len(SCENE_CARDS):
                self.switch_scene(SCENE_CARDS[idx][3])
        elif key == pygame.K_LEFT:
            keys = [s[3] for s in SCENE_CARDS]
            i = keys.index(self.scene_key) if self.scene_key in keys else 0
            self.switch_scene(keys[(i - 1) % len(keys)])
        elif key == pygame.K_RIGHT:
            keys = [s[3] for s in SCENE_CARDS]
            i = keys.index(self.scene_key) if self.scene_key in keys else 0
            self.switch_scene(keys[(i + 1) % len(keys)])
        elif key == pygame.K_t:
            self.takeover = not self.takeover
            for env in self.envs:
                env.set_takeover(self.takeover)
        elif key == pygame.K_s:
            p = ROOT_SHOT / f"shot_{self.scene_key}_{len(list(ROOT_SHOT.glob('*.png'))):03d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(self.screen, str(p))
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.speed = min(4.0, self.speed * 1.5)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed = max(0.25, self.speed / 1.5)
        return True

    def advance(self) -> bool:
        """推进一个决策步（0.2 s），返回是否回合结束。"""
        infos, obss = [], []
        for i, (env, c) in enumerate(zip(self.envs, self.controllers)):
            info = self.last_infos[i]
            a = c["predict"](info, env, self.last_obs[i])
            obs, r, term, trunc, new_info = env.step(a)
            infos.append(new_info)
            obss.append(obs)
            for e in new_info["events"]:
                self.popups[i].append({
                    "t": new_info["t"], "text": f"{e['t']:.1f}s {e['detail']}",
                    "color": EVENT_COLORS.get(e["kind"], MUTED),
                })
            self.popups[i] = [p for p in self.popups[i]
                              if new_info["t"] - p["t"] < 3.0]
        self.last_infos = infos
        self.last_obs = obss
        return any(i["t"] >= self.cfg["sim"]["episode_seconds"] - 1e-6 for i in infos)

    def render_frame(self) -> pygame.Surface:
        surf = self.screen
        surf.fill(BG)
        scene = scene_info(self.scene_key, self.trajectories[self.scene_key])
        t = self.last_infos[0]["t"] if self.last_infos else 0.0
        mode = "规则 vs PPO 并排对比" if len(self.controllers) > 1 else "规则基线可视化"
        draw_header(surf, self.cfg, scene, t, self.paused, self.speed, mode)
        n = len(self.controllers)
        pw = (self.W - 32) // 2 if n == 1 else (self.W - 20 - 12 * (n - 1)) // n
        for i, (env, c) in enumerate(zip(self.envs, self.controllers)):
            info = self.last_infos[i]
            subs = info.get("subframes") or [None]
            snap = make_snap(info, subs[0])
            draw_panel(surf, (10 + i * (pw + 12), 84, pw, 640), env, snap,
                       self.cfg, c["label"], self.popups[i])
        if n == 1:
            draw_info_panel(surf, (10 + pw + 12, 84, pw, 640),
                            make_snap(self.last_infos[0], subs[0]), self.cfg)
        draw_cards(surf, self.cfg, self.scene_key)
        return surf

    def write(self, surf) -> None:
        if self.writer is None:
            return
        # array3d 是 (W, H, 3)；ffmpeg 需要按行 (H, W, 3) 的 rgb24
        arr = pygame.surfarray.array3d(surf).transpose(1, 0, 2)
        self.writer.send(np.ascontiguousarray(arr).tobytes())
        self.frames_written += 1

    def run(self) -> dict:
        self.setup()
        running = True
        done = False
        subs_pending: list[list[dict | None]] = [[] for _ in self.controllers]
        try:
            while running:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False
                    elif ev.type == pygame.KEYDOWN:
                        running = self.handle_key(ev.key)
                if not running:
                    break

                if not done and not self.paused:
                    done = self.advance()
                    for i, info in enumerate(self.last_infos):
                        subs_pending[i] = list(info.get("subframes") or [None])

                # 每个决策步渲染 4 个仿真子帧（20 Hz 平滑画面）
                for k in range(4):
                    self._draw_all(k, subs_pending)
                    if not self.headless:
                        pygame.display.flip()
                    self.write(self.screen)
                    self.frames_rendered += 1
                    if not self.headless:
                        self.clock.tick(20 * self.speed)
                    if self.max_seconds and self.frames_rendered / 20 >= self.max_seconds:
                        running = False
                        break
                if done:
                    if self.loop:
                        self.reset_all()
                        done = False
                        subs_pending = [[] for _ in self.controllers]
                    elif self.record or self.headless:
                        running = False
        finally:
            if self.writer is not None:
                self.writer.close()
            pygame.quit()
        total = self.frames_written or self.frames_rendered
        return {"frames": total,
                "written_frames": self.frames_written,
                "rendered_frames": self.frames_rendered,
                "seconds": round(total / 20.0, 2),
                "record": self.record,
                "scene": self.scene_key,
                "metrics": [i.get("metrics", {}) for i in self.last_infos]}

    def _draw_all(self, k: int, subs_pending: list[list[dict | None]]) -> pygame.Surface:
        """绘制整屏：每个面板取自己的第 k 个仿真子帧。"""
        surf = self.screen
        surf.fill(BG)
        scene = scene_info(self.scene_key, self.trajectories[self.scene_key])
        first = subs_pending[0][k] if subs_pending and k < len(subs_pending[0]) else None
        t = first["t"] if first else (self.last_infos[0]["t"] if self.last_infos else 0.0)
        mode = "规则 vs PPO 并排对比" if len(self.controllers) > 1 else "规则基线可视化"
        draw_header(surf, self.cfg, scene, t, self.paused, self.speed, mode)
        n = len(self.controllers)
        pw = (self.W - 32) // 2 if n == 1 else (self.W - 20 - 12 * (n - 1)) // n
        snap0 = None
        for j, (env, c) in enumerate(zip(self.envs, self.controllers)):
            info = self.last_infos[j]
            subs = subs_pending[j]
            sub = subs[k] if k < len(subs) else None
            snap = make_snap(info, sub)
            if j == 0:
                snap0 = snap
            draw_panel(surf, (10 + j * (pw + 12), 84, pw, 640), env, snap,
                       self.cfg, c["label"], self.popups[j])
        if n == 1 and snap0 is not None:
            draw_info_panel(surf, (10 + pw + 12, 84, pw, 640), snap0, self.cfg)
        draw_cards(surf, self.cfg, self.scene_key)
        return surf


from .config import ROOT as _ROOT  # noqa: E402
ROOT_SHOT = _ROOT / "artifacts" / "screenshots"


def baseline_controller(cfg: dict) -> dict:
    from .baseline import RuleBaseline
    policy = RuleBaseline(cfg)

    def predict(info: dict, env, obs) -> int:
        return policy.predict(info)

    return {"label": "规则基线", "predict": predict,
            "on_reset": policy.reset}


def ppo_controller(model_path: str, cfg: dict) -> dict:
    from stable_baselines3 import PPO
    model = PPO.load(model_path, device="cpu")

    def predict(info: dict, env, obs) -> int:
        # 只使用环境返回的 observation，不碰 info 里的 KT 真实位置
        a, _ = model.predict(obs, deterministic=True)
        return int(a)

    return {"label": "PPO 策略", "predict": predict, "on_reset": None}
