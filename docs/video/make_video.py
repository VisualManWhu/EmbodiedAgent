"""Render the explainer video for docs/TECHNICAL_DESIGN.md.

    python docs/video/make_video.py [out.mp4] [--only N] [--still T]

Everything is drawn procedurally (PIL) in a made-up 5 x 3 m room; nothing here
is the real room geometry. Needs Pillow, numpy, opencv-python.
"""
import heapq
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, S, FPS = 1280, 720, 2, 24
FONT = r'C:\Windows\Fonts\msyh.ttc'
FONTB = r'C:\Windows\Fonts\msyhbd.ttc'

BG = (247, 248, 250)
DARK = (24, 27, 33)
INK = (31, 35, 40)
MUTE = (87, 96, 106)
LINE = (208, 215, 222)
BLUE = (31, 111, 235)
GREEN = (45, 164, 78)
YEL = (227, 179, 65)
RED = (209, 36, 47)
UNK = (130, 170, 240)
ORANGE = (219, 109, 40)
WHITE = (255, 255, 255)

_fonts = {}


def font(sz, bold=False):
    k = (sz, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONTB if bold else FONT, int(sz * S))
    return _fonts[k]


def a(col, alpha):
    return (col[0], col[1], col[2], int(max(0, min(1, alpha)) * 255))


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def ease(u):
    u = clamp(u)
    return u * u * (3 - 2 * u)


def ramp(t, t0, dur=0.4):
    """0 -> 1 starting at t0."""
    return clamp((t - t0) / dur)


class Canvas:
    def __init__(self, bg=BG):
        self.bg = bg
        self.im = Image.new('RGB', (W * S, H * S), bg)
        self.d = ImageDraw.Draw(self.im, 'RGBA')

    def _p(self, pts):
        return [(x * S, y * S) for x, y in pts]

    def line(self, pts, fill=INK, w=2, dash=None):
        if dash:
            on, off = dash
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                L = math.hypot(x1 - x0, y1 - y0)
                if L < 1e-6:
                    continue
                d = 0.0
                while d < L:
                    e = min(d + on, L)
                    self.d.line(self._p([(x0 + (x1 - x0) * d / L,
                                          y0 + (y1 - y0) * d / L),
                                         (x0 + (x1 - x0) * e / L,
                                          y0 + (y1 - y0) * e / L)]),
                                fill=fill, width=int(w * S))
                    d += on + off
        else:
            self.d.line(self._p(pts), fill=fill, width=int(w * S),
                        joint='curve')

    def circ(self, x, y, r, fill=None, outline=None, w=2):
        self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S],
                       fill=fill, outline=outline, width=int(w * S))

    def poly(self, pts, fill=None, outline=None, w=1):
        self.d.polygon(self._p(pts), fill=fill, outline=outline,
                       width=int(w * S))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, w=1, r=0):
        self.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S],
                                 radius=r * S, fill=fill, outline=outline,
                                 width=int(w * S))

    def text(self, x, y, s, sz=22, fill=INK, bold=False, anchor='la'):
        self.d.text((x * S, y * S), s, font=font(sz, bold), fill=fill,
                    anchor=anchor)

    def tw(self, s, sz=22, bold=False):
        return self.d.textlength(s, font=font(sz, bold)) / S

    def arrow(self, x0, y0, x1, y1, fill=INK, w=3, head=11):
        ang = math.atan2(y1 - y0, x1 - x0)
        bx, by = x1 - head * math.cos(ang), y1 - head * math.sin(ang)
        self.line([(x0, y0), (bx, by)], fill, w)
        self.poly([(x1, y1),
                   (bx + head * 0.55 * math.sin(ang),
                    by - head * 0.55 * math.cos(ang)),
                   (bx - head * 0.55 * math.sin(ang),
                    by + head * 0.55 * math.cos(ang))], fill=fill)

    def cross(self, x, y, r, fill=RED, w=4):
        self.line([(x - r, y - r), (x + r, y + r)], fill, w)
        self.line([(x - r, y + r), (x + r, y - r)], fill, w)

    def header(self, num, title, dark=False):
        self.rect(40, 34, 47, 76, fill=BLUE)
        self.text(62, 55, num, 20, a(BLUE, 1), True, 'lm')
        self.text(62 + self.tw(num, 20, True) + 14, 55, title, 32,
                  WHITE if dark else INK, True, 'lm')

    def caption(self, s, dark=False):
        if not s:
            return
        w = self.tw(s, 25)
        self.rect(W / 2 - w / 2 - 22, 646, W / 2 + w / 2 + 22, 694,
                  fill=a((50, 56, 66) if dark else INK, 0.9), r=10)
        self.text(W / 2, 670, s, 25, WHITE, False, 'mm')

    def bullets(self, x, y, items, t, gap=44, sz=22, dark=False):
        """items: (t_start, text[, colour])"""
        for it in items:
            t0, s = it[0], it[1]
            col = it[2] if len(it) > 2 else (WHITE if dark else INK)
            al = ramp(t, t0)
            if al <= 0:
                y += gap
                continue
            self.circ(x + 5, y + sz * 0.72, 4, fill=a(BLUE, al))
            self.text(x + 22, y, s, sz, a(col, al))
            y += gap


# ---------------------------------------------------------------- world
ROOM_W, ROOM_H = 5.0, 3.0
TAGS = {0: (0.0, 0.8, 0), 7: (0.0, 2.3, 0), 1: (1.2, 3.0, 270),
        2: (3.6, 3.0, 270), 3: (5.0, 2.2, 180), 4: (5.0, 0.8, 180),
        5: (3.8, 0.0, 90), 6: (1.4, 0.0, 90)}
OBST = (2.25, 1.1, 3.0, 1.9)
STEP = 0.25
NX, NY = 21, 13
FOV = math.radians(56)
TAG_RANGE = 2.0


class Map:
    def __init__(self, x0, y0, scale, dark=False):
        self.x0, self.y0, self.s, self.dark = x0, y0, scale, dark

    def m(self, x, y):
        return self.x0 + x * self.s, self.y0 + (ROOM_H - y) * self.s

    def room(self, c, obstacle=0.0, tags=True, hi=()):
        x0, y0 = self.m(0, ROOM_H)
        x1, y1 = self.m(ROOM_W, 0)
        c.rect(x0, y0, x1, y1, fill=(33, 37, 45) if self.dark else WHITE,
               outline=(120, 128, 140) if self.dark else INK, w=3)
        if obstacle > 0:
            ox0, oy0 = self.m(OBST[0], OBST[3])
            ox1, oy1 = self.m(OBST[2], OBST[1])
            g = (150, 155, 165)
            c.rect(ox0, oy0, ox1, oy1, fill=a(g, 0.28 * obstacle),
                   outline=a(g, 0.9 * obstacle), w=2, r=4)
            c.text((ox0 + ox1) / 2, (oy0 + oy1) / 2, '杂物', 17,
                   a((200, 205, 212) if self.dark else MUTE, obstacle),
                   False, 'mm')
        if tags:
            for tid, (tx, ty, _) in TAGS.items():
                self.tag(c, tid, tid in hi)

    def tag(self, c, tid, hi=False):
        tx, ty, yaw = TAGS[tid]
        px, py = self.m(tx, ty)
        n = (math.cos(math.radians(yaw)), -math.sin(math.radians(yaw)))
        if hi:
            c.circ(px, py, 20, fill=a(ORANGE, 0.25), outline=a(ORANGE, 1), w=2)
        c.rect(px - 9, py - 9, px + 9, py + 9,
               fill=(235, 238, 242) if self.dark else INK,
               outline=ORANGE if hi else None, w=2)
        c.text(px - n[0] * 24, py - n[1] * 24, str(tid), 16,
               (200, 205, 212) if self.dark else MUTE, True, 'mm')

    def robot(self, c, x, y, th, mode='solid', scale=1.0):
        px, py = self.m(x, y)
        r = 0.15 * self.s * scale
        col = {'solid': BLUE, 'hollow': BLUE, 'grey': (150, 155, 165),
               'ghost': (150, 155, 165)}[mode]
        fill = col if mode in ('solid', 'grey') else None
        if mode == 'ghost':
            fill = a(col, 0.25)
        c.circ(px, py, r, fill=fill, outline=col, w=3)
        dx, dy = math.cos(th), -math.sin(th)
        tip = (px + dx * r * 1.75, py + dy * r * 1.75)
        l = (px + math.cos(th + 0.95) * r, py - math.sin(th + 0.95) * r)
        rr = (px + math.cos(th - 0.95) * r, py - math.sin(th - 0.95) * r)
        c.poly([tip, l, rr], fill=fill if fill else (
            (33, 37, 45) if self.dark else WHITE), outline=col, w=3)

    def cone(self, c, x, y, th, rng=TAG_RANGE, fov=FOV, col=ORANGE, al=0.16):
        pts = [self.m(x, y)]
        for k in range(13):
            ang = th - fov / 2 + fov * k / 12
            pts.append(self.m(x + rng * math.cos(ang), y + rng * math.sin(ang)))
        c.poly(pts, fill=a(col, al), outline=a(col, 0.55), w=1)

    def path(self, c, pts, fill, w=4, dash=None):
        if len(pts) >= 2:
            c.line([self.m(*p) for p in pts], fill, w, dash)

    def grid(self, c, states, r=5.5, alpha=1.0):
        cols = {'safe': GREEN, 'unknown': UNK, 'near': YEL, 'danger': RED}
        for (i, j), st in states.items():
            px, py = self.m(i * STEP, j * STEP)
            al = alpha * (0.55 if st == 'unknown' else 1.0)
            rr = r * (1.25 if st == 'danger' else 1.0)
            c.circ(px, py, rr, fill=a(cols[st], al))


def sees(x, y, cam, tid):
    tx, ty, yaw = TAGS[tid]
    d = math.hypot(tx - x, ty - y)
    if d > TAG_RANGE or d < 0.3:
        return False
    ang = math.atan2(ty - y, tx - x)
    diff = (ang - cam + math.pi) % (2 * math.pi) - math.pi
    if abs(diff) > FOV / 2:
        return False
    n = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)))
    return (n[0] * (x - tx) + n[1] * (y - ty)) / d > 0.25


def plen(pts):
    return sum(math.hypot(b[0] - p[0], b[1] - p[1])
               for p, b in zip(pts, pts[1:]))


def along(pts, d):
    """Position and heading at distance d along a polyline."""
    d = max(0.0, d)
    th = 0.0
    for p, b in zip(pts, pts[1:]):
        L = math.hypot(b[0] - p[0], b[1] - p[1])
        if L < 1e-9:
            continue
        th = math.atan2(b[1] - p[1], b[0] - p[0])
        if d <= L:
            return p[0] + (b[0] - p[0]) * d / L, p[1] + (b[1] - p[1]) * d / L, th
        d -= L
    return pts[-1][0], pts[-1][1], th


def rest(pts, d):
    """The part of a polyline beyond distance d."""
    x, y, _ = along(pts, d)
    out = [(x, y)]
    for i, (p, b) in enumerate(zip(pts, pts[1:])):
        L = math.hypot(b[0] - p[0], b[1] - p[1])
        if d < L:
            out += pts[i + 1:]
            break
        d -= L
    return out


# ---------------------------------------------------------------- grid
def node_states(visited, danger):
    st = {}
    for i in range(NX):
        for j in range(NY):
            n = (i, j)
            if n in danger:
                st[n] = 'danger'
            elif any((i + di, j + dj) in danger
                     for di in (-1, 0, 1) for dj in (-1, 0, 1)):
                st[n] = 'near'
            elif n in visited:
                st[n] = 'safe'
            else:
                st[n] = 'unknown'
    return st


def visit_order(pts, radius=0.2):
    """node -> distance along pts at which the robot first reaches it."""
    out = {}
    L = plen(pts)
    d = 0.0
    while d <= L + 1e-6:
        x, y, _ = along(pts, d)
        for i in range(max(0, int((x - radius) / STEP)),
                       min(NX, int((x + radius) / STEP) + 2)):
            for j in range(max(0, int((y - radius) / STEP)),
                           min(NY, int((y + radius) / STEP) + 2)):
                if (i, j) not in out and math.hypot(
                        i * STEP - x, j * STEP - y) <= radius:
                    out[(i, j)] = d
        d += 0.04
    return out


WEIGHT = {'safe': 1.0, 'unknown': 3.0, 'near': 7.0}


def node_w(st, n):
    s = st[n]
    if s == 'danger':
        return math.inf
    if s == 'near':
        # +6 on top of what the node itself is; treat as visited-or-not
        return 7.0
    return WEIGHT[s]


def astar(st, start, goal):
    openq = [(0.0, 0.0, start, None)]
    came, g, order = {}, {start: 0.0}, []
    while openq:
        _, gc, n, par = heapq.heappop(openq)
        if n in came:
            continue
        came[n] = par
        order.append(n)
        if n == goal:
            break
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if not (di or dj):
                    continue
                m = (n[0] + di, n[1] + dj)
                if not (0 <= m[0] < NX and 0 <= m[1] < NY) or m in came:
                    continue
                w = (node_w(st, n) + node_w(st, m)) / 2
                if math.isinf(w):
                    continue
                ng = gc + math.hypot(di, dj) * STEP * w
                if ng < g.get(m, math.inf):
                    g[m] = ng
                    h = math.hypot(m[0] - goal[0], m[1] - goal[1]) * STEP
                    heapq.heappush(openq, (ng + h, ng, m, n))
    path, n = [], goal
    while n is not None and n in came:
        path.append(n)
        n = came[n]
    return path[::-1], order


def seg_cost(st, p, q):
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    k = max(2, int(L / 0.05))
    tot = 0.0
    for s in range(k + 1):
        x = p[0] + (q[0] - p[0]) * s / k
        y = p[1] + (q[1] - p[1]) * s / k
        n = (min(NX - 1, max(0, round(x / STEP))),
             min(NY - 1, max(0, round(y / STEP))))
        w = node_w(st, n)
        if math.isinf(w):
            return math.inf
        tot += w
    return tot / (k + 1) * L


def straighten(st, pts):
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1:
            base = sum(seg_cost(st, pts[k], pts[k + 1]) for k in range(i, j))
            if seg_cost(st, pts[i], pts[j]) <= base * 1.02 + 1e-6:
                break
            j -= 1
        out.append(pts[j])
        i = j
    return out


def nearest_node(p):
    return (min(NX - 1, max(0, round(p[0] / STEP))),
            min(NY - 1, max(0, round(p[1] / STEP))))


def plan(st, p, q):
    nodes, order = astar(st, nearest_node(p), nearest_node(q))
    raw = [p] + [(i * STEP, j * STEP) for i, j in nodes] + [q]
    return straighten(st, raw), raw, order


# exploration drive used by the grid scene, and what was learned from it
EXPLORE = [(0.5, 0.5), (4.5, 0.5), (4.5, 2.5), (0.5, 2.5), (0.5, 1.5),
           (1.8, 1.5)]
EXPLORE_VIS = visit_order(EXPLORE)
DANGER1 = {(9, 6)}
DANGER2 = {(9, 6), (12, 6), (10, 8)}
LEARNED = node_states(set(EXPLORE_VIS), DANGER2)


# ---------------------------------------------------------------- scenes
def s_title(c, t, T):
    c.text(W / 2, 250, 'EmbodiedAgent', 68, a(INK, ramp(t, 0.2, 0.6)), True,
           'mm')
    c.text(W / 2, 345, '没有里程计的小车，如何在房间里认路', 34,
           a(MUTE, ramp(t, 0.8, 0.6)), False, 'mm')
    for k, s in enumerate(('我在哪？', '哪里能走？', '怎么过去？')):
        al = ramp(t, 1.6 + 0.35 * k, 0.5)
        x = W / 2 + (k - 1) * 250
        c.rect(x - 105, 440, x + 105, 500, fill=a(BLUE, 0.1 * al),
               outline=a(BLUE, al), w=2, r=12)
        c.text(x, 470, s, 27, a(BLUE, al), True, 'mm')
    c.text(W / 2, 600, '示意动画 · 基于 docs/TECHNICAL_DESIGN.md', 18,
           a(MUTE, ramp(t, 2.6)), False, 'mm')


def draw_car(c, cx, cy, sc=1.0, sonar=True, spin=0.0):
    w, h = 150 * sc, 110 * sc
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = cx + sx * w * 0.33, cy + sy * h * 0.56
            c.rect(x - 26 * sc, y - 11 * sc, x + 26 * sc, y + 11 * sc,
                   fill=(60, 66, 76), r=5)
            for k in range(4):
                o = ((k * 13 + spin) % 52 - 26) * sc
                c.line([(x + o, y - 10 * sc), (x + o + 8 * sc, y + 10 * sc)],
                       a((170, 176, 186), 1), 2)
    c.rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, fill=(224, 232, 245),
           outline=BLUE, w=3, r=14)
    c.circ(cx + w * 0.26, cy, 15 * sc, fill=INK)
    c.circ(cx + w * 0.26, cy, 7 * sc, fill=(120, 170, 250))
    if sonar:
        c.rect(cx + w / 2 - 6, cy - 22 * sc, cx + w / 2 + 6, cy + 22 * sc,
               fill=(120, 128, 140), r=3)


def s_problem(c, t, T):
    c.header('01', '硬件约束：一切设计的前提')
    cx, cy = 300, 330
    pts = [(cx + 85, cy)]
    for k in range(9):
        ang = math.radians(-11 + 22 * k / 8)
        pts.append((cx + 85 + 300 * math.cos(ang), cy + 300 * math.sin(ang)))
    c.poly(pts, fill=a(ORANGE, 0.16 * ramp(t, 3.2)))
    draw_car(c, cx, cy, 1.15)
    c.text(cx, cy + 115, '麦克纳姆四轮 · 树莓派 5', 20, MUTE, False, 'ma')
    c.text(cx + 330, cy - 62, '唯一的超声', 19, a(ORANGE, ramp(t, 3.2)), True,
           'mm')
    c.text(cx + 330, cy - 38, '只看正前方', 17, a(ORANGE, ramp(t, 3.2)), False,
           'mm')
    rows = [(0.8, '没有里程计', '不知道轮子实际转了多少', RED),
            (1.8, '没有 IMU', '不知道车身实际转了多少度', RED),
            (3.2, '一个朝前的超声', '只能发现正前方、够高够大的障碍', ORANGE),
            (4.3, '相机离地 15 cm', '640×480，视角很低，不能上仰', ORANGE)]
    y = 150
    for t0, head, sub, col in rows:
        al = ramp(t, t0)
        if al > 0:
            if col == RED:
                c.cross(735, y + 22, 11, a(RED, al), 5)
            else:
                c.circ(735, y + 22, 10, outline=a(col, al), w=4)
            c.text(765, y, head, 28, a(INK, al), True)
            c.text(765, y + 40, sub, 20, a(MUTE, al))
        y += 96
    al = ramp(t, 5.6, 0.6)
    c.rect(700, 545, 1220, 610, fill=a(BLUE, 0.1 * al), outline=a(BLUE, al),
           w=2, r=12)
    c.text(960, 577, '所有运动都是开环的：发出指令，然后只能假设', 21,
           a(BLUE, al), True, 'mm')
    c.caption('程序发出“前进 1.8 秒”，却不知道车到底走了多远' if t > 5.6 else
              '先看硬件：它缺什么')


def s_arch(c, t, T):
    c.header('02', '总体架构：三个角色')
    boxes = [(90, 250, 250, 470, '手机', 'Telegram', []),
             (430, 170, 800, 550, '笔记本', 'Windows · RTX 4060',
              ['YOLOv8x 目标检测', 'AprilTag 定位', '语义地图 / 通行格网',
               '路径规划与导航', '导航窗口']),
             (980, 170, 1210, 550, '树莓派 5', 'ROS2 Humble',
              ['模式状态机', '电机 / 云台', '相机', '超声'])]
    for k, (x0, y0, x1, y1, name, sub, items) in enumerate(boxes):
        al = ramp(t, 0.3 + 0.5 * k, 0.5)
        c.rect(x0, y0, x1, y1, fill=a((243, 247, 253), al), outline=a(BLUE, al),
               w=3, r=14)
        c.text(x0 + 22, y0 + 18, name, 30, a(INK, al), True)
        c.text(x0 + 22, y0 + 62, sub, 17, a(MUTE, al))
        for i, s in enumerate(items):
            c.circ(x0 + 30, y0 + 122 + i * 44, 4, fill=a(BLUE, al))
            c.text(x0 + 46, y0 + 106 + i * 44, s, 21, a(INK, al))

    def link(x0, x1, y, label, rev, t0):
        al = ramp(t, t0)
        if al <= 0:
            return
        if rev:
            c.arrow(x1, y, x0, y, a(BLUE, al), 3)
        else:
            c.arrow(x0, y, x1, y, a(BLUE, al), 3)
        c.text((x0 + x1) / 2, y - 22, label, 17, a(BLUE, al), False, 'mm')
        u = ((t - t0) * 0.9) % 1.0
        px = x1 - (x1 - x0) * u if rev else x0 + (x1 - x0) * u
        c.circ(px, y, 6, fill=a(ORANGE, al))

    link(262, 418, 330, '一句话指令', False, 1.8)
    link(262, 418, 400, '文字 / 照片', True, 2.2)
    link(812, 968, 270, '运动指令', False, 2.8)
    link(812, 968, 340, '事件', True, 3.2)
    link(812, 968, 410, '画面', True, 3.6)
    link(812, 968, 480, '检测结果', False, 4.0)
    al = ramp(t, 5.0, 0.6)
    c.text(W / 2, 606, '树莓派只做“反射”，笔记本做“思考”', 28, a(INK, al), True,
           'mm')
    c.caption('重计算放笔记本：树莓派上跑 YOLO 会让电池保护断电' if t > 5.6
              else '')


MAPL = dict(x0=70, y0=140, scale=148)        # left-hand map panel


def s_loc(c, t, T):
    c.header('03', '定位：我在哪')
    M = Map(**MAPL)
    PX = 860
    if t < 7.0:                                  # --- A: a tag gives a fix
        x, y = 1.55, 1.25
        th = math.atan2(0.8 - y, 0.0 - x)
        seen = t > 1.2
        M.room(c, hi=(0,) if seen else ())
        M.cone(c, x, y, th)
        if seen:
            c.line([M.m(x, y), M.m(0, 0.8)], a(ORANGE, 1), 3, (9, 6))
        M.robot(c, x, y, th, 'solid' if seen else 'grey')
        c.text(PX, 150, '看到 AprilTag', 28, INK, True)
        c.bullets(PX, 205, [
            (1.2, 'tag 的位置事先量好'),
            (2.0, '画面里的大小和形变'),
            (2.8, '→ 反算出小车位置与朝向')], t)
        al = ramp(t, 4.0)
        if al > 0:
            c.text(PX, 365, '不是每个 tag 都同样可信', 23, a(INK, al), True)
            c.rect(PX + 20, 420, PX + 90, 490, fill=a(INK, al))
            c.text(PX + 55, 500, '正视', 19, a(MUTE, al), False, 'ma')
            c.text(PX + 55, 528, '朝向散布 10°', 19, a(RED, al), True, 'ma')
            c.poly([(PX + 225, 428), (PX + 270, 414), (PX + 270, 496),
                    (PX + 225, 482)], fill=a(INK, al))
            c.text(PX + 248, 500, '斜视', 19, a(MUTE, al), False, 'ma')
            c.text(PX + 248, 528, '朝向散布 0.1°', 19, a(GREEN, al), True, 'ma')
        c.caption('多个 tag 可见时，朝向取自最斜视的那个' if t > 4.0 else
                  '墙上的 AprilTag 是唯一的绝对位置来源')
    elif t < 14.0:                               # --- B: pan-tilt aiming
        u = t - 7.0
        x, y, th = 2.6, 1.5, 0.0
        keys = [(0.0, 0.0), (1.6, 0.0), (2.8, 40.0), (7.0, 40.0)]
        pan = keys[-1][1]
        for (ta, pa), (tb, pb) in zip(keys, keys[1:]):
            if ta <= u <= tb:
                pan = pa + (pb - pa) * ease((u - ta) / (tb - ta))
        cam = th + math.radians(pan)
        seen = u > 3.4 and sees(x, y, cam, 2)
        M.room(c, hi=(2,) if seen else ())
        M.cone(c, x, y, cam)
        if seen:
            c.line([M.m(x, y), M.m(3.6, 3.0)], a(ORANGE, 1), 3, (9, 6))
        M.robot(c, x, y, th, 'solid' if seen else 'grey')
        px, py = M.m(x, y)
        c.text(px, py + 44, '车身不动', 17, MUTE, False, 'mm')
        c.text(PX, 150, '云台对准', 28, INK, True)
        c.bullets(PX, 205, [
            (0.2, '正前方的 tag 太远，认不出'),
            (1.6, '只转相机，车身不动'),
            (3.4, '找到 tag → 重新定位'),
            (4.6, '扫完仍没有，才转车身')], u)
        al = ramp(u, 4.6)
        c.text(PX, 420, '相机视野', 19, a(ORANGE, al), True)
        c.text(PX, 450, '识别距离约 2 米（640×480）', 19, a(MUTE, al))
        c.caption('主动去看 tag，而不是等车头碰巧对着它')
    else:                                        # --- C: dead reckoning
        u = t - 14.0
        x0, y0, th = 2.6, 1.5, math.pi
        prog = ease(clamp((u - 1.0) / 2.6))
        tx = x0 - 0.75 * prog                    # where it really is
        ex = x0 - 0.45 * prog                    # where it thinks it is
        fixed = u > 5.2
        if fixed:
            ex = tx + (ex - tx) * (1 - ease((u - 5.2) / 0.5))
        cam = th + math.radians(-35) * ease(clamp((u - 4.2) / 0.8))
        M.room(c, hi=(7,) if fixed else ())
        if not fixed:
            M.robot(c, tx, y0, th, 'ghost')
            px, py = M.m(tx, y0)
            c.text(px, py + 44, '实际位置', 16, MUTE, False, 'mm')
            ex_px, ey_px = M.m(ex, y0)
            c.circ(ex_px, ey_px, (0.16 + 0.42 * prog) * M.s,
                   outline=a(BLUE, 0.5), w=2)
        else:
            M.cone(c, tx, y0, cam)
            c.line([M.m(tx, y0), M.m(0, 2.3)], a(ORANGE, 1), 3, (9, 6))
        M.robot(c, ex, y0, th, 'solid' if fixed else 'hollow')
        if not fixed and u > 1.0:
            px, py = M.m(ex, y0)
            c.text(px, py - 46, '推算位置', 16, BLUE, True, 'mm')
        c.text(PX, 150, '航位推算', 28, INK, True)
        c.bullets(PX, 205, [
            (0.2, '看不到 tag 时撑一会儿'),
            (1.0, '上次定位 + 之后发出的指令'),
            (2.6, '误差越积越大'),
            (3.6, '有效期：5 秒 或 0.5 米'),
            (5.2, '新定位到来 → 立刻校正', GREEN)], u)
        al = ramp(u, 2.6)
        c.rect(PX, 445, PX + 350, 525, fill=a(YEL, 0.16 * al),
               outline=a(YEL, al), w=2, r=10)
        c.text(PX + 16, 456, '指令 0.15 m/s，实测 0.25 m/s', 19, a(INK, al),
               True)
        c.text(PX + 16, 487, '电机有最低占空比，需要标定', 18, a(MUTE, al))
        c.caption('空心 = 推算，实心 = tag 定位')


def s_grid(c, t, T):
    c.header('04', '通行格网：哪里能走')
    M = Map(**MAPL)
    PX = 860
    L = plen(EXPLORE)
    t_drive0, t_block = 1.2, 11.2
    d = L * clamp((t - t_drive0) / (t_block - t_drive0))
    visited = {n for n, dv in EXPLORE_VIS.items() if dv <= d and t > t_drive0}
    danger = DANGER1 if t > t_block + 0.5 else set()
    M.room(c, obstacle=1.0, tags=True)
    M.grid(c, node_states(visited, danger), alpha=ramp(t, 0.3, 0.6))
    x, y, th = along(EXPLORE, d)
    if t > t_block + 1.4:
        x -= 0.35 * ease((t - t_block - 1.4) / 1.0)
    blocked = t_block <= t < t_block + 1.4
    if t > t_block - 0.8 and t < t_block + 1.4:
        px, py = M.m(x, y)
        col = RED if blocked else ORANGE
        c.poly([(px, py), (px + 0.5 * M.s, py - 14), (px + 0.5 * M.s, py + 14)],
               fill=a(col, 0.35))
    if blocked:
        px, py = M.m(x, y)
        c.text(px, py - 44, '受阻！', 22, RED, True, 'mm')
    M.robot(c, x, y, th, 'solid')
    c.text(PX, 140, '让小车记住自己的经历', 26, INK, True)
    legend = [(0.4, UNK, '未知', '没去过', '代价 3'),
              (1.4, GREEN, '安全', '走过', '代价 1'),
              (t_block + 0.5, RED, '危险', '被挡过 / 卡过', '不可通过'),
              (t_block + 1.0, YEL, '紧邻危险', '挨着红点', '代价 +6')]
    yy = 200
    for t0, col, name, why, cost in legend:
        al = ramp(t, t0)
        c.circ(PX + 12, yy + 17, 11, fill=a(col, al))
        c.text(PX + 38, yy, name, 23, a(INK, al), True)
        c.text(PX + 150, yy + 3, why, 19, a(MUTE, al))
        c.text(PX + 300, yy + 3, cost, 19, a(INK, al))
        yy += 52
    c.bullets(PX, 430, [
        (3.0, '除了 tag，不需要任何预先配置'),
        (6.0, '0.25 m 间距，容忍 10–30 cm 误差'),
        (t_block + 2.0, '危险点之后开过两次 → 恢复安全')], t, gap=42, sz=20)
    if t < t_drive0:
        cap = '在 tag 的外包矩形上铺一张格网，起初全是未知'
    elif t < t_block:
        cap = '走过的地方，就是能走的'
    else:
        cap = '超声报受阻 → 车头前方一格标红，周围标黄'
    c.caption(cap)


PLAN_S, PLAN_G = (0.5, 1.5), (4.5, 1.5)
PLAN_PATH, PLAN_RAW, PLAN_ORDER = plan(LEARNED, PLAN_S, PLAN_G)


def s_plan(c, t, T):
    c.header('05', '路径规划：优先走已知安全的路')
    M = Map(**MAPL)
    PX = 860
    M.room(c, obstacle=1.0, tags=False)
    M.grid(c, LEARNED)
    if 3.0 < t < 7.4:
        k = int(len(PLAN_ORDER) * clamp((t - 3.0) / 3.6))
        for n in PLAN_ORDER[:k]:
            px, py = M.m(n[0] * STEP, n[1] * STEP)
            c.circ(px, py, 10, outline=a(INK, 0.45), w=2)
    al = 1 - ramp(t, 7.0, 0.6) * 0.75
    M.path(c, [PLAN_S, PLAN_G], a(RED, al), 3, (10, 7))
    cx, cy = M.m(2.25, 1.5)
    c.cross(cx, cy, 13, a(RED, al), 5)
    if t > 7.0:
        M.path(c, PLAN_RAW, a(MUTE, 0.6 * (1 - 0.6 * ramp(t, 9.0))), 2)
    if t > 9.0:
        Lp = plen(PLAN_PATH)
        dr = Lp * ease((t - 10.6) / 3.4) if t > 10.6 else 0.0
        M.path(c, rest(PLAN_PATH, dr), INK, 5)
        for p in PLAN_PATH[1:-1]:
            px, py = M.m(*p)
            c.circ(px, py, 7, fill=WHITE, outline=INK, w=3)
        x, y, th = along(PLAN_PATH, dr)
    else:
        x, y, th = PLAN_S[0], PLAN_S[1], 0.0
    gx, gy = M.m(*PLAN_G)
    c.circ(gx, gy, 15, outline=BLUE, w=4)
    c.circ(gx, gy, 5, fill=BLUE)
    c.text(gx + 40, gy, '目标', 18, BLUE, True, 'mm')
    M.robot(c, x, y, th, 'solid')
    c.text(PX, 140, '格网上的 A* 搜索', 26, INK, True)
    c.bullets(PX, 195, [
        (0.5, '直线最短，但穿过未知区和危险区', RED),
        (3.0, '代价 = 距离 × 格点权重'),
        (4.2, '未知是安全的 3 倍：宁可多绕两倍的路'),
        (7.0, '搜出一串相邻格点'),
        (9.0, '拉直：合并成两三个拐点'),
        (10.6, '沿走熟的路绕过去', GREEN)], t, gap=46, sz=20)
    al = ramp(t, 10.6)
    c.rect(PX, 500, PX + 360, 580, fill=a(GREEN, 0.12 * al),
           outline=a(GREEN, al), w=2, r=10)
    c.text(PX + 16, 511, '实测：直线 3 米多，绕行 4.84 m', 19, a(INK, al), True)
    c.text(PX + 16, 542, '0% 未知，不可通行区一次没进', 18, a(MUTE, al))
    c.caption('走过的路总能原路退回：永远有一条已知安全的退路'
              if t > 10.6 else '（多跑几次之后的格网）')


PULSE_PATH = [(0.5, 2.5), (3.5, 2.5), (4.0, 0.8)]


def s_pulse(c, t, T):
    c.header('06', '导航：走一步，停一下，看一眼')
    M = Map(**MAPL)
    PX = 860
    M.room(c, obstacle=1.0, hi=(4,) if t > 9.6 else ())
    M.grid(c, LEARNED, alpha=0.55)
    L = plen(PULSE_PATH)
    n_p = math.ceil(L / 0.45)
    cyc, mv = 0.82, 0.5
    u = max(0.0, t - 0.8)
    k = min(n_p, int(u / cyc))
    frac = clamp((u - k * cyc) / mv) if k < n_p else 0.0
    d = min(L, (k + ease(frac)) * 0.45)
    moving = k < n_p and frac < 1.0 and t > 0.8
    phase = 0 if t < 0.8 else (1 if moving else 2)
    done_t = 0.8 + n_p * cyc
    x, y, th = along(PULSE_PATH, d)
    sx, sy = M.m(4.0, 0.8)
    c.circ(sx, sy, 0.3 * M.s, outline=a(BLUE, 0.8), w=2)
    c.text(sx - 6, sy + 0.3 * M.s + 16, '停靠点', 17, BLUE, True, 'mm')
    M.path(c, rest(PULSE_PATH, d), INK, 4)
    for i in range(1, k + 1):
        px, py, _ = along(PULSE_PATH, min(L, i * 0.45))
        qx, qy = M.m(px, py)
        c.circ(qx, qy, 4, fill=a(BLUE, 0.7))
    if t > done_t:
        th = th + ((0.0 - th + math.pi) % (2 * math.pi) - math.pi) * ease(
            (t - done_t) / 0.7)
        phase = 3
        if t > done_t + 0.8:
            M.cone(c, x, y, th, rng=1.2)
    M.robot(c, x, y, th, 'hollow' if moving else 'solid')
    if not moving and t > 0.8 and t < done_t:
        px, py = M.m(x, y)
        r = 22 + 30 * clamp((u - k * cyc - mv) / (cyc - mv))
        c.circ(px, py, r, outline=a(GREEN, 0.8 - 0.8 * (r - 22) / 30), w=3)
    c.text(PX, 140, '没有里程计，就不能边走边纠正', 23, INK, True)
    steps = ['发一条短指令（最多 0.45 m）', '等它执行完',
             '停 2 秒，画面稳定后重新定位', '根据新位姿决定下一步']
    act = {0: -1, 1: 0, 2: 2, 3: -1}[phase]
    if phase == 1 and frac > 0.6:
        act = 1
    if phase == 2 and (u - k * cyc - mv) / (cyc - mv) > 0.6:
        act = 3
    for i, s in enumerate(steps):
        yy = 195 + i * 66
        on = (i == act)
        c.rect(PX, yy, PX + 365, yy + 48, fill=a(BLUE, 0.92 if on else 0.07),
               outline=a(BLUE, 1), w=2, r=10)
        c.text(PX + 18, yy + 24, s, 20, WHITE if on else INK, on, 'lm')
        if i < 3:
            c.arrow(PX + 182, yy + 50, PX + 182, yy + 64, a(BLUE, 1), 2, 7)
    al = ramp(t, done_t)
    c.text(PX, 478, '去 tag：停在它前方 ≥ 1 m', 21, a(INK, al), True)
    c.text(PX, 512, '相机很低，太近反而看不见', 19, a(MUTE, al))
    al = ramp(t, done_t + 0.8)
    c.text(PX, 548, '按画面把 tag 居中 → 到达', 21, a(GREEN, al), True)
    c.caption('回原点：94 秒 → 约 14 秒' if t > done_t + 0.8 else
              '慢，但每一步之后的位姿都是可信的')


def cam_view(c, x, y, w, h, label):
    c.rect(x, y, x + w, y + h, fill=(214, 220, 228), outline=INK, w=2, r=6)
    c.rect(x + 2, y + h * 0.58, x + w - 2, y + h - 2, fill=(176, 160, 140))
    c.rect(x + w * 0.56, y + 8, x + w * 0.63, y + h * 0.78, fill=(92, 70, 52))
    c.rect(x + w * 0.16, y + h * 0.2, x + w * 0.4, y + h * 0.6,
           fill=(150, 165, 185))
    for k in range(9):
        xx = x + 10 + k * (w - 20) / 8
        c.line([(xx, y + h * 0.62), (xx - 8, y + h - 6)], a((140, 124, 104), 1),
               2)
    c.text(x + w / 2, y + h + 8, label, 18, MUTE, False, 'ma')


def s_stuck(c, t, T):
    c.header('07', '异常处理：被看不见的东西卡住')
    cx, cy = 250, 350
    back = 70 * ease((t - 8.0) / 1.2) if t > 8.0 else 0.0
    cx -= back
    pts = [(cx + 90, cy)]
    for k in range(7):
        ang = math.radians(-9 + 18 * k / 6)
        pts.append((cx + 90 + 250 * math.cos(ang), cy + 250 * math.sin(ang)))
    c.poly(pts, fill=a(ORANGE, 0.15))
    c.text(cx + 250, cy - 62, '超声波束', 17, ORANGE, False, 'mm')
    spinning = 1.0 < t < 5.6
    jit = math.sin(t * 40) * 1.5 if spinning else 0.0
    if 1.0 < t < 7.2:                              # what DR believes
        g = 150 * ease((t - 1.0) / 3.0)
        if t > 6.6:
            g *= 1 - ease((t - 6.6) / 0.5)
        c.rect(cx + g - 86, cy - 63, cx + g + 86, cy + 63,
               outline=a(BLUE, 0.7), w=2, r=14)
        if g > 60:
            c.text(cx + g, cy - 84, '推算以为走到了这里', 17, BLUE, True, 'mm')
    draw_car(c, cx + jit, cy, 1.15, spin=t * 60 if spinning else 0.0)
    if t > 6.6:                                   # nodes marked dangerous
        for ox in (0, 125):
            c.circ(250 + ox, 350, 13, fill=a(RED, ramp(t, 6.6)),
                   outline=a(WHITE, ramp(t, 6.6)), w=2)
        c.text(312, 246, '标记危险', 18, a(RED, ramp(t, 6.6)), True, 'mm')
    lx, ly = 250 + 104, 350 + 52
    c.circ(lx, ly, 11, fill=(92, 70, 52))
    c.text(lx + 20, ly + 8, '椅子腿（波束外）', 18, (92, 70, 52), True)
    if spinning:
        c.text(cx, cy + 108, '电机在转，车没动', 20, RED, True, 'mm')
    al = ramp(t, 3.6)
    if al > 0 and t < 8.2:
        cam_view(c, 90, 500, 170, 100, '前进前')
        cam_view(c, 300, 500, 170, 100, '前进后')
        c.text(280, 550, '≈', 34, a(INK, al), True, 'mm')
        c.text(500, 520, '两帧几乎一样', 21, a(INK, al), True)
        c.text(500, 554, '相关度 ≥ 0.6 → 没动 → 卡住', 21, a(RED, ramp(t, 4.6)),
               True)
    PX = 800
    c.text(PX, 140, '三道防线', 26, INK, True)
    rows = [(0.4, '反射', '树莓派', '超声测到障碍，立即停车'),
            (1.6, '感知', '笔记本', '指令执行完，车却没动'),
            (6.6, '认知', '笔记本', '标入格网，以后绕开')]
    for i, (t0, lv, who, what) in enumerate(rows):
        al = ramp(t, t0)
        yy = 195 + i * 76
        on = (i == 1 and 1.6 < t < 6.6) or (i == 2 and t >= 6.6)
        c.rect(PX, yy, PX + 430, yy + 60, fill=a(BLUE, (0.9 if on else 0.07) * al),
               outline=a(BLUE, al), w=2, r=10)
        c.text(PX + 16, yy + 30, lv, 22, a(WHITE if on else INK, al), True, 'lm')
        c.text(PX + 78, yy + 30, who, 17, a(WHITE if on else MUTE, al), False,
               'lm')
        c.text(PX + 148, yy + 30, what, 19, a(WHITE if on else INK, al), False,
               'lm')
    c.bullets(PX, 440, [
        (4.6, '直接验证：指令之后车到底动没动'),
        (5.4, '没有证据时一律当作“动了”'),
        (6.6, '撤销推算 → 标红 → 后退 → 重新规划', RED)], t, gap=44, sz=20)
    c.caption('注：“判为卡住”这条路径尚未在真机上验证' if t > 8.2 else
              '超声只看得见正前方够高够大的东西')


# --- full tour used by the demo scene
TOUR = [0, 7, 1, 2, 3, 4, 5, 6]
STAND = {0: (1.0, 0.8), 7: (1.0, 2.3), 1: (1.2, 2.0), 2: (3.6, 2.25),
         3: (4.0, 2.2), 4: (4.0, 0.8), 5: (3.8, 1.0), 6: (1.4, 1.0)}
DEMO_START = (2.0, 0.5)


def _build_tour():
    legs, p = [], DEMO_START
    for tid in TOUR:
        pts, _, _ = plan(LEARNED, p, STAND[tid])
        legs.append((tid, pts))
        p = STAND[tid]
    return legs


LEGS = _build_tour()
DEMO_T0, DEMO_MOVE, DEMO_DWELL = 1.2, 13.6, 0.55
_TOT = sum(plen(pts) for _, pts in LEGS)
SCHED = []
_t = DEMO_T0
for _tid, _pts in LEGS:
    _dur = DEMO_MOVE * plen(_pts) / _TOT
    SCHED.append((_t, _t + _dur, _tid, _pts))
    _t += _dur + DEMO_DWELL
DEMO_END = _t
DEMO_ALL = [DEMO_START] + [q for _, pts in LEGS for q in pts[1:]]
DEMO_VIS = visit_order(DEMO_ALL)


def s_demo(c, t, T):
    c.header('08', '运行效果：一句“绕室”', dark=True)
    M = Map(x0=60, y0=100, scale=150, dark=True)
    idx, x, y, th, remain, arrived, d_all = 0, *DEMO_START, 0.0, 0.0, [], 0.0
    route = []
    acc = 0.0
    for i, (t0, t1, tid, pts) in enumerate(SCHED):
        L = plen(pts)
        if t >= t1:
            arrived.append((tid, t1))
            x, y, _ = along(pts, L)
            tx, ty, _ = TAGS[tid]
            th = math.atan2(ty - y, tx - x)
            acc += L
            d_all = acc
            idx = i + 1
            continue
        if t >= t0:
            d = L * ease((t - t0) / (t1 - t0))
            x, y, th = along(pts, d)
            route = rest(pts, d)
            remain = L - d
            d_all = acc + d
            idx = i
        break
    visited = set(EXPLORE_VIS) | {n for n, dv in DEMO_VIS.items()
                                  if dv <= d_all and t > DEMO_T0}
    M.room(c, obstacle=0.8, hi=())
    M.grid(c, node_states(visited, DANGER2), r=5)
    goal = TOUR[min(idx, len(TOUR) - 1)]
    if route:
        M.path(c, route, WHITE, 4)
        gx, gy = M.m(*STAND[goal])
        c.circ(gx, gy, 13, outline=WHITE, w=3)
    fix = any(sees(x, y, th + math.radians(pan), tid)
              for tid in TAGS for pan in (-60, -30, 0, 30, 60))
    M.tag(c, goal, hi=True) if idx < len(TOUR) else None
    M.robot(c, x, y, th, 'solid' if fix else 'hollow')
    for tid, ta in arrived:
        if t - ta < DEMO_DWELL:
            px, py = M.m(x, y)
            c.circ(px, py, 20 + 60 * (t - ta) / DEMO_DWELL,
                   outline=a(WHITE, 1 - (t - ta) / DEMO_DWELL), w=3)
    sx0, sy0 = M.m(0, 0)
    sx1 = M.m(ROOM_W, 0)[0]
    c.rect(sx0, sy0 + 42, sx1, sy0 + 80, fill=(44, 49, 58), r=8)
    if idx < len(TOUR) and t >= DEMO_T0:
        s = '绕室 %d/8 · 去 tag %d · 剩 %.1f m · 位姿：%s' % (
            len(arrived), goal, remain, 'tag 定位' if fix else '推算')
    elif idx >= len(TOUR):
        s = '绕室完成 · 8/8'
    else:
        s = '待命'
    c.text(sx0 + 16, sy0 + 61, s, 19, WHITE, False, 'lm')
    c.text(sx1 - 14, sy0 + 61, '示意 · 快放', 16, (160, 168, 180), False, 'rm')
    # phone
    PX0, PY0, PX1, PY1 = 900, 110, 1220, 630
    c.rect(PX0, PY0, PX1, PY1, fill=(238, 241, 245), outline=(90, 98, 110),
           w=4, r=30)
    c.rect(PX0 + 4, PY0 + 4, PX1 - 4, PY0 + 58, fill=(60, 132, 220), r=26)
    c.rect(PX0 + 4, PY0 + 34, PX1 - 4, PY0 + 58, fill=(60, 132, 220))
    c.text((PX0 + PX1) / 2, PY0 + 31, 'Telegram · 小车', 20, WHITE, True, 'mm')
    msgs = [(0.5, True, '绕室')]
    msgs += [(ta, False, '到达 tag %d，已拍照' % tid) for tid, ta in arrived]
    if idx >= len(TOUR):
        msgs.append((DEMO_END - DEMO_DWELL + 0.3, False, '绕室完成：8/8'))
    msgs = [m for m in msgs if t >= m[0]][-8:]
    yy = PY0 + 76
    for t0, mine, s in msgs:
        al = ramp(t, t0, 0.25)
        w = c.tw(s, 18) + 28
        if mine:
            c.rect(PX1 - 20 - w, yy, PX1 - 20, yy + 40, fill=a((60, 132, 220), al),
                   r=14)
            c.text(PX1 - 20 - w / 2, yy + 20, s, 18, a(WHITE, al), False, 'mm')
        else:
            c.rect(PX0 + 20, yy, PX0 + 20 + w, yy + 40, fill=a(WHITE, al),
                   outline=a(LINE, al), w=1, r=14)
            c.text(PX0 + 20 + w / 2, yy + 20, s, 18, a(INK, al), False, 'mm')
        yy += 50
    c.caption('实心 = tag 定位 · 空心 = 推算 · 白线 = 实时路线', dark=True)


def s_results(c, t, T):
    c.header('09', '实测结果')
    cards = [(0.4, '8 / 8', '绕室全部到达', '用时 6 分 23 秒', GREEN),
             (1.4, '94 s → 14 s', '回原点', '云台对准 + 相对目标 tag 定位', BLUE),
             (2.4, '34 cm → 6 cm', '不同 tag 的位置差异', '修正 tag 地图朝向之后',
              ORANGE)]
    for k, (t0, big, head, sub, col) in enumerate(cards):
        al = ramp(t, t0, 0.5)
        x0 = 70 + k * 390
        c.rect(x0, 150, x0 + 360, 400, fill=a(col, 0.08 * al), outline=a(col, al),
               w=3, r=16)
        c.text(x0 + 180, 225, big, 46, a(col, al), True, 'mm')
        c.text(x0 + 180, 300, head, 26, a(INK, al), True, 'mm')
        c.text(x0 + 180, 345, sub, 19, a(MUTE, al), False, 'mm')
    c.text(70, 440, '还没解决的', 24, a(INK, ramp(t, 3.6)), True)
    c.bullets(70, 485, [
        (3.6, 'tag 约 2 米外就认不出：运动时只有 37% 依据 tag 定位，57% 靠推算'),
        (4.6, '卡住检测的“卡住”一半尚未在真机上验证'),
        (5.4, '下一步：更高的相机分辨率，或更大的 tag')], t, gap=42, sz=21)


def s_end(c, t, T):
    al = ramp(t, 0.2, 0.6)
    c.text(W / 2, 270, '证据分级', 60, a(INK, al), True, 'mm')
    c.text(W / 2, 360, '每一条信息有多可信，决定它能用来做什么', 30,
           a(MUTE, ramp(t, 0.8, 0.6)), False, 'mm')
    al = ramp(t, 1.6, 0.6)
    for k, s in enumerate(('tag 定位 > 推算', '斜视 > 正视', '“车开过去了” > “超声没响”')):
        w = c.tw(s, 23, True) + 44
        x = [250, 560, 925][k]
        c.rect(x - w / 2, 440, x + w / 2, 496, fill=a(BLUE, 0.1 * al),
               outline=a(BLUE, al), w=2, r=12)
        c.text(x, 468, s, 23, a(BLUE, al), True, 'mm')
    c.text(W / 2, 600, 'EmbodiedAgent · docs/TECHNICAL_DESIGN.md', 18,
           a(MUTE, ramp(t, 2.2)), False, 'mm')


SCENES = [(s_title, 4.5, BG), (s_problem, 9.0, BG), (s_arch, 8.5, BG),
          (s_loc, 21.0, BG), (s_grid, 17.0, BG), (s_plan, 15.0, BG),
          (s_pulse, 13.5, BG), (s_stuck, 10.5, BG),
          (s_demo, DEMO_END + 2.0, DARK), (s_results, 8.5, BG),
          (s_end, 5.0, BG)]
TOTAL = sum(s[1] for s in SCENES)


def render(fn, t, T, bg, gt):
    c = Canvas(bg)
    fn(c, t, T)
    bar = (70, 76, 88) if bg == DARK else LINE
    c.rect(0, H - 5, W, H, fill=bar)
    c.rect(0, H - 5, W * gt / TOTAL, H, fill=BLUE)
    im = c.im.resize((W, H), Image.LANCZOS)
    f = min(t / 0.35, (T - t) / 0.35, 1.0)
    if f < 1.0:
        im = Image.blend(Image.new('RGB', (W, H), bg), im, max(0.0, f))
    return im


def main():
    args = sys.argv[1:]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'explainer.mp4')
    only = still = None
    i = 0
    while i < len(args):
        if args[i] == '--only':
            only = int(args[i + 1]); i += 2
        elif args[i] == '--still':
            still = float(args[i + 1]); i += 2
        else:
            out = args[i]; i += 1
    if still is not None:                     # one frame at global time T
        gt = 0.0
        for fn, T, bg in SCENES:
            if still < gt + T:
                render(fn, still - gt, T, bg, still).save(out)
                return
            gt += T
        return
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    gt, n = 0.0, 0
    for k, (fn, T, bg) in enumerate(SCENES):
        if only is None or only == k:
            for f in range(int(round(T * FPS))):
                t = f / FPS
                im = render(fn, t, T, bg, gt + t)
                vw.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
                n += 1
            print('scene %d %s: %.1fs' % (k, fn.__name__, T), flush=True)
        gt += T
    vw.release()
    print('wrote %s  %d frames  %.1fs' % (out, n, n / FPS))


if __name__ == '__main__':
    main()
