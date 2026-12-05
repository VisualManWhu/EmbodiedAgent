"""Cut the four-pane demo video from one recording session.

    python docs/video/compose_demo.py --rec REC_DIR --ext car.mp4 --tg tg.mp4 \
        [--plan plan.json] [--out demo.mp4]

Inputs
  REC_DIR   written by `laptop_detector.py --record` and `telegram_bot.py
            --record`: robot-camera frames, navigation-map renders, command
            times, all on the laptop clock.
  --ext     third-person footage of the car. Film the sync clock
            (`python laptop/demo_recorder.py`) for a second or two at some
            point; it is found automatically. Otherwise pass --ext-start.
  --tg      phone screen recording of the Telegram chat. Aligned by matching
            the first command's arrival to the first change on screen;
            adjust with --tg-shift, or pass --tg-start.

  --ext-start / --tg-start: laptop-clock time (epoch seconds) of that video's
  first frame, overriding the automatic alignment.

Plan (optional JSON): which stretches to show and how fast.
  {"segments": [{"start": 12.0, "end": 40.0, "speed": 1, "title": "回原点"},
                {"start": 95.0, "end": 480.0, "speed": 8, "title": "绕室"}]}
  start/end are seconds from the start of the recording. Without a plan the
  whole recording plays at 1x.

Layout, 1920 x 1080, chosen from the shape of the third-person footage:
  landscape                               portrait
  +-------------------------+----------+  +--------+-----------+----------+
  | third person            |          |  | third  | robot cam |          |
  +-----------+-------------+ Telegram |  | person +-----------+ Telegram |
  | robot cam | nav map     |          |  |        | nav map   |          |
  +-----------+-------------+----------+  +--------+-----------+----------+
"""
import argparse
import bisect
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'laptop'))
import demo_recorder as dr  # noqa: E402

W, H, FPS = 1920, 1080, 30
# (x, y, w, h) of each pane, for landscape and for portrait third-person
# footage (a phone held upright)
LAYOUTS = {
    'landscape': {'ext': (0, 0, 1280, 720), 'cam': (0, 720, 480, 360),
                  'map': (480, 720, 800, 360), 'tg': (1280, 0, 640, 1080)},
    'portrait': {'ext': (0, 0, 608, 1080), 'cam': (608, 0, 808, 540),
                 'map': (608, 540, 808, 540), 'tg': (1416, 0, 504, 1080)},
}
BG = (24, 27, 33)
FONT = r'C:\Windows\Fonts\msyh.ttc'
FONTB = r'C:\Windows\Fonts\msyhbd.ttc'


class Video:
    """Forward-only reader: frame nearest to a (non-decreasing) time."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f'cannot open {path}')
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.dur = self.n / self.fps
        self.i = -1
        self.frame = None

    def at(self, t):
        want = int(round(t * self.fps))
        if want < 0 or want >= self.n:
            return None
        if want < self.i or want > self.i + 5 * self.fps:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            self.i = want - 1
        while self.i < want:
            ok, f = self.cap.read()
            if not ok:
                return self.frame
            self.frame = f
            self.i += 1
        return self.frame


def find_sync_clock(path, near, scan_sec=None, step=0.2):
    """Laptop-clock time of the video's first frame, from the sync clock
    filmed somewhere in it. None if the clock is never seen."""
    v = Video(path)
    offs, t = [], 0.0
    end = v.dur if scan_sec is None else min(v.dur, scan_sec)
    while t < end:
        f = v.at(t)
        if f is not None:
            wall = dr.read_sync_markers(f, near)
            if wall is not None:
                offs.append(wall - t)
            elif len(offs) >= 8:
                break                      # clock has left the frame
        t += step
    if len(offs) < 3:
        return None
    return float(np.median(offs))


def find_first_change(path, thresh=6.0, step=0.1, max_sec=600.0):
    """Time of the first frame that differs clearly from the opening one —
    in a chat screen recording, the first message appearing."""
    v = Video(path)
    first = v.at(0.0)
    if first is None:
        return None
    ref = cv2.cvtColor(cv2.resize(first, (180, 320)), cv2.COLOR_BGR2GRAY)
    t = step
    while t < min(v.dur, max_sec):
        f = v.at(t)
        if f is None:
            break
        g = cv2.cvtColor(cv2.resize(f, (180, 320)), cv2.COLOR_BGR2GRAY)
        if float(np.mean(cv2.absdiff(g, ref))) > thresh:
            return t
        t += step
    return None


def fit(img, box, bg=BG):
    """Letterbox img into a box-sized BGR tile."""
    _, _, bw, bh = box
    tile = np.full((bh, bw, 3), bg[::-1], np.uint8)
    if img is None:
        return tile
    h, w = img.shape[:2]
    s = min(bw / w, bh / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    r = cv2.resize(img, (nw, nh),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y, x = (bh - nh) // 2, (bw - nw) // 2
    tile[y:y + nh, x:x + nw] = r
    return tile


class Stills:
    """Latest recorded image at or before a time (cached decode)."""

    def __init__(self, items):
        self.ts = [t for t, _ in items]
        self.paths = [p for _, p in items]
        self._k, self._img = None, None

    def at(self, t, max_age=None):
        k = bisect.bisect_right(self.ts, t) - 1
        if k < 0 or (max_age is not None and t - self.ts[k] > max_age):
            return None
        if k != self._k:
            self._k, self._img = k, cv2.imread(self.paths[k])
        return self._img


_fonts = {}


def _font(sz, bold=False):
    if (sz, bold) not in _fonts:
        _fonts[(sz, bold)] = ImageFont.truetype(FONTB if bold else FONT, sz)
    return _fonts[(sz, bold)]


def overlay(frame, labels):
    """labels: (x, y, text, size, bold, fg, bg-or-None, anchor)"""
    im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im, 'RGBA')
    for x, y, s, sz, bold, fg, bg, anchor in labels:
        f = _font(sz, bold)
        if bg is not None:
            l, t, r, b = d.textbbox((x, y), s, font=f, anchor=anchor)
            d.rounded_rectangle([l - 12, t - 7, r + 12, b + 7], radius=8,
                                fill=bg)
        d.text((x, y), s, font=f, fill=fg, anchor=anchor)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


class Writer:
    def __init__(self, out):
        self.out = out
        exe = shutil.which('ffmpeg')
        if not exe:        # installed by winget but not on this shell's PATH
            import glob
            hits = glob.glob(os.path.expandvars(
                r'%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*'
                r'\*\bin\ffmpeg.exe'))
            exe = hits[0] if hits else None
        self.proc = self.vw = None
        if exe:
            self.proc = subprocess.Popen(
                [exe, '-y', '-loglevel', 'error', '-f', 'rawvideo',
                 '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
                 '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                 '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags',
                 '+faststart', out], stdin=subprocess.PIPE)
        else:
            print('ffmpeg not found: falling back to OpenCV (mp4v)')
            self.vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'),
                                      FPS, (W, H))

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.vw.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()


def fmt_clock(sec):
    sec = max(0, int(sec))
    return f'{sec // 60}:{sec % 60:02d}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rec', required=True)
    ap.add_argument('--ext', default=None)
    ap.add_argument('--tg', default=None)
    ap.add_argument('--plan', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--ext-start', type=float, default=None)
    ap.add_argument('--tg-start', type=float, default=None)
    ap.add_argument('--ext-shift', type=float, default=0.0,
                    help='seconds added to the external footage alignment')
    ap.add_argument('--tg-shift', type=float, default=0.0)
    ap.add_argument('--tg-latency', type=float, default=0.4,
                    help='assumed delay between a message appearing on the '
                         'phone and the bot receiving it')
    ap.add_argument('--preview', type=float, default=None, metavar='SEC',
                    help='write one PNG of the frame at this recording time '
                         'instead of the video')
    args = ap.parse_args()

    frames = dr.load_frames(args.rec)
    cmds = dr.load_commands(args.rec)
    all_t = [t for k in frames.values() for t, _ in k]
    if not all_t:
        raise SystemExit('recording is empty')
    t0, t1 = min(all_t), max(all_t)
    print(f'recording: {t1 - t0:.1f}s, {len(frames["cam"])} camera frames, '
          f'{len(frames["map"])} map renders, {len(cmds)} commands')
    for c in cmds:
        print(f'  {c["t"] - t0:7.1f}s  {c["text"]}')

    ext = tg = None
    ext_start = tg_start = None
    if args.ext:
        ext = Video(args.ext)
        ext_start = args.ext_start
        if ext_start is None:
            ext_start = find_sync_clock(args.ext, near=t0)
            if ext_start is None:
                raise SystemExit('sync clock not found in --ext footage; '
                                 'pass --ext-start')
        ext_start += args.ext_shift
        print(f'external footage starts at {ext_start - t0:+.2f}s')
    if args.tg:
        tg = Video(args.tg)
        tg_start = args.tg_start
        if tg_start is None:
            first = find_first_change(args.tg)
            if first is None or not cmds:
                raise SystemExit('cannot align --tg (no command logged or no '
                                 'change on screen); pass --tg-start')
            tg_start = cmds[0]['t'] - args.tg_latency - first
        tg_start += args.tg_shift
        print(f'telegram recording starts at {tg_start - t0:+.2f}s')

    if args.plan:
        with open(args.plan, encoding='utf-8') as f:
            segs = json.load(f)['segments']
    else:
        segs = [{'start': 0.0, 'end': t1 - t0, 'speed': 1, 'title': ''}]

    clock0 = float(segs[0]['start'])       # on-screen clock starts at 0:00
    cam, nav = Stills(frames['cam']), Stills(frames['map'])
    shape = 'landscape'
    if ext is not None:
        probe = ext.at(0.0)
        if probe is not None and probe.shape[0] > probe.shape[1]:
            shape = 'portrait'
    L = LAYOUTS[shape]

    def compose(rel, seg):
        wall = t0 + rel
        canvas = np.full((H, W, 3), BG[::-1], np.uint8)
        for key, img in (
                ('ext', ext.at(wall - ext_start) if ext else None),
                ('cam', cam.at(wall, max_age=3.0)),
                ('map', nav.at(wall)),
                ('tg', tg.at(wall - tg_start) if tg else None)):
            x, y, bw, bh = L[key]
            canvas[y:y + bh, x:x + bw] = fit(img, L[key])
        for key in ('cam', 'map', 'tg'):          # pane borders
            x, y, bw, bh = L[key]
            cv2.rectangle(canvas, (x, y), (x + bw - 1, y + bh - 1),
                          (76, 66, 60), 2)
        tag_bg = (24, 27, 33, 190)
        ex, ey, ew, _ = L['ext']
        labels = [
            (L['cam'][0] + L['cam'][2] - 16, L['cam'][1] + 14, '小车画面', 22, True,
             (255, 255, 255), tag_bg, 'ra'),
            (L['map'][0] + L['map'][2] - 16, L['map'][1] + 14, '导航地图', 22, True,
             (255, 255, 255), tag_bg, 'ra'),
            (ex + ew - 16, ey + 22, fmt_clock(rel - clock0), 26, True,
             (255, 255, 255), tag_bg, 'ra'),
        ]
        if seg.get('title'):
            labels.append((ex + 20, ey + 22, seg['title'], 30, True,
                           (255, 255, 255), tag_bg, 'la'))
        sp = seg.get('speed', 1)
        if sp != 1:
            labels.append((ex + ew - 16, ey + 76, f'×{sp:g} 快放', 26, True,
                           (255, 255, 255), (219, 109, 40, 230), 'ra'))
        return overlay(canvas, labels)

    if args.preview is not None:
        seg = next((s for s in segs if s['start'] <= args.preview <= s['end']),
                   segs[0])
        out = args.out or os.path.join(args.rec, 'preview.png')
        cv2.imwrite(out, compose(args.preview, seg))
        print('wrote', out)
        return

    out = args.out or os.path.join(args.rec, 'demo.mp4')
    wr = Writer(out)
    n = 0
    for seg in segs:
        sp = float(seg.get('speed', 1))
        rel = float(seg['start'])
        while rel < float(seg['end']):
            wr.write(compose(rel, seg))
            rel += sp / FPS
            n += 1
        print(f'segment "{seg.get("title", "")}" done', flush=True)
    wr.close()
    print(f'wrote {out}: {n} frames, {n / FPS:.1f}s')


if __name__ == '__main__':
    main()
