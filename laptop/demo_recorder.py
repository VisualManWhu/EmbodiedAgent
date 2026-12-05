"""Timestamped capture of what the laptop shows, for cutting a demo video.

`laptop_detector.py --record DIR` writes, all on this machine's clock:

    DIR/cam/000001.jpg ...   annotated robot-camera frames
    DIR/map/000001.jpg ...   navigation map, each time it is re-rendered
    DIR/frames.csv           t,kind,file   (t = time.time())

`telegram_bot.py --record DIR` appends the moment each command arrived to
DIR/bot.jsonl. `docs/video/compose_demo.py` lines these up with footage shot
by other devices.

Run this file directly to show a sync clock: film it for a second with any
camera whose footage is to be aligned (see sync_markers / read_sync_markers).
"""
import csv
import json
import os
import threading
import time

import cv2
import numpy as np


class Recorder:
    def __init__(self, root: str):
        self.root = root
        self._n = {'cam': 0, 'map': 0}
        self._last_map = None
        self._lock = threading.Lock()
        for kind in self._n:
            os.makedirs(os.path.join(root, kind), exist_ok=True)
            # continue numbering if the directory already holds a recording
            names = [f for f in os.listdir(os.path.join(root, kind))
                     if f.endswith('.jpg')]
            if names:
                self._n[kind] = max(int(f[:-4]) for f in names)
        path = os.path.join(root, 'frames.csv')
        new = not os.path.exists(path)
        self._csv = open(path, 'a', newline='', encoding='utf-8')
        self._w = csv.writer(self._csv)
        if new:
            self._w.writerow(['t', 'kind', 'file'])

    def _write(self, kind: str, jpg: bytes, t: float):
        with self._lock:
            self._n[kind] += 1
            name = f'{kind}/{self._n[kind]:06d}.jpg'
            with open(os.path.join(self.root, name), 'wb') as f:
                f.write(jpg)
            self._w.writerow([f'{t:.3f}', kind, name])
            self._csv.flush()

    def cam_jpeg(self, jpg: bytes, t: float):
        """An already-encoded annotated camera frame."""
        self._write('cam', jpg, t)

    def map_image(self, img, t: float):
        """The navigation map; skipped unless it was re-rendered."""
        if img is None or img is self._last_map:
            return
        self._last_map = img
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            self._write('map', jpg.tobytes(), t)

    def close(self):
        self._csv.close()


def log_command(root: str, text: str, t: float | None = None):
    """Telegram bot side: note when a command arrived."""
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, 'bot.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps({'t': round(time.time() if t is None else t, 3),
                            'text': text}, ensure_ascii=False) + '\n')


def load_frames(root: str):
    """-> {'cam': [(t, path), ...], 'map': [...]}, each sorted by time."""
    out = {'cam': [], 'map': []}
    with open(os.path.join(root, 'frames.csv'), encoding='utf-8') as f:
        for row in csv.DictReader(f):
            out[row['kind']].append((float(row['t']),
                                     os.path.join(root, row['file'])))
    for v in out.values():
        v.sort()
    return out


def load_commands(root: str):
    path = os.path.join(root, 'bot.jsonl')
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- sync clock
# Two ArUco markers encode the wall clock so a camera that films the screen
# can be aligned without anyone reading digits off a frame:
#   left  marker id = (epoch // 100) % 1000      -> which 100-second block
#   right marker id = (epoch * 10)  % 1000       -> tenths within the block
_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
_SYNC_WRAP = 100_000.0          # seconds after which the pair repeats


def sync_ids(t: float):
    return int(t // 100) % 1000, int(t * 10) % 1000


def sync_markers(t: float, size: int = 420):
    """BGR image showing the two markers for wall-clock time t."""
    a, b = sync_ids(t)
    pad = size // 6
    img = np.full((size + 2 * pad + 60, 2 * size + 3 * pad, 3), 255, np.uint8)
    for k, mid in enumerate((a, b)):
        m = cv2.aruco.generateImageMarker(_DICT, mid, size)
        x = pad + k * (size + pad)
        img[pad:pad + size, x:x + size] = m[:, :, None]
    cv2.putText(img, time.strftime('%H:%M:%S', time.localtime(t))
                + f'.{int(t * 10) % 10}', (pad, size + 2 * pad + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    return img


def read_sync_markers(frame, near: float):
    """Wall-clock time shown in `frame`, or None. `near` (any time within
    half a day of the truth) resolves the wrap-around."""
    det = cv2.aruco.ArucoDetector(_DICT)
    corners, ids, _ = det.detectMarkers(frame)
    if ids is None or len(ids) != 2:
        return None
    found = sorted((float(c[0][:, 0].mean()), int(i[0]))
                   for c, i in zip(corners, ids))
    block, tenths = found[0][1], found[1][1]
    t = block * 100.0 + tenths / 10.0 + 0.05
    # put it in the same wrap period as `near`
    k = round((near - t) / _SYNC_WRAP)
    t += k * _SYNC_WRAP
    return t if abs(t - near) < _SYNC_WRAP / 2 else None


def _show_clock():
    win = 'sync clock - film this for 2 seconds (q=quit)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        cv2.imshow(win, sync_markers(time.time()))
        if cv2.waitKey(15) & 0xFF == ord('q'):
            break


if __name__ == '__main__':
    _show_clock()
