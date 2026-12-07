"""Offline evaluation helpers for stylization experiments (needs numpy).

* reference camera: ``utils.get_cam_pos_obj_center`` + ``gluPerspective(45)``
  + ``gluLookAt`` as in ``render_training_data.project_lines_opengl``;
* SVG polyline parsing for released ``npr_sketch.svg``/``synthetic_sketch.svg``;
* a small anti-aliased rasterizer reproducing the reference's matplotlib
  drawing rule (per segment: width = pen * p[i+1], alpha = min(1, p[i+1]),
  composited over white) and a stdlib PNG writer.
"""

import json
import os
import re
import struct
import zlib

import numpy as np


# ------------------------------------------------------------------ camera

def load_obj_vertices(path):
    verts = []
    with open(path, 'r', encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('v '):
                verts.append([float(v) for v in line.split()[1:4]])
    return np.array(verts, dtype=float)


def reference_camera(vertices, theta, phi, radius):
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    center = (hi + lo) / 2.0
    t, p, r = np.deg2rad(theta), np.deg2rad(phi), radius * diag
    cam = np.array([r * np.cos(p) * np.sin(t), r * np.sin(p) * np.sin(t), r * np.cos(t)])
    return cam + center, center, np.array([0.0, 0.0, 1.0])


def project_ndc(points, eye, center, up, fovy=45.0, near=0.001, far=10.0):
    f = center - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = s, u, -f
    view[:3, 3] = -view[:3, :3] @ eye
    g = 1.0 / np.tan(np.deg2rad(fovy) / 2.0)
    proj = np.array([[g, 0, 0, 0], [0, g, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]])
    homo = np.c_[np.asarray(points, float), np.ones(len(points))]
    clip = (proj @ view @ homo.T).T
    return clip[:, :2] / clip[:, 3:4]


def project_window(lines3d, eye, center, up, display):
    """``gluProject`` window coordinates (y up, as stored by the reference)."""
    out = []
    for line in lines3d:
        ndc = project_ndc(line, eye, center, up)
        out.append(((ndc + 1.0) * 0.5 * display).tolist())
    return out


def view_angles(view_name):
    theta, phi, radius = (float(v) for v in view_name.split('_'))
    return theta, phi, radius


# ------------------------------------------------------------------ io

def parse_svg_polylines(path):
    text = open(path, 'r', encoding='utf-8').read()
    strokes = []
    for attrs in re.findall(r'<polyline([^>]*)>', text):
        pts = re.search(r'points="([^"]*)"', attrs).group(1).split()
        coords = [tuple(float(v) for v in p.split(',')) for p in pts]
        pressure = re.search(r'pressure="([^"]*)"', attrs)
        values = [float(v) for v in pressure.group(1).split()] if pressure else [1.0] * len(coords)
        strokes.append({'points': coords, 'pressure': values})
    return strokes


def load_edges(path):
    with open(path, 'r', encoding='utf-8') as stream:
        data = json.load(stream)
    return [data[str(i)] for i in range(len(data))]


def write_png(path, gray):
    """Write an 8-bit grayscale PNG from a float array in [0, 1]."""
    img = (np.clip(gray, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h, w = img.shape
    raw = b''.join(b'\x00' + img[row].tobytes() for row in range(h))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'wb') as stream:
        stream.write(png)


# ------------------------------------------------------------------ raster

def rasterize(strokes, size, pen_px, flip_y=True, transform=None, ink=0.0):
    """Composite strokes over white; returns float image (1 = white).

    ``strokes``: dicts with ``points`` and per-point ``pressure`` (alpha and
    width factor) and optional ``width`` (pixels, overrides ``pen_px``) and
    ``alpha`` (per-point list, overrides pressure for opacity).
    """
    h = w = int(size)
    img = np.ones((h, w), dtype=np.float64)
    for stroke in strokes:
        pts = np.asarray(stroke['points'], dtype=float)
        if len(pts) < 2:
            continue
        if transform is not None:
            pts = transform(pts)
        if flip_y:
            pts = np.c_[pts[:, 0], h - pts[:, 1]]
        pressure = np.asarray(stroke.get('pressure', [1.0] * len(pts)), dtype=float)
        alpha = np.asarray(stroke.get('alpha', pressure), dtype=float)
        width_scale = np.asarray(stroke.get('width_profile', pressure), dtype=float)
        base = float(stroke.get('width', pen_px))
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            width = max(base * width_scale[min(i + 1, len(width_scale) - 1)], 0.05)
            opacity = min(1.0, max(0.0, alpha[min(i + 1, len(alpha) - 1)]))
            if opacity <= 0:
                continue
            pad = width / 2.0 + 1.5
            x0, x1 = int(max(0, np.floor(min(a[0], b[0]) - pad))), int(min(w, np.ceil(max(a[0], b[0]) + pad)))
            y0, y1 = int(max(0, np.floor(min(a[1], b[1]) - pad))), int(min(h, np.ceil(max(a[1], b[1]) + pad)))
            if x0 >= x1 or y0 >= y1:
                continue
            ys, xs = np.mgrid[y0:y1, x0:x1]
            px, py = xs + 0.5, ys + 0.5
            d = b - a
            l2 = float(d @ d)
            t = np.zeros_like(px) if l2 <= 1e-12 else np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / l2, 0, 1)
            dist = np.hypot(px - a[0] - t * d[0], py - a[1] - t * d[1])
            if width >= 1.0:
                cover = np.clip(width / 2.0 + 0.5 - dist, 0.0, 1.0)
            else:  # thin line: unit footprint scaled by width
                cover = np.clip(1.0 - dist, 0.0, 1.0) * width
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - opacity * cover) + ink * opacity * cover
    return img


def fit_transform(strokes, size, margin=0.06):
    pts = np.array([p for s in strokes for p in s['points']], dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = (1 - 2 * margin) * size / max(float((hi - lo).max()), 1e-9)
    offset = (size - scale * (hi - lo)) / 2.0

    def transform(p):
        return (p - lo) * scale + offset
    return transform, scale


def contact_sheet(images, columns, pad=8):
    h, w = images[0].shape
    rows = (len(images) + columns - 1) // columns
    sheet = np.ones((rows * h + (rows + 1) * pad, columns * w + (columns + 1) * pad))
    for k, img in enumerate(images):
        r, c = divmod(k, columns)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        sheet[y:y + h, x:x + w] = img
        sheet[y:y + h, x - 1] = 0.75
    return sheet
