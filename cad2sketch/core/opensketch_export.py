"""OpenSketch-format export of a finished CAD2Sketch drawing.

The released CAD2Sketch pipeline selects lines, matches each one to a real
designer stroke, then saves the result with pyLowStroke's ``skio.save`` as
``data/<doc>/<theta>_<phi>_<radius>/npr_sketch.json``. OpenSketch is the
*output format* of that pipeline, not a substitute for it.

This module writes the same file without depending on pyLowStroke. It
follows the format documented on the OpenSketch downloads page::

    {"canvas": {"height": H, "width": W, "pen_width": 1.5},
     "strokes": [{"is_removed": false,
                  "points": [{"x": .., "y": .., "p": .., "t": ..}, ...]}]}

Each segment is drawn with width ``pen_width * p`` and opacity ``p``. Timing
follows the reference: 0.05 s per point plus 0.05 s between strokes. The
exact ``skio.save`` output was never available to compare against, so extra
keys pyLowStroke may write are not reproduced.
"""

import json
import os
import re

PEN_WIDTH = 1.5
POINT_DT = 0.05
STROKE_GAP = 0.05


def _profile_values(profile, points):
    """Per-point values of ``profile``, resampled over arc length if needed."""
    count = len(points)
    if not isinstance(profile, (list, tuple)) or not profile:
        return [1.0] * count
    if len(profile) == count:
        return [float(v) for v in profile]
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5)
    total = lengths[-1] or 1.0
    values = []
    for distance in lengths:
        x = max(0.0, min(1.0, distance / total)) * (len(profile) - 1)
        i = int(x)
        j = min(i + 1, len(profile) - 1)
        a = x - i
        values.append(float(profile[i]) * (1 - a) + float(profile[j]) * a)
    return values


def to_opensketch(payload, pen_width=PEN_WIDTH):
    """Convert a palette payload (``engine.to_palette_payload``) to an
    OpenSketch sketch dict. Pressure ``p`` is the per-point stroke opacity."""
    strokes, clock = [], 0.0
    for line in payload.get('lines', ()):
        points = line.get('stroke_points') or line.get('points') or []
        if len(points) < 2:
            continue
        opacity = float(line.get('opacity', 1.0))
        profile = _profile_values(line.get('opacity_profile'), points)
        out = []
        for (x, y), value in zip(points, profile):
            out.append({'x': round(float(x), 3), 'y': round(float(y), 3),
                        'p': round(max(0.0, min(1.0, opacity * value)), 4),
                        't': round(clock, 3)})
            clock += POINT_DT
        clock += STROKE_GAP
        strokes.append({'is_removed': False, 'points': out})
    return {'canvas': {'height': int(payload.get('height', 1024)),
                       'width': int(payload.get('width', 1024)),
                       'pen_width': pen_width},
            'strokes': strokes}


def _runs(points):
    """Split a stroke's points into runs of equal pressure (a reference
    stroke has constant ``p`` and stays one run)."""
    runs, current = [], [points[0]]
    for prev, point in zip(points, points[1:]):
        if point['p'] != prev['p'] and len(current) > 1:
            runs.append(current)
            current = [prev]
        current.append(point)
    if len(current) > 1:
        runs.append(current)
    return runs


def to_svg(sketch):
    """SVG in the layout of the released ``npr_sketch.svg``: one polyline per
    stroke with ``stroke-width = stroke-opacity = p`` and a ``pressure``
    attribute. Strokes whose pressure varies are split into equal-p runs.
    (The release's ``curvature_circle`` attribute is not reproduced.)"""
    canvas = sketch['canvas']
    out = ['<?xml version="1.0" ?>',
           '<svg width="%d" height="%d" pen_width="0" xmlns="http://www.w3.org/2000/svg">'
           % (canvas['width'], canvas['height'])]
    for stroke in sketch['strokes']:
        if stroke.get('is_removed') or len(stroke['points']) < 2:
            continue
        for run in _runs(stroke['points']):
            p = run[-1]['p']
            out.append('\t<polyline points="%s" pressure="%s" style="fill:none; stroke:black; '
                       'stroke-opacity:%s; stroke-width:%s; "/>' % (
                           ' '.join('%s,%s' % (q['x'], q['y']) for q in run),
                           ' '.join(str(q['p']) for q in run), p, p))
    out.append('</svg>')
    return '\n'.join(out) + '\n'


def rasterize(sketch, min_width=0.6):
    """Grayscale (0 = ink, 255 = paper) raster with the OpenSketch rule: each
    segment is drawn with width ``pen_width * p`` and opacity ``p`` of its end
    point (reference: ``1.5 * scale * p``, ``scale = min(972, W) / 972``).
    Coverage is anti-aliased; overlapping segments within one stroke take the
    maximum, strokes composite over each other. Returns (width, height, rows)."""
    canvas = sketch['canvas']
    width, height = int(canvas['width']), int(canvas['height'])
    pen = float(canvas.get('pen_width', PEN_WIDTH)) * min(972.0, width) / 972.0
    light = [[1.0] * width for _ in range(height)]
    for stroke in sketch['strokes']:
        if stroke.get('is_removed'):
            continue
        ink = {}
        pts = stroke['points']
        for a, b in zip(pts, pts[1:]):
            p = max(0.0, min(1.0, b['p']))
            if p <= 0.0:
                continue
            half = max(pen * p, min_width) / 2.0
            ax, ay, bx, by = a['x'], a['y'], b['x'], b['y']
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            reach = half + 1.0
            for y in range(max(0, int(min(ay, by) - reach)), min(height, int(max(ay, by) + reach) + 1)):
                cy = y + 0.5
                for x in range(max(0, int(min(ax, bx) - reach)), min(width, int(max(ax, bx) + reach) + 1)):
                    cx = x + 0.5
                    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((cx - ax) * dx + (cy - ay) * dy) / length2))
                    ex, ey = cx - (ax + t * dx), cy - (ay + t * dy)
                    cover = half + 0.5 - (ex * ex + ey * ey) ** 0.5
                    if cover <= 0.0:
                        continue
                    value = min(1.0, cover) * p
                    key = (y, x)
                    if value > ink.get(key, 0.0):
                        ink[key] = value
        for (y, x), value in ink.items():
            light[y][x] *= 1.0 - value
    rows = [bytes(int(round(v * 255)) for v in row) for row in light]
    return width, height, rows


def to_png(sketch):
    """8-bit grayscale PNG bytes of ``rasterize(sketch)`` (stdlib only)."""
    import struct
    import zlib
    width, height, rows = rasterize(sketch)

    def chunk(kind, data):
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)

    raw = b''.join(b'\x00' + row for row in rows)
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def view_folder_name(theta, phi, radius):
    """``theta_phi_radius`` folder name, as in the reference (e.g. 44.12_-126.08_1.4)."""
    def fmt(value):
        return ('%.2f' % float(value)).rstrip('0').rstrip('.') or '0'
    return '_'.join(fmt(v) for v in (theta, phi, radius))


def safe_name(name):
    cleaned = re.sub(r'[^A-Za-z0-9._ -]+', '_', str(name or '')).strip(' .')
    return cleaned or 'untitled'


def write_npr_sketch(payload, root, doc_name, theta, phi, radius, formats=('json', 'svg', 'png')):
    """Write ``npr_sketch.{json,svg,png}`` to
    ``<root>/<doc_name>/<theta>_<phi>_<radius>/`` (as ``skio.save`` does in the
    reference) and return the JSON path."""
    folder = os.path.join(root, safe_name(doc_name), view_folder_name(theta, phi, radius))
    os.makedirs(folder, exist_ok=True)
    sketch = to_opensketch(payload)
    path = os.path.join(folder, 'npr_sketch.json')
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(sketch, stream)
    if 'svg' in formats:
        with open(os.path.join(folder, 'npr_sketch.svg'), 'w', encoding='utf-8') as stream:
            stream.write(to_svg(sketch))
    if 'png' in formats:
        with open(os.path.join(folder, 'npr_sketch.png'), 'wb') as stream:
            stream.write(to_png(sketch))
    return path
