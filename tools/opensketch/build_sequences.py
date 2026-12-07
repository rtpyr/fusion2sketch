"""Build a lossless, ordered stroke-sequence cache from local OpenSketch data.

Unlike ``extract_features.py`` (live, labelled, view-1 concept strokes only,
resampled to 16 samples), this keeps every stroke of every sketch in drawing
order: removed strokes, unlabelled views, presentation sketches, raw pen
samples (x, y, pressure, t) and the per-stroke label where one exists.
It is the data layer for sequence models.

    python -I tools/opensketch/build_sequences.py <os_root> <out.npz>

Output arrays (strokes are rows; raw samples are concatenated):
  sketch_*   per sketch: designer, obj, view, mode, width
  stroke_*   per stroke: sketch, order, removed, label (-1 = none), start, count
  pts        float32 [N, 4]: x/width, y/width, pressure, t (s from sketch start)
"""

import glob
import json
import os
import sys

import numpy as np


def sub(root, name):
    inner = os.path.join(root, name, name)
    return inner if os.path.isdir(inner) else os.path.join(root, name)


def main(root, out_path):
    lab = sub(root, 'sketches_labeling_first_viewpoint')
    sk = {k: [] for k in ('designer', 'obj', 'view', 'mode', 'width')}
    st = {k: [] for k in ('sketch', 'order', 'removed', 'label', 'start', 'count')}
    pts, cursor = [], 0
    for view, folder in (('view1', 'sketches_json_first_viewpoint'),
                         ('view2', 'sketches_json_second_viewpoint')):
        for path in sorted(glob.glob(os.path.join(sub(root, folder), '*', '*', f'{view}_*.json'))):
            if 'strokesStatistics' in path:
                continue
            designer, obj = path.split(os.sep)[-3:-1]
            mode = os.path.basename(path)[len(view) + 1:-5]
            data = json.load(open(path))
            width = float(data['canvas']['width'])
            lpath = os.path.join(lab, designer, obj, f'strokes_lines_types_{view}_{mode}.json')
            labels = json.load(open(lpath))['strokes_line_types'] if os.path.exists(lpath) else None
            sid = len(sk['designer'])
            for k, v in zip(sk, (designer, obj, view, mode, width)):
                sk[k].append(v)
            raw = []
            for s in data['strokes']:
                p = s.get('points', [])
                raw.append([p] if isinstance(p, dict) else p)
            t0 = min((p[0]['t'] for p in raw if p), default=0.0)
            live = 0
            for order, (s, p) in enumerate(zip(data['strokes'], raw)):
                label = -1
                if not s['is_removed']:
                    if labels is not None:
                        label = int(labels[live])
                    live += 1
                a = np.array([[q['x'] / width, q['y'] / width, q.get('p', 0.0), q['t'] - t0]
                              for q in p], dtype=np.float32).reshape(-1, 4)
                for k, v in zip(st, (sid, order, bool(s['is_removed']), label, cursor, len(a))):
                    st[k].append(v)
                pts.append(a)
                cursor += len(a)
            if labels is not None and live != len(labels):
                raise ValueError(f'label/live mismatch in {path}: {live} vs {len(labels)}')
    np.savez_compressed(
        out_path,
        pts=np.concatenate(pts),
        **{'sketch_' + k: np.array(v) for k, v in sk.items()},
        **{'stroke_' + k: np.array(v) for k, v in st.items()})
    print('sketches', len(sk['designer']), 'strokes', len(st['sketch']), 'samples', cursor)


if __name__ == '__main__':
    main(*sys.argv[1:3])
