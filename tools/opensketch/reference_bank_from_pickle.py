"""Convert a released CAD2Sketch stroke dataset into the JSON bank read by
``cad2sketch.core.reference_style.ReferenceBank``.

(Kept separate from ``convert_reference_bank.py``, which another session
replaced with a different schema while this work was in progress.)

Offline research tool (needs numpy). Reads
``data/stroke_datasets/<designer>.pkl`` and
``data/opacity_profiles/<designer>.json`` from the official CAD2Sketch
checkout. The pickle is read with a restricted ``Unpickler`` that maps the
expected ``pystrokeproc`` (pyLowStroke) and shapely classes to inert stubs,
allows only numpy array reconstruction, and refuses everything else.

Per stroke: ``points``/``pressure``/``time``; ``is_ellipse`` (pyLowStroke's
cached ``_is_ellipse``); ``sv_ratio`` (minor/major singular value of the
centred points; pyLowStroke ``is_curved(t)`` == ``sv_ratio > t``, which
reproduces the cached 0.05 split with 100% agreement on Professional1/6);
``smoothness`` (pickled value, or null when absent as for student4/8);
``smoothness_straight`` (``compute_smoothness_straight``);
``opacity_multiplier``; ``ellipse_u``/``ellipse_s``/``ellipse_n`` (cached
``get_ellipse_fitting`` axes as columns, singular values, point count).

Output is covered by the CAD2Sketch internal-research EULA and the OpenSketch
terms: write it under the gitignored ``local_data/`` folder.

    python -I tools/opensketch/reference_bank_from_pickle.py <cad2sketch_checkout> <designer> <out.json>
"""

import json
import os
import pickle
import sys

import numpy as np

try:
    import numpy.core.multiarray as _multiarray
except ImportError:  # pragma: no cover
    import numpy._core.multiarray as _multiarray


class _Stub:
    def __init__(self, *args, **kwargs):
        self._args = args

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__['_state'] = state


_STUB_NAMES = {('pystrokeproc.sketch_core', 'Stroke'), ('pystrokeproc.sketch_core', 'StrokePoint'),
               ('pystrokeproc.sketch_shapely', 'ShapelyStroke'),
               ('shapely.geometry.linestring', 'LineString')}
_ALLOWED = {('numpy.core.multiarray', '_reconstruct'): _multiarray._reconstruct,
            ('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
            ('numpy.core.multiarray', 'scalar'): _multiarray.scalar}
_STUB_CLASSES = {}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _STUB_NAMES:
            return _STUB_CLASSES.setdefault(name, type(name, (_Stub,), {}))
        if (module, name) in _ALLOWED:
            return _ALLOWED[(module, name)]
        raise pickle.UnpicklingError('blocked global %s.%s' % (module, name))


def _num(value, digits=5):
    return None if value is None else round(float(value), digits)


def _segment_smoothness(points):
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    along = centred @ vt[0]
    length = float(along.max() - along.min())
    if length <= 1e-12:
        return None
    return float(np.abs(centred @ vt[1]).mean() / length)


def convert(checkout, designer):
    pkl = os.path.join(checkout, 'data', 'stroke_datasets', designer + '.pkl')
    with open(pkl, 'rb') as stream:
        dataset = _RestrictedUnpickler(stream).load()
    strokes, sketch_index, previous_id = [], 0, None
    for stroke in dataset:
        points_list = stroke.points_list
        stroke_id = int(getattr(stroke, 'id', 0) or 0)
        if previous_id is not None and stroke_id < previous_id:
            sketch_index += 1
        previous_id = stroke_id
        points = np.array([p.coords for p in points_list], dtype=float).reshape(-1, 2)
        data = [p.data for p in points_list]
        entry = {
            'points': [[round(float(x), 3), round(float(y), 3)] for x, y in points],
            'pressure': [_num(d.get('pressure', 0.0), 4) for d in data],
            'time': [_num(d.get('time', 0.0), 4) for d in data],
            'is_ellipse': bool(getattr(stroke, '_is_ellipse', False)),
            'smoothness': _num(getattr(stroke, 'smoothness', None), 8),
            'opacity_multiplier': _num(getattr(stroke, 'opacity_multiplier', None), 6),
            'sketch_index': sketch_index,
            'source_id': stroke_id,
        }
        if len(points) >= 2:
            singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
            entry['sv_ratio'] = _num(singular[1] / singular[0] if singular[0] > 0 else 0.0, 6)
            entry['smoothness_straight'] = _num(_segment_smoothness(points), 8)
        fit = getattr(stroke, 'ellipse_fitting', None)
        if entry['is_ellipse'] and isinstance(fit, (list, tuple)) and len(fit) == 3:
            entry['ellipse_u'] = [[_num(v, 8) for v in row] for row in np.asarray(fit[1], float)]
            entry['ellipse_s'] = [_num(v, 6) for v in np.asarray(fit[2], float)]
            entry['ellipse_n'] = len(points)
        strokes.append(entry)
    profiles_path = os.path.join(checkout, 'data', 'opacity_profiles', designer + '.json')
    profiles = []
    if os.path.isfile(profiles_path):
        with open(profiles_path, 'r', encoding='utf-8') as stream:
            for profile in json.load(stream):
                values = profile.get('opacities', [])
                profiles.append({'t': [_num(v[0], 4) for v in values], 'o': [_num(v[1], 4) for v in values]})
    return {'format': 'CAD2Sketch.ReferenceBank', 'version': 1, 'designer': designer,
            'source': 'CAD2Sketch release data/stroke_datasets + data/opacity_profiles',
            'license_note': 'CAD2Sketch EULA: internal research only; do not redistribute.',
            'sketch_count': sketch_index + 1, 'strokes': strokes, 'opacity_profiles': profiles}


def main(checkout, designer, out_path):
    bank = convert(checkout, designer)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as stream:
        json.dump(bank, stream, separators=(',', ':'))
    print('%s: %d strokes (%d ellipses) from %d sketches, %d opacity profiles -> %s'
          % (designer, len(bank['strokes']), sum(s['is_ellipse'] for s in bank['strokes']),
             bank['sketch_count'], len(bank['opacity_profiles']), out_path))


if __name__ == '__main__':
    main(*sys.argv[1:4])
