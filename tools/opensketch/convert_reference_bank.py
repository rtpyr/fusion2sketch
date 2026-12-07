"""Convert the original local CAD2Sketch stroke pickle into a JSON bank.

This is an offline research helper only. It uses an allowlisted unpickler and
does not copy stroke geometry into the repository unless the caller explicitly
chooses a destination there. The original EULA limits CAD2Sketch source/data
use to internal non-commercial research; keep the output local and private.

Usage:
    python -I tools/opensketch/convert_reference_bank.py \
      <stroke_datasets/Professional6.pkl> <stylesheets/Professional6_v2.json> \
      <opacity_profiles/Professional6.json> <output-folder>
"""

import json
import os
import pickle
import sys

import numpy as np


class _InertReferenceObject:
    """Receive trusted pickle state without importing reference classes."""
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and state and isinstance(state[-1], dict):
            self.__dict__.update(state[-1])


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('pystrokeproc.sketch_core', 'pystrokeproc.sketch_shapely',
                      'shapely.geometry.linestring'):
            return _InertReferenceObject
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name in ('_reconstruct', 'scalar'):
            return getattr(np._core.multiarray, name)
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        raise pickle.UnpicklingError('blocked global %s.%s' % (module, name))


def _category(stroke):
    if bool(getattr(stroke, '_is_ellipse', False)):
        return 'ellipse'
    if float(getattr(stroke, 'smoothness', 10000.0)) < 9999.0:
        return 'curve'
    return 'line'


def convert(strokes_path, stylesheet_path, profiles_path, output_folder):
    with open(strokes_path, 'rb') as stream:
        strokes = _RestrictedUnpickler(stream).load()
    with open(stylesheet_path, encoding='utf-8') as stream:
        stylesheet = json.load(stream)
    with open(profiles_path, encoding='utf-8') as stream:
        profiles = json.load(stream)
    bank = []
    for index, stroke in enumerate(strokes):
        points = []
        for point in getattr(stroke, 'points_list', ()):
            coords = np.asarray(point.coords).reshape(-1)
            if len(coords) < 2:
                continue
            points.append([float(coords[0]), float(coords[1])])
        if len(points) < 2:
            continue
        entry = {
            'source_index': index,
            'points': points,
            'category': _category(stroke),
            'smoothness': float(getattr(stroke, 'smoothness', 10000.0)),
        }
        if hasattr(stroke, 'ellipse_fitting') and getattr(stroke, '_is_ellipse', False):
            entry['ellipse_axes'] = [np.asarray(a).tolist() for a in stroke.ellipse_fitting[1:]]
        # The released matcher applies this multiplier only to selected ellipses.
        if hasattr(stroke, 'opacity_multiplier'):
            entry['opacity_multiplier'] = float(stroke.opacity_multiplier)
        bank.append(entry)
    os.makedirs(output_folder, exist_ok=True)
    paths = {
        'bank': os.path.join(output_folder, 'reference_strokes.json'),
        'stylesheet': os.path.join(output_folder, 'reference_stylesheet.json'),
        'profiles': os.path.join(output_folder, 'reference_opacity_profiles.json'),
    }
    for key, value in (('bank', bank), ('stylesheet', stylesheet), ('profiles', profiles)):
        with open(paths[key], 'w', encoding='utf-8') as stream:
            json.dump(value, stream, separators=(',', ':'))
    print(json.dumps({'designer': os.path.basename(strokes_path), 'stroke_count': len(bank),
                      'categories': {key: sum(item['category'] == key for item in bank)
                                     for key in ('line', 'curve', 'ellipse')},
                      'outputs': paths}, indent=2))


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    convert(*sys.argv[1:5])
