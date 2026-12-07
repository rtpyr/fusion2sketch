"""Verify the reference camera port against released synthetic_sketch.svg."""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from sketch_eval import load_edges, load_obj_vertices, reference_camera, project_ndc, parse_svg_polylines, view_angles
from cad2sketch.core.reference_style import is_curved

for svg in sorted(glob.glob(os.path.join(sys.argv[1], '*', '*', 'synthetic_sketch.svg'))):
    view_dir = os.path.dirname(svg); obj_dir = os.path.dirname(view_dir)
    edges = load_edges(os.path.join(view_dir, 'final_edges.json'))
    synth = parse_svg_polylines(svg)
    eye, center, up = reference_camera(load_obj_vertices(os.path.join(obj_dir, 'last_shape.obj')), *view_angles(os.path.basename(view_dir)))
    A, B = [], []
    for e, s in zip(edges, synth):
        ndc = project_ndc(e['geometry_3d'], eye, center, up)
        if len(ndc) == len(s['points']) and is_curved(s['points']):
            A.append((ndc + 1) / 2); B.append(np.array(s['points']))
    A, B = np.vstack(A), np.vstack(B)
    D = float((A * B).sum() / (A * A).sum())
    print(os.path.basename(obj_dir), 'edges', len(edges), 'synthetic strokes', len(synth), 'fitted display %.3f' % D,
          'max residual px %.4f' % np.abs(A * D - B).max())
