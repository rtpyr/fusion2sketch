"""Fit concept-sketch stroke statistics and a small generative model.

Offline research tool (needs numpy; no Gurobi, no deep-learning framework).
Inputs are the outputs of ``extract_features.py`` and ``registered_edges.py``.
Output is a plain JSON file read at runtime by
``cad2sketch/core/concept_style.py`` with only the Python standard library.

Two things are fitted per line role:

* ``procedural``: scalar distributions (quantiles) for pressure, taper,
  bow, tremor, overshoot and ellipse laps, used by the rule-based renderer.
* ``model``: a probabilistic generative model of a whole stroke's
  behaviour: the joint vector [pressure profile (16), lateral trajectory
  deviation (16), log length, mean pressure] is reduced with PCA and modelled
  with a full-covariance Gaussian mixture fitted by EM. At inference the
  mixture is conditioned on the target stroke length, so the learned
  correlations (e.g. longer strokes are lighter and straighter, start hooks
  go with a pressure ramp) are preserved.

Designers listed in ``HELD_OUT`` (the test designers used in the paper's
supplemental stroke-classification study) are excluded from fitting and
used by ``evaluate_realism.py``.

    python -I tools/opensketch/fit_concept_style.py features.npz edges.json out.json
"""

import json
import sys

import numpy as np

HELD_OUT = {'Professional3', 'Professional5', 'student2', 'student5', 'student9'}
ROLES = ['silhouette', 'crease', 'hidden', 'cross_section', 'axis', 'scaffold', 'vp_line',
         'proportion']
N_PCA = 8
N_MIX = 3


def q(a, qs=(5, 10, 25, 50, 75, 90, 95)):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return [round(float(x), 5) for x in np.percentile(a, qs)] if a.size else None


def load(features):
    z = np.load(features)
    rows = {k[4:]: z[k] for k in z.files if k.startswith('row_')}
    return rows, z['pressure'], z['lateral']


STRAIGHT = 0.995  # chord / arc length for "drawn as a straight line"
DESCRIPTIVE_LABELS = {'silhouette': (0,), 'crease': (1, 2), 'hidden': (3, 4)}


def vectors(pressure, lateral, length):
    """Behaviour vectors [pressure shape(16), lateral x20 (16), log length, mean pressure]."""
    pmean = pressure.mean(axis=1, keepdims=True)
    shape = pressure / np.maximum(pmean, 1e-3)  # pressure shape, mean 1
    lat = lateral - np.linspace(lateral[:, 0], lateral[:, -1], lateral.shape[1]).T
    return np.hstack([shape, lat * 20.0, np.log(length)[:, None], pmean])


def stroke_vectors(rows, pressure, lateral, mask):
    """Construction roles: open strokes drawn as straight lines (no CAD counterpart)."""
    straight = (rows['chord'] / np.maximum(rows['length'], 1e-9)) > STRAIGHT
    m = mask & ~rows['closed'] & straight & np.isfinite(lateral).all(axis=1) & (rows['length'] > 0.02)
    return vectors(pressure[m], lateral[m], rows['length'][m]), m


def registered_vectors(strokes, labels):
    """Descriptive roles: strokes registered to straight projected CAD edges."""
    sel = [s for s in strokes if s['label'] in labels and s['designer'] not in HELD_OUT
           and s['length'] > 0.02]
    if not sel:
        return None, []
    return vectors(np.array([s['pressure'] for s in sel]), np.array([s['lateral'] for s in sel]),
                   np.array([s['length'] for s in sel])), sel


def trimmed_bow(lateral16):
    """Smooth bow of the central 75 % of a stroke (end hooks excluded), relative to length."""
    c = np.asarray(lateral16, float)[2:14]
    c = c - np.linspace(c[0], c[-1], len(c))
    x = np.linspace(0, 1, len(c))
    return float(np.abs(np.polyval(np.polyfit(x, c, 2), x)).max() * 16.0 / 12.0)


def fit_gmm(z, k, iters=200, seed=0):
    rng = np.random.default_rng(seed)
    n, d = z.shape
    means = z[rng.choice(n, k, replace=False)]
    covs = np.array([np.cov(z.T) + 1e-3 * np.eye(d)] * k)
    weights = np.full(k, 1.0 / k)
    for _ in range(iters):
        logp = np.empty((n, k))
        for j in range(k):
            diff = z - means[j]
            inv = np.linalg.inv(covs[j])
            _, logdet = np.linalg.slogdet(covs[j])
            logp[:, j] = np.log(weights[j]) - 0.5 * (np.einsum('ni,ij,nj->n', diff, inv, diff) + logdet
                                                      + d * np.log(2 * np.pi))
        mx = logp.max(axis=1, keepdims=True)
        resp = np.exp(logp - mx)
        resp /= resp.sum(axis=1, keepdims=True)
        nk = resp.sum(axis=0) + 1e-9
        weights = nk / n
        means = (resp.T @ z) / nk[:, None]
        for j in range(k):
            diff = z - means[j]
            covs[j] = (resp[:, j, None] * diff).T @ diff / nk[j] + 1e-4 * np.eye(d)
    loglik = float(np.mean(mx[:, 0] + np.log(np.exp(logp - mx).sum(axis=1))))
    return weights, means, covs, loglik


MAX_LATERAL = 0.08  # strokes deviating more than 8 % of their length are hooks/retraces/mismatches


def fit_model(x):
    lateral_abs = np.abs(x[:, 16:32] / 20.0).max(axis=1)
    keep = lateral_abs <= MAX_LATERAL
    rejected = int((~keep).sum())
    x = x[keep]
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    xs = (x - mean) / std
    # Keep log-length as an explicit coordinate so the mixture can be
    # conditioned on it; PCA covers the profile coordinates.
    prof = xs[:, :-2]
    u, s, vt = np.linalg.svd(prof - prof.mean(axis=0), full_matrices=False)
    comps = vt[:N_PCA]
    explained = float((s[:N_PCA] ** 2).sum() / (s ** 2).sum())
    z = np.hstack([(prof - prof.mean(axis=0)) @ comps.T, xs[:, -2:]])
    weights, means, covs, loglik = fit_gmm(z, N_MIX)
    return {
        'feature_mean': mean.round(6).tolist(), 'feature_std': std.round(6).tolist(),
        'profile_mean': prof.mean(axis=0).round(6).tolist(),
        'components': comps.round(6).tolist(), 'explained_variance': round(explained, 4),
        'weights': weights.round(6).tolist(), 'means': means.round(6).tolist(),
        'covariances': covs.round(6).tolist(), 'train_loglik': round(loglik, 4),
        'layout': {'pressure_shape': [0, 16], 'lateral_x20': [16, 32], 'log_length': 32,
                   'pressure_mean': 33, 'latent': 'pca[0:%d] + [log_length, pressure_mean]' % N_PCA},
        'n_train': int(len(x)), 'n_rejected_outliers': rejected,
        'lateral_abs_p97': round(float(np.percentile(lateral_abs[keep], 97)), 5),
    }


def main(features, edges_path, out_path):
    rows, pressure, lateral = load(features)
    train = ~np.isin(rows['designer'], list(HELD_OUT))
    edges = json.load(open(edges_path))
    edge_rows = [e for e in edges['edges'] if e['n'] > 0 and e['designer'] not in HELD_OUT]
    flat = lambda key: [v for e in edge_rows for v in e[key]]
    result = {
        'source': {
            'dataset': 'OpenSketch (Gryaditskaya et al., SIGGRAPH Asia 2019), CC0 1.0',
            'url': 'https://repo-sam.inria.fr/d3/OpenSketch/',
            'inputs': ['sketches_json_first_viewpoint', 'sketches_labeling_first_viewpoint',
                       'camera_parameters', 'correspondanciesJSON', 'objects'],
            'held_out_designers': sorted(HELD_OUT),
            'note': 'Aggregate statistics and model parameters only; no stroke geometry is stored.',
        },
        'canvas_note': 'Lengths are fractions of the sketch canvas width; *_rel values are '
                       'fractions of the stroke or edge length.',
        'edges': {
            'strokes_per_edge_hist': np.bincount(np.minimum([e['n'] for e in edge_rows], 6)).tolist(),
            'segment_fraction': q(flat('seg_frac')),
            'end_extension_rel': q(flat('end_ext_rel')),
            'end_extension_canvas': q(flat('end_ext')),
            'lateral_spread': q([e['spread'] for e in edge_rows if e['n'] > 1]),
            'angle_error_deg': q(flat('angles')),
            'n_edges': len(edge_rows),
        },
        'roles': {},
    }
    total = train.sum()
    reg_all, _ = registered_vectors(edges['strokes'], (0, 1, 2, 3, 4))
    descriptive_model = fit_model(reg_all)
    result['descriptive_model_note'] = ('silhouette/crease/hidden trajectories use %d strokes '
                                        'registered to straight CAD edges' % len(reg_all))
    for role in ROLES:
        m = train & (rows['group'] == role)
        open_m = m & ~rows['closed']
        straight = open_m & ((rows['chord'] / np.maximum(rows['length'], 1e-9)) > STRAIGHT)
        closed = m & rows['closed'] & (rows['length'] > 0.08)  # ellipse-sized loops, not ticks
        p = pressure[m]
        shape = (p / np.maximum(p.max(axis=1, keepdims=True), 1e-6)).mean(axis=0)
        if role in DESCRIPTIVE_LABELS:
            _, sel = registered_vectors(edges['strokes'], DESCRIPTIVE_LABELS[role])
            bow = [trimmed_bow(s['lateral']) for s in sel]
            tremor = [s['tremor'] for s in sel]
            model = descriptive_model
            n_model = len(reg_all)
        else:
            bow = [trimmed_bow(v) for v in lateral[straight] if np.isfinite(v).all()]
            tremor = rows['tremor'][straight]
            x, _ = stroke_vectors(rows, pressure, lateral, m)
            model = fit_model(x) if len(x) > 150 else None
            n_model = len(x)
        result['roles'][role] = {
            'stroke_share': round(float(m.sum() / total), 4),
            'time_rank': q(rows['order'][m] / rows['n'][m]),
            'length': q(rows['length'][m]),
            'pressure_mean': q(rows['p_mean'][m]),
            'pressure_shape': shape.round(4).tolist(),
            'bow_rel_straight': q(bow),
            'tremor_rel_straight': q(tremor),
            'overshoot_rel': q(np.r_[rows['overshoot_start'][open_m], rows['overshoot_end'][open_m]]),
            'closed_share': round(float(closed.sum() / max(m.sum(), 1)), 4),
            'closed_laps': q(rows['laps'][closed]),
            'closed_gap_rel': q(rows['closure_gap'][closed]),
            'model': model,
        }
        print(role, int(m.sum()), 'model strokes', n_model, 'bow q', result['roles'][role]['bow_rel_straight'],
              flush=True)
    json.dump(result, open(out_path, 'w'), indent=1)
    print('wrote', out_path)


if __name__ == '__main__':
    main(*sys.argv[1:4])
