"""Pilot: does drawing context predict strokes beyond per-stroke statistics?

Reads ``build_sequences.py`` output and evaluates on the crossed
designer x object folds of ``splits.py`` (test designers and test objects
never appear in training). Uses only view-1 concept sketches (the labelled
subset). All context features are causal: they use only strokes drawn
earlier in the same sketch, including removed (erased) strokes.

Tasks
  A  role of the current stroke: own geometry/dynamics  vs  own + context
  B  role of the NEXT stroke from history only            vs  class prior / bigram
  C  mean pressure (line weight): role only  vs  + own geometry  vs  + context

    python -I tools/opensketch/context_pilot.py <os_sequences.npz> <out.json>
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splits import role  # noqa: E402

GROUP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 11: 3, 6: 4, 7: 5, 9: 5, 10: 5, 12: 5, 14: 5,
         8: 6, 15: 6, 16: 7, 17: 7, 18: 7, 19: 7, 20: 7}
GROUP_NAMES = ['silhouette', 'crease', 'hidden', 'cross_section', 'axis', 'scaffold',
               'vp_projection', 'proportion', 'other']
G = len(GROUP_NAMES)
K_HIST = 3


def own_features(a):
    """Geometry and pen dynamics of one stroke (rows x, y, p, t)."""
    xy, p, t = a[:, :2].astype(float), a[:, 2].astype(float), a[:, 3].astype(float)
    seg = np.hypot(*np.diff(xy, axis=0).T) if len(a) > 1 else np.zeros(1)
    length = seg.sum() + 1e-4
    chord = np.hypot(*(xy[-1] - xy[0])) + 1e-5
    dur = max(t[-1] - t[0], 1e-3)
    d = xy[-1] - xy[0]
    ang = np.arctan2(d[1], d[0])
    if len(a) > 2:
        h = np.arctan2(*np.diff(xy, axis=0)[:, ::-1].T)
        turn = np.abs(np.angle(np.exp(1j * np.diff(h)))).sum()
    else:
        turn = 0.0
    n = len(p)
    head, tail = p[: max(1, n // 10)].mean(), p[-max(1, n // 10):].mean()
    return [np.log(length), chord / length, np.log(dur), np.log(length / dur), np.log1p(turn),
            p.mean(), p.max(), p.std(), head / (p.mean() + 1e-3), tail / (p.mean() + 1e-3),
            np.cos(2 * ang), np.sin(2 * ang), xy[:, 0].mean(), xy[:, 1].mean(),
            np.log(n)]


def sketch_rows(z, sid):
    """Per labelled stroke: own features, causal context, label, next label, pressure."""
    idx = np.nonzero(z['stroke_sketch'] == sid)[0]
    pts = z['pts']
    rows = []
    hist = []          # groups of earlier labelled strokes
    removed_run = 0
    prev = None        # (end xy, end t, angle, xy array)
    p_hist = []
    first_t = None
    for i in idx:
        a = pts[z['stroke_start'][i]: z['stroke_start'][i] + z['stroke_count'][i]]
        if len(a) < 2:
            continue
        if first_t is None:
            first_t = float(a[0, 3])
        if z['stroke_removed'][i]:
            removed_run += 1
            continue
        own = own_features(a)
        h = np.zeros(K_HIST * (G + 1))
        for k in range(K_HIST):
            g = hist[-1 - k] if len(hist) > k else G  # G = "start of sketch"
            h[k * (G + 1) + g] = 1.0
        counts = np.bincount(hist, minlength=G) / max(len(hist), 1)
        xy = a[:, :2].astype(float)
        if prev is not None:
            gap = np.log(max(a[0, 3] - prev[1], 1e-3))
            jump = np.hypot(*(xy[0] - prev[0]))
            dang = np.cos(2 * (np.arctan2(own[11], own[10]) / 2 - prev[2]))  # |cos| of 2x line angle diff
            near = np.min(np.hypot(*(xy[::4, None, :] - prev[3][None, ::4, :]).transpose(2, 0, 1)), axis=1)
            overlap = float(np.mean(near < 0.015))
        else:
            gap, jump, dang, overlap = 0.0, 0.0, 0.0, 0.0
        ctx = np.concatenate([h, counts, [
            np.log1p(len(hist)), np.log1p(a[0, 3] - first_t), gap, jump, dang, overlap,
            np.log1p(removed_run),
            np.mean(p_hist[-20:]) if p_hist else 0.4,
            np.mean(p_hist) if p_hist else 0.4,
            float(len(p_hist) == 0)]])
        label = int(z['stroke_label'][i])
        g = GROUP.get(label, G - 1)
        rows.append((np.array(own), ctx, g, float(a[:, 2].mean())))
        hist.append(g)
        p_hist.append(float(a[:, 2].mean()))
        removed_run = 0
        prev = (xy[-1], float(a[-1, 3]), np.arctan2(*(xy[-1] - xy[0])[::-1]), xy)
    out = []
    for j, (own, ctx, g, pm) in enumerate(rows):
        nxt = rows[j + 1][2] if j + 1 < len(rows) else -1
        out.append((own, ctx, g, nxt, pm))
    return out


def standardize(tr, te):
    m, s = tr.mean(0), tr.std(0) + 1e-6
    return (tr - m) / s, (te - m) / s


def softmax_fit(x, y, classes, l2=1e-3, steps=600, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x = np.c_[x, np.ones(len(x))]
    w = rng.normal(0, 0.01, (x.shape[1], classes))
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    onehot = np.eye(classes)[y]
    # class-balanced weights so rare roles count
    cw = len(y) / (classes * np.maximum(np.bincount(y, minlength=classes), 1))
    sw = cw[y][:, None]
    for t in range(1, steps + 1):
        logits = x @ w
        logits -= logits.max(1, keepdims=True)
        pr = np.exp(logits)
        pr /= pr.sum(1, keepdims=True)
        grad = x.T @ ((pr - onehot) * sw) / len(x) + l2 * w
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w


def softmax_predict(w, x):
    logits = np.c_[x, np.ones(len(x))] @ w
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def cls_metrics(p, y):
    pred = p.argmax(1)
    f1 = []
    for c in range(p.shape[1]):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        if tp + fn:
            f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {'acc': float(np.mean(pred == y)), 'macro_f1': float(np.mean(f1)),
            'nll': float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-9)))}


def ridge(xtr, ytr, xte, l2=1.0):
    a = np.c_[xtr, np.ones(len(xtr))]
    w = np.linalg.solve(a.T @ a + l2 * np.eye(a.shape[1]), a.T @ ytr)
    return np.c_[xte, np.ones(len(xte))] @ w


def r2(pred, y):
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def main(seq_path, out_path):
    z = dict(np.load(seq_path))  # NpzFile re-reads arrays on every access
    sk = [(i, str(d), str(o)) for i, (d, o, v, m) in enumerate(zip(
        z['sketch_designer'], z['sketch_obj'], z['sketch_view'], z['sketch_mode']))
        if v == 'view1' and m == 'concept']
    cache = {sid: sketch_rows(z, sid) for sid, _, _ in sk}
    results = {'groups': GROUP_NAMES, 'folds': []}
    for k in range(3):
        parts = {'train': [], 'test': []}
        for sid, d, o in sk:
            r = role(d, o, k)
            if r:
                parts[r].extend(cache[sid])
        tr, te = parts['train'], parts['test']
        own_tr = np.array([r[0] for r in tr]); own_te = np.array([r[0] for r in te])
        ctx_tr = np.array([r[1] for r in tr]); ctx_te = np.array([r[1] for r in te])
        y_tr = np.array([r[2] for r in tr]); y_te = np.array([r[2] for r in te])
        pm_tr = np.array([r[4] for r in tr]); pm_te = np.array([r[4] for r in te])
        fold = {'fold': k, 'n_train': len(tr), 'n_test': len(te),
                'test_sketches': sum(1 for sid, d, o in sk if role(d, o, k) == 'test')}

        # A: current-stroke role
        a1, b1 = standardize(own_tr, own_te)
        a2, b2 = standardize(np.c_[own_tr, ctx_tr], np.c_[own_te, ctx_te])
        a3, b3 = standardize(ctx_tr, ctx_te)
        fold['A_own'] = cls_metrics(softmax_predict(softmax_fit(a1, y_tr, G), b1), y_te)
        fold['A_context_only'] = cls_metrics(softmax_predict(softmax_fit(a3, y_tr, G), b3), y_te)
        fold['A_own_plus_context'] = cls_metrics(softmax_predict(softmax_fit(a2, y_tr, G), b2), y_te)

        # A2: binary descriptive (silhouette..cross_section) vs construction, own features only
        bin_tr, bin_te = (y_tr >= 4).astype(int), (y_te >= 4).astype(int)
        fold['A2_binary_own'] = cls_metrics(softmax_predict(softmax_fit(a1, bin_tr, 2), b1), bin_te)
        fold['A2_binary_own_plus_context'] = cls_metrics(
            softmax_predict(softmax_fit(a2, bin_tr, 2), b2), bin_te)
        # Persistence baseline: predict "same role as previous labelled stroke".
        prev_g = ctx_te[:, :G + 1].argmax(1)
        fold['A_copy_previous_acc'] = float(np.mean(prev_g == y_te))

        # B: next-stroke role from history (context of the current stroke + its role)
        ntr = np.array([r[3] for r in tr]); nte = np.array([r[3] for r in te])
        mtr, mte = ntr >= 0, nte >= 0
        hist_tr = np.c_[ctx_tr, np.eye(G)[y_tr], own_tr][mtr]
        hist_te = np.c_[ctx_te, np.eye(G)[y_te], own_te][mte]
        h1, h2 = standardize(hist_tr, hist_te)
        prior = np.bincount(ntr[mtr], minlength=G) + 1.0
        prior = np.tile(prior / prior.sum(), (mte.sum(), 1))
        big = np.ones((G, G))
        for a, b in zip(y_tr[mtr], ntr[mtr]):
            big[a, b] += 1
        big /= big.sum(1, keepdims=True)
        fold['B_prior'] = cls_metrics(prior, nte[mte])
        fold['B_bigram'] = cls_metrics(big[y_te[mte]], nte[mte])
        fold['B_history'] = cls_metrics(softmax_predict(softmax_fit(h1, ntr[mtr], G), h2), nte[mte])

        # C: line weight (mean pressure)
        onehot_tr, onehot_te = np.eye(G)[y_tr], np.eye(G)[y_te]
        geo = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]  # no pressure-derived own features
        c1 = ridge(onehot_tr, pm_tr, onehot_te)
        x2tr, x2te = standardize(np.c_[onehot_tr, own_tr[:, geo]], np.c_[onehot_te, own_te[:, geo]])
        c2 = ridge(x2tr, pm_tr, x2te)
        x3tr, x3te = standardize(np.c_[onehot_tr, own_tr[:, geo], ctx_tr],
                                 np.c_[onehot_te, own_te[:, geo], ctx_te])
        c3 = ridge(x3tr, pm_tr, x3te)
        fold['C_r2_role'] = r2(c1, pm_te)
        fold['C_r2_role_geometry'] = r2(c2, pm_te)
        fold['C_r2_role_geometry_context'] = r2(c3, pm_te)
        results['folds'].append(fold)
        print(json.dumps(fold))

    summary = {}
    for key in results['folds'][0]:
        if key in ('fold',):
            continue
        vals = [f[key] for f in results['folds']]
        if isinstance(vals[0], dict):
            summary[key] = {m: round(float(np.mean([v[m] for v in vals])), 4) for m in vals[0]}
        else:
            summary[key] = round(float(np.mean(vals)), 4) if isinstance(vals[0], float) else int(np.sum(vals))
    results['mean_over_folds'] = summary
    json.dump(results, open(out_path, 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:3])
