"""Host-independent splitting of sampled curves by ray visibility flags."""


def split_visibility_runs(points, occluded_flags, hidden_visibility=0.18):
    """Return visible/hidden polyline runs from per-sample occlusion flags.

    A `None` flag means the host could not classify that sample; it is treated
    as visible. Adjacent runs share their transition sample to avoid gaps.
    """
    if len(points) != len(occluded_flags):
        raise ValueError('points and occluded_flags must have equal lengths')
    if not points:
        return []
    if all(flag is None for flag in occluded_flags):
        return [(list(points), 1.0)]
    runs, current = [], []
    current_visible = None
    for point, hidden in zip(points, occluded_flags):
        visible = hidden is not True
        if current and visible != current_visible:
            if len(current) >= 2:
                runs.append((current, 1.0 if current_visible else hidden_visibility))
            current = [current[-1], point]
        else:
            current.append(point)
        current_visible = visible
    if len(current) >= 2:
        runs.append((current, 1.0 if current_visible else hidden_visibility))
    return runs or [(list(points), hidden_visibility if any(flag is True for flag in occluded_flags) else 1.0)]
