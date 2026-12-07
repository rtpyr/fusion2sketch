"""Host-independent extraction and classification of sketch constraint evidence."""

from math import sqrt


MIDPOINT_CATEGORIES = (
    'midpoint_line_ids',
    'midpoint_perp_line_ids',
    'p0_perp_line_ids',
    'p0_diag_line_ids',
    'p1_perp_line_ids',
    'p1_diag_line_ids',
    'last_line_ids',
)


def _sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _norm(a):
    return sqrt(_dot(a, a))


def _distance(a, b):
    return _norm(_sub(a, b))


def _line_distance(point, a, direction):
    offset = _sub(point, a)
    projection = _dot(offset, direction)
    return _norm(tuple(offset[i] - projection * direction[i] for i in range(3)))


def classify_midpoint_candidates(lines, constraint, tolerance=1e-4):
    """Classify existing 3D segment candidates into the reference's 7 roles.

    The roles follow `prepare_decluttering.extract_constraint_intersections`:
    lines in the midpoint sketch plane are grouped by direction and passage
    through the constrained segment endpoints/midpoint. This does not create
    the perspective grid or diagonal candidates; it only classifies candidates
    that the upstream line generator has actually supplied.
    """
    segment = constraint.get('segment')
    if segment and len(segment) == 2:
        p0, p1 = segment
    else:
        p0, p1 = constraint.get('p0'), constraint.get('p1')
    midpoint = constraint.get('midpoint')
    normal = constraint.get('plane_normal')
    if not p0 or not p1 or not midpoint or not normal:
        return {category: [] for category in MIDPOINT_CATEGORIES}
    segment = _sub(p1, p0)
    segment_length = _norm(segment)
    normal_length = _norm(normal)
    if segment_length <= tolerance or normal_length <= tolerance:
        return {category: [] for category in MIDPOINT_CATEGORIES}
    segment_dir = tuple(value / segment_length for value in segment)
    plane_normal = tuple(value / normal_length for value in normal)
    roles = {category: [] for category in MIDPOINT_CATEGORIES}

    for index, line in enumerate(lines):
        points = line.get('points', ())
        if len(points) != 2 or len(points[0]) < 3 or len(points[1]) < 3:
            continue
        a, b = points
        vector = _sub(b, a)
        length = _norm(vector)
        if length <= tolerance:
            continue
        direction = tuple(value / length for value in vector)
        if abs(_dot(_sub(a, midpoint), plane_normal)) > tolerance:
            continue
        if abs(_dot(_sub(b, midpoint), plane_normal)) > tolerance:
            continue
        parallel = abs(abs(_dot(direction, segment_dir)) - 1.0) <= tolerance
        perpendicular = abs(_dot(direction, segment_dir)) <= tolerance
        line_id = line.get('id', index)

        def spans(point):
            return _line_distance(point, a, direction) <= tolerance and \
                min(_distance(a, point), _distance(b, point)) <= length + tolerance

        if parallel:
            if _line_distance(midpoint, a, direction) <= tolerance and spans(midpoint):
                roles['midpoint_line_ids'].append(line_id)
            elif length + tolerance >= segment_length:
                roles['last_line_ids'].append(line_id)
        elif perpendicular:
            if _line_distance(midpoint, a, direction) <= tolerance and spans(midpoint):
                roles['midpoint_perp_line_ids'].append(line_id)
            elif _line_distance(p0, a, direction) <= tolerance and spans(p0):
                roles['p0_perp_line_ids'].append(line_id)
            elif _line_distance(p1, a, direction) <= tolerance and spans(p1):
                roles['p1_perp_line_ids'].append(line_id)
        else:
            if _line_distance(p0, a, direction) <= tolerance and spans(p0):
                roles['p0_diag_line_ids'].append(line_id)
            elif _line_distance(p1, a, direction) <= tolerance and spans(p1):
                roles['p1_diag_line_ids'].append(line_id)
    return roles


def attach_constraint_evidence(lines, constraints, tolerance=1e-4):
    """Attach explicit Fusion-derived support annotations to candidate lines.

    Every relationship uses caller-provided line IDs, so it remains stable
    across projection and MILP construction. Missing line IDs are ignored.
    """
    id_to_line = {line.get('id', i): line for i, line in enumerate(lines)}
    for line in lines:
        line.setdefault('constraint_evidence', [])
        line.setdefault('alignment_support', [])
        line.setdefault('tangent_intersections', [])
        line.setdefault('projection_constraint_ids', [])
        line.setdefault('midpoint_groups', [])

    for constraint_index, constraint in enumerate(constraints):
        kind = str(constraint.get('type', '')).lower()
        ids = [line_id for line_id in constraint.get('line_ids', ()) if line_id in id_to_line]
        affected = [line_id for line_id in constraint.get('affected_line_ids', ())
                    if line_id in id_to_line]
        record = dict(constraint)
        record['line_ids'] = ids
        record['affected_line_ids'] = affected

        if kind == 'midpoint':
            affected_sequences = [id_to_line[line_id].get('sequence', 0) for line_id in affected]
            sequence_limit = min(affected_sequences) if affected_sequences else float('inf')
            pre_constraint_lines = [line for index, line in enumerate(lines)
                                    if line.get('sequence', index) <= sequence_limit]
            categories = classify_midpoint_candidates(pre_constraint_lines, constraint, tolerance)
            group_id = constraint.get('id', 'midpoint-%d' % constraint_index)
            group = {'id': group_id, 'type': 'midpoint', **categories}
            record.update(categories)
            for line_id in affected:
                id_to_line[line_id]['midpoint_groups'].append(group)
                id_to_line[line_id]['constraint_evidence'].append(record)
        elif kind in ('tangent', 'smooth') and len(ids) >= 2:
            for line_id in ids:
                others = [other for other in ids if other != line_id]
                id_to_line[line_id]['tangent_intersections'].append(others)
                id_to_line[line_id]['constraint_evidence'].append(record)
        elif kind in ('horizontal', 'vertical', 'parallel', 'perpendicular',
                      'collinear', 'coincident', 'equal', 'symmetry') and len(ids) >= 2:
            for line_id in ids:
                id_to_line[line_id]['alignment_support'].append(
                    [other for other in ids if other != line_id])
                id_to_line[line_id]['constraint_evidence'].append(record)
        elif kind == 'projection':
            group_id = constraint.get('id', 'projection-%d' % constraint_index)
            for line_id in ids:
                id_to_line[line_id]['projection_constraint_ids'].append(group_id)
                id_to_line[line_id]['constraint_evidence'].append(record)
            for line_id in affected:
                id_to_line[line_id]['projection_constraint_ids'].append(group_id)
                id_to_line[line_id]['constraint_evidence'].append(record)
        else:
            for line_id in ids + affected:
                id_to_line[line_id]['constraint_evidence'].append(record)
    return lines
