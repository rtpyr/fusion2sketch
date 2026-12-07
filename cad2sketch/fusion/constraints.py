"""Fusion sketch constraint extraction into plain, host-independent records."""


def _xyz(point):
    return (point.x, point.y, point.z)


def _token(entity):
    try:
        return str(entity.entityToken)
    except Exception:
        return None


def _model_point(sketch, point):
    try:
        return _xyz(sketch.sketchToModelSpace(point))
    except Exception:
        return None


def _curve_points(sketch, curve, samples=16):
    """Sample a sketch curve and transform its sketch-space points to model space."""
    try:
        if str(curve.objectType).split('::')[-1] == 'SketchLine':
            start = _model_point(sketch, curve.startSketchPoint.geometry)
            end = _model_point(sketch, curve.endSketchPoint.geometry)
            return [start, end] if start is not None and end is not None else []
    except Exception:
        pass
    try:
        geometry = curve.geometry
        evaluator = geometry.evaluator
        ok, start, end = evaluator.getParameterExtents()
        if not ok:
            return []
        points = []
        for index in range(samples + 1):
            parameter = start + (end - start) * index / samples
            ok, point = evaluator.getPointAtParameter(parameter)
            if ok:
                model = _model_point(sketch, point)
                if model is not None:
                    points.append(model)
        return points
    except Exception:
        try:
            start = _model_point(sketch, curve.startSketchPoint.geometry)
            end = _model_point(sketch, curve.endSketchPoint.geometry)
            return [start, end] if start is not None and end is not None else []
        except Exception:
            return []


def _entity_ids(entities):
    result = []
    try:
        for index in range(entities.count):
            token = _token(entities.item(index))
            if token and token not in result:
                result.append(token)
    except Exception:
        try:
            for entity in entities:
                token = _token(entity)
                if token and token not in result:
                    result.append(token)
        except Exception:
            pass
    return result


def _read(obj, name):
    try:
        return getattr(obj, name)
    except Exception:
        return None


def extract_sketch_geometry_and_constraints(sketch, sequence):
    """Return model-space sketch strokes and typed evidence from a Fusion sketch.

    Geometry tokens are kept only as in-process IDs. Midpoint records include
    the constrained curve, midpoint point, plane normal, and curves connected
    to the constrained point so the core can classify available support lines.
    """
    lines, constraints = [], []
    sketch_curves = _read(sketch, 'sketchCurves')
    curve_count = int(_read(sketch_curves, 'count') or 0)
    token_to_id = {}
    for index in range(curve_count):
        try:
            curve = sketch_curves.item(index)
        except Exception:
            continue
        token = _token(curve)
        points = _curve_points(sketch, curve)
        if not token or len(points) < 2:
            continue
        line_id = 'sketch:' + token
        token_to_id[token] = line_id
        try:
            construction = bool(curve.isConstruction)
        except Exception:
            construction = False
        try:
            linked = bool(curve.isLinked)
        except Exception:
            linked = False
        flags = {}
        for flag_name in ('isReference', 'isFixed', 'isFullyConstrained'):
            try:
                flags[flag_name] = bool(getattr(curve, flag_name))
            except Exception:
                pass
        lines.append({'id': line_id, 'source_entity_token': token,
                      'points': points, 'kind': 'scaffold' if construction else 'feature',
                      'priority': 0.8, 'visibility': 1.0, 'clutter': 0.0,
                      'sequence': sequence + 20 + index,
                      'operation': 'sketch', 'feature_name': _read(sketch, 'name') or '',
                      'is_linked': linked, 'constraint_flags': flags})

    collection = _read(sketch, 'geometricConstraints')
    count = int(_read(collection, 'count') or 0)
    for index in range(count):
        try:
            constraint = collection.item(index)
            object_type = str(constraint.objectType).split('::')[-1]
        except Exception:
            continue
        kind = object_type.replace('Constraint', '').lower()
        evidence = {'id': 'constraint:%s:%d' % (_token(constraint) or 'local', index),
                    'type': kind, 'source': 'fusion-sketch'}
        entity_tokens = []
        for name in ('curve', 'curveOne', 'curveTwo', 'line', 'lineOne', 'lineTwo',
                     'entity', 'entityTwo', 'entityOne'):
            entity = _read(constraint, name)
            token = _token(entity) if entity else None
            if token and token not in entity_tokens:
                entity_tokens.append(token)
        evidence['line_ids'] = ['sketch:' + token for token in entity_tokens
                                if token in token_to_id]

        if kind == 'midpoint':
            curve = _read(constraint, 'midPointCurve')
            point = _read(constraint, 'point')
            curve_token = _token(curve) if curve else None
            if curve_token and curve_token in token_to_id:
                evidence['line_ids'] = ['sketch:' + curve_token]
                curve_line = next((line for line in lines if line['id'] == 'sketch:' + curve_token), None)
                if curve_line and len(curve_line['points']) >= 2:
                    evidence['p0'], evidence['p1'] = curve_line['points'][0], curve_line['points'][-1]
            try:
                evidence['midpoint'] = _model_point(sketch, point.geometry)
            except Exception:
                evidence['midpoint'] = None
            try:
                x, y = sketch.xDirection, sketch.yDirection
                normal = (x.y * y.z - x.z * y.y,
                          x.z * y.x - x.x * y.z,
                          x.x * y.y - x.y * y.x)
                evidence['plane_normal'] = normal
            except Exception:
                evidence['plane_normal'] = None
            try:
                connected = _entity_ids(point.connectedEntities)
            except Exception:
                connected = []
            evidence['affected_line_ids'] = ['sketch:' + token for token in connected
                                              if token in token_to_id]
            if evidence.get('p0') and evidence.get('p1') and evidence.get('midpoint'):
                evidence['segment'] = [evidence['p0'], evidence['p1']]
        elif kind in ('horizontal', 'vertical'):
            line = _read(constraint, 'line')
            token = _token(line) if line else None
            evidence['line_ids'] = ['sketch:' + token] if token in token_to_id else []
            evidence['orientation'] = kind

        constraints.append(evidence)
    return lines, constraints
