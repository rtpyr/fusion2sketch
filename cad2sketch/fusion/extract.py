"""Fusion timeline, B-rep, visibility, and operation-line extraction."""


def _xyz(point):
    return (point.x, point.y, point.z)


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _sample_edge(edge, samples=16):
    # Fusion evaluators can reject otherwise plausible parameters for some
    # trimmed or periodic B-rep edges. Keep failures local to that sample so a
    # single edge cannot abort the entire preview command.
    try:
        evaluator = edge.evaluator
        ok, start, end = evaluator.getParameterExtents()
    except Exception:
        return []
    if not ok or samples < 1:
        return []
    points = []
    for index in range(samples + 1):
        parameter = start + (end - start) * index / samples
        try:
            ok, point = evaluator.getPointAtParameter(parameter)
        except Exception:
            # Fusion evaluators can reject an isolated parameter on otherwise
            # usable edges. Keep the remaining samples instead of aborting the
            # entire body extraction.
            continue
        if ok:
            points.append(_xyz(point))
    return points


def _silhouette_curves(body, direction):
    """Return curves computed by Fusion's view-dependent silhouette kernel."""
    try:
        import adsk.core
        import adsk.fusion
        manager = adsk.fusion.TemporaryBRepManager.get()
        view = adsk.core.Vector3D.create(*direction)
    except Exception:
        return
    for face in body.faces:
        try:
            silhouette_body = manager.createSilhouetteCurves(face, view, False)
            if not silhouette_body:
                continue
            for edge in silhouette_body.edges:
                points = _sample_edge(edge)
                if len(points) >= 2:
                    yield points
        except Exception:
            continue


def _face_normal_at(face, point):
    try:
        ok, normal = face.evaluator.getNormalAtPoint(point)
        if ok:
            return (normal.x, normal.y, normal.z)
    except Exception:
        pass
    try:
        normal = face.geometry.normal
        return (normal.x, normal.y, normal.z)
    except Exception:
        return None


def _feature_name(feature):
    try:
        return feature.objectType.split('::')[-1].replace('Feature', '').lower()
    except Exception:
        return feature.__class__.__name__.lower()


def _try_collection(obj, name):
    try:
        value = getattr(obj, name)
        return list(value) if value else []
    except Exception:
        return []


def extract_timeline(design):
    """Describe API-visible timeline rows in chronological order.

    Fusion returns null `entity` for timeline records with no public API
    representation. Such rows are retained as opaque events, so chronology is
    not silently discarded.
    """
    result = []

    def visit(row):
        try:
            is_group = bool(row.isGroup)
        except Exception:
            is_group = False
        if is_group:
            try:
                children = [row.item(index) for index in range(row.count)]
            except Exception:
                children = []
            if children:
                for child in children:
                    visit(child)
                return
        result.append(_timeline_record(row, len(result), None))

    try:
        timeline = design.timeline
        for index in range(timeline.count):
            visit(timeline.item(index))
    except Exception:
        return []
    return result


def _timeline_record(row, index, child_index):
    entity = None
    try:
        entity = row.entity
    except Exception:
        pass
    record = {'sequence': index * 1000 + (child_index or 0),
              'name': '', 'operation': 'opaque', 'entity_type': '', 'suppressed': False}
    record['_row'] = row
    try:
        record['name'] = row.name or ''
    except Exception:
        pass
    if entity:
        try:
            record['entity_type'] = entity.objectType
            record['operation'] = _feature_name(entity)
        except Exception:
            record['operation'] = 'unknown'
        try:
            record['suppressed'] = bool(entity.isSuppressed)
        except Exception:
            pass
        # Keep the live entity private to the in-process extractor; callers can
        # request a JSON-safe summary with `include_entities=False`.
        record['_entity'] = entity
    return record


def timeline_summary(design):
    # Timeline records retain live Fusion objects for the extractor. Only
    # expose the plain metadata fields in the preview payload; neither row nor
    # entity handles can be serialized by json.dumps.
    return [{key: value for key, value in row.items() if not key.startswith('_')}
            for row in extract_timeline(design)]


def _edge_signature(points, precision=5):
    forward = tuple(tuple(round(value, precision) for value in point) for point in points)
    backward = tuple(reversed(forward))
    return min(forward, backward)


def extract_timeline_history(design, component=None, center=None, direction=None, camera_distance=None,
                             constraint_evidence=None):
    """Capture operation output edges while rolling through Fusion history.

    Fusion documents `Feature.bodies` as the bodies modified or created by a
    feature and recommends rolling to immediately after a row for valid body
    results. Samples are copied to plain coordinates before advancing. The
    original timeline marker is restored even when a feature cannot be read.
    """
    try:
        timeline = design.timeline
        saved_marker = timeline.markerPosition
    except Exception:
        return []
    result, previous_edges, previous_silhouettes = [], set(), set()
    try:
        for record in extract_timeline(design):
            row, feature = record.get('_row'), record.get('_entity')
            if not row or not feature or record.get('suppressed'):
                continue
            if component is not None:
                try:
                    if feature.parentComponent != component:
                        continue
                except Exception:
                    continue
            try:
                if not row.rollTo(False):
                    continue
            except Exception:
                continue
            # Sketch rows expose their authored curves and geometric
            # constraints even though they do not expose Feature.bodies.
            try:
                sketch_curves = feature.sketchCurves
                if sketch_curves is not None:
                    from .constraints import extract_sketch_geometry_and_constraints
                    sketch_lines, sketch_constraints = extract_sketch_geometry_and_constraints(
                        feature, record['sequence'])
                    result.extend(sketch_lines)
                    result.extend(_sketch_plane_scaffold(feature, record['sequence']))
                    if constraint_evidence is not None:
                        constraint_evidence.extend(sketch_constraints)
            except Exception:
                pass
            try:
                feature_bodies = list(feature.bodies)
            except Exception:
                feature_bodies = []
            current_edges = set()
            for body in feature_bodies:
                for edge in body.edges:
                    try:
                        if edge.isDegenerate:
                            continue
                        points = _sample_edge(edge)
                        if len(points) < 2:
                            continue
                        signature = _edge_signature(points)
                        current_edges.add(signature)
                        if signature in previous_edges:
                            continue
                        operation = record.get('operation', 'unknown')
                        kind = 'operation-profile' if operation in ('fillet', 'chamfer') else 'feature'
                        if component is not None and center is not None and direction is not None and camera_distance:
                            runs = _visible_runs(points, component, center, direction, camera_distance)
                        else:
                            runs = [(points, 1.0)]
                        for run, visibility in runs:
                            result.append({'points': run, 'kind': kind,
                                'priority': 0.92 if kind == 'feature' else 0.48,
                                'visibility': visibility, 'clutter': 0.0,
                                'sequence': record['sequence'] + 40, 'operation': operation,
                                'feature_name': record.get('name', '')})
                    except Exception:
                        continue
                if direction is not None:
                    for points in _silhouette_curves(body, direction):
                        signature = _edge_signature(points)
                        if signature in previous_silhouettes:
                            continue
                        previous_silhouettes.add(signature)
                        runs = (_visible_runs(points, component, center, direction, camera_distance)
                                if center is not None and camera_distance else [(points, 1.0)])
                        for run, visibility in runs:
                            result.append({'points': run, 'kind': 'silhouette',
                                'priority': 1.25, 'visibility': visibility, 'clutter': 0.0,
                                'sequence': record['sequence'] + 50,
                                'operation': record.get('operation', 'unknown'),
                                'feature_name': record.get('name', '')})
            previous_edges.update(current_edges)
            result.extend(_feature_construction_lines(feature, record['sequence']))
    finally:
        try:
            timeline.markerPosition = saved_marker
        except Exception:
            pass
    return result


def _ray_is_occluded(component, point, center, direction, camera_distance, target_body=None):
    """Return whether the first Fusion ray hit is in front of a curve sample."""
    try:
        import adsk.core
        import adsk.fusion
        origin = adsk.core.Point3D.create(*(center[i] + direction[i] * camera_distance for i in range(3)))
        ray = adsk.core.Vector3D.create(-direction[0], -direction[1], -direction[2])
        hits = adsk.core.ObjectCollection.create()
        faces = component.findBRepUsingRay(origin, ray,
                    adsk.fusion.BRepEntityTypes.BRepFaceEntityType, -1.0, True, hits)
        if not faces or faces.count == 0:
            return False
        first = _xyz(hits.item(0))
        hit_distance = _dot(tuple(first[i] - center[i] for i in range(3)), direction)
        point_distance = _dot(tuple(point[i] - center[i] for i in range(3)), direction)
        # Ignore the target surface's own hit, within the kernel modeling tolerance.
        return hit_distance > point_distance + max(1e-5, camera_distance * 1e-6)
    except Exception:
        return None


def _visible_runs(points, component, center, direction, camera_distance):
    from ..core.visibility import split_visibility_runs
    flags = [_ray_is_occluded(component, point, center, direction, camera_distance) for point in points]
    return split_visibility_runs(points, flags)


def _sketch_plane_scaffold(sketch, sequence):
    """Build a light construction frame from a sketch's real model-space bounds."""
    try:
        from .constraints import _curve_points

        x_axis = _xyz(sketch.xDirection)
        y_axis = _xyz(sketch.yDirection)
        origin = _xyz(sketch.origin)
        x_length = sum(value * value for value in x_axis) ** 0.5
        y_length = sum(value * value for value in y_axis) ** 0.5
        if x_length <= 1e-9 or y_length <= 1e-9:
            return []
        x_axis = tuple(value / x_length for value in x_axis)
        y_axis = tuple(value / y_length for value in y_axis)

        points = []
        endpoints = []
        curves = sketch.sketchCurves
        for index in range(curves.count):
            curve = curves.item(index)
            curve_points = _curve_points(sketch, curve, samples=8)
            points.extend(curve_points)
            endpoint_points = _curve_points(sketch, curve, samples=1)
            if endpoint_points:
                endpoints.extend((endpoint_points[0], endpoint_points[-1]))
        if len(points) < 2:
            return []

        x_values = [sum((point[i] - origin[i]) * x_axis[i] for i in range(3))
                    for point in points]
        y_values = [sum((point[i] - origin[i]) * y_axis[i] for i in range(3))
                    for point in points]
        x_min, x_max = min(x_values), max(x_values)
        y_min, y_max = min(y_values), max(y_values)
        span = max(x_max - x_min, y_max - y_min)
        if span <= 1e-8:
            return []
        margin = span * 0.12
        x_min, x_max = x_min - margin, x_max + margin
        y_min, y_max = y_min - margin, y_max + margin

        def point_at(x, y):
            return tuple(origin[i] + x_axis[i] * x + y_axis[i] * y for i in range(3))

        x_mid, y_mid = (x_min + x_max) * 0.5, (y_min + y_max) * 0.5
        segments = [
            ((x_min, y_min), (x_max, y_min)),
            ((x_max, y_min), (x_max, y_max)),
            ((x_max, y_max), (x_min, y_max)),
            ((x_min, y_max), (x_min, y_min)),
            ((x_mid, y_min), (x_mid, y_max)),
            ((x_min, y_mid), (x_max, y_mid)),
        ]

        # The reference builds two sketch-plane grid lines through each
        # authored vertex, then merges coincident lines. In Fusion we can
        # recover the vertex positions from sketch curves and clip those
        # axis-parallel guides to the geometry bounds. Perspective projection
        # gives the planar grid its depth cues in the generated view.
        grid_segments = []
        coordinate_tolerance = max(span * 1e-6, 1e-9)
        grid_coordinates = {
            (0, round(value / coordinate_tolerance)) for value in (x_min, x_mid, x_max)
        } | {
            (1, round(value / coordinate_tolerance)) for value in (y_min, y_mid, y_max)
        }
        for endpoint in endpoints:
            local_x = sum((endpoint[i] - origin[i]) * x_axis[i] for i in range(3))
            local_y = sum((endpoint[i] - origin[i]) * y_axis[i] for i in range(3))
            for axis, coordinate in ((0, local_x), (1, local_y)):
                if axis == 0:
                    key = (axis, round(coordinate / coordinate_tolerance))
                    segment = ((x_min, coordinate), (x_max, coordinate))
                else:
                    key = (axis, round(coordinate / coordinate_tolerance))
                    segment = ((coordinate, y_min), (coordinate, y_max))
                if key not in grid_coordinates:
                    grid_coordinates.add(key)
                    grid_segments.append(segment)
        segments.extend(grid_segments)

        return [{'points': [point_at(*a), point_at(*b)], 'kind': 'scaffold',
                 'priority': 0.1, 'visibility': 0.7, 'clutter': 0.0,
                 'sequence': sequence + 10 + index, 'operation': 'sketch-scaffold',
                 'scaffold_group': 'sketch-plane:%d' % sequence,
                 'scaffold_role': 'plane-grid' if index >= 6 else 'plane-frame'}
                for index, (a, b) in enumerate(segments)]
    except Exception:
        # A sketch with incomplete plane metadata still keeps its authored curves.
        return []


def _feature_construction_lines(feature, sequence):
    """Create operation-aware candidates from exposed feature result topology."""
    operation = _feature_name(feature)
    generated, projection_lines = [], []
    if operation not in ('extrude', 'revolve', 'loft', 'sweep', 'fillet', 'chamfer'):
        return generated
    face_names = ('startFaces', 'endFaces') if operation in ('extrude', 'revolve', 'loft', 'sweep') else ('faces',)
    start_faces, end_faces = _try_collection(feature, 'startFaces'), _try_collection(feature, 'endFaces')
    if operation == 'extrude' and start_faces and end_faces:
        start_vertices, end_vertices = [], []
        for face in start_faces:
            for vertex in _try_collection(face, 'vertices'):
                try:
                    start_vertices.append(_xyz(vertex.geometry))
                except Exception:
                    pass
        for face in end_faces:
            for vertex in _try_collection(face, 'vertices'):
                try:
                    end_vertices.append(_xyz(vertex.geometry))
                except Exception:
                    pass
        if start_vertices and end_vertices:
            start_center = tuple(sum(point[i] for point in start_vertices) / len(start_vertices) for i in range(3))
            end_center = tuple(sum(point[i] for point in end_vertices) / len(end_vertices) for i in range(3))
            translation = tuple(end_center[i] - start_center[i] for i in range(3))
            for point in start_vertices:
                expected = tuple(point[i] + translation[i] for i in range(3))
                target = min(end_vertices, key=lambda candidate: sum((candidate[i] - expected[i]) ** 2 for i in range(3)))
                projection_lines.append({'points': [point, target], 'kind': 'projection',
                                  'priority': 0.48, 'visibility': 0.72, 'clutter': 0.0,
                                  'sequence': sequence, 'operation': 'extrude'})
    for face_name in face_names:
        for face in _try_collection(feature, face_name):
            for edge in _try_collection(face, 'edges'):
                if getattr(edge, 'isDegenerate', False):
                    continue
                points = _sample_edge(edge, 8)
                if len(points) < 2:
                    continue
                if operation in ('fillet', 'chamfer'):
                    kind, priority = 'operation-profile', 0.42
                elif face_name == 'startFaces':
                    kind, priority = 'profile', 0.52
                else:
                    kind, priority = 'section', 0.38
                generated.append({'points': points, 'kind': kind, 'priority': priority,
                                  'visibility': 0.75, 'clutter': 0.0,
                                  'sequence': sequence + (10 if face_name == 'startFaces' else 20),
                                  'operation': operation})
    for line in projection_lines:
        line['sequence'] = sequence + 30
    generated.extend(projection_lines)
    return generated


def extract_bodies(bodies, theta, phi, include_construction=True, component=None,
                   camera_radius=1.4, design=None):
    """Return sampled feature lines, timeline-derived candidates, and center."""
    from ..core.engine import camera_basis

    lines, bounds = [], []
    direction, _, _ = camera_basis(theta, phi)
    for body_index, body in enumerate(bodies):
        box = body.boundingBox
        bounds.extend((_xyz(box.minPoint), _xyz(box.maxPoint)))
    if not bounds:
        return [], (0.0, 0.0, 0.0)
    center = tuple((min(p[i] for p in bounds) + max(p[i] for p in bounds)) / 2.0 for i in range(3))
    diagonal = sum((max(p[i] for p in bounds) - min(p[i] for p in bounds)) ** 2 for i in range(3)) ** 0.5
    camera_distance = max(diagonal * camera_radius, 1e-9)

    try:
        sequence = (design.timeline.count + 1) * 1000 if design else 1000000
    except Exception:
        sequence = 1000000
    for body in bodies:
        for edge in body.edges:
            if edge.isDegenerate:
                continue
            points = _sample_edge(edge)
            if len(points) < 2:
                continue
            faces = list(edge.faces)
            kind, priority = 'feature', 1.0
            if len(faces) == 1:
                kind, priority = 'silhouette', 1.25
            elif len(faces) >= 2:
                midpoint = edge.pointOnEdge
                normals = [_face_normal_at(face, midpoint) for face in faces[:2]]
                if all(normals):
                    facing = [_dot(normal, direction) for normal in normals]
                    if facing[0] * facing[1] <= 0:
                        kind, priority = 'silhouette', 1.35
            runs = _visible_runs(points, component, center, direction, camera_distance) if component else [(points, 1.0)]
            for run, visibility in runs:
                lines.append({'points': run, 'kind': kind, 'priority': priority,
                              'visibility': visibility, 'clutter': 0.0,
                              'sequence': sequence, 'operation': 'final-brep'})
                sequence += 1

        silhouette_signatures = set()
        for points in _silhouette_curves(body, direction):
            signature = _edge_signature(points)
            if signature in silhouette_signatures:
                continue
            silhouette_signatures.add(signature)
            runs = (_visible_runs(points, component, center, direction, camera_distance)
                    if component else [(points, 1.0)])
            for run, visibility in runs:
                lines.append({'points': run, 'kind': 'silhouette', 'priority': 1.4,
                              'visibility': visibility, 'clutter': 0.0,
                              'sequence': sequence, 'operation': 'final-brep-silhouette'})
                sequence += 1

    if design:
        constraint_evidence = []
        lines.extend(extract_timeline_history(design,
            component if component else (bodies[0].parentComponent if bodies else None),
            center, direction, camera_distance, constraint_evidence))

    # Keep a coarse envelope as a fallback scaffold. Timeline operations add
    # profile/section-specific candidates alongside it.
    if include_construction:
        for body in bodies:
            box = body.boundingBox
            lo, hi = box.minPoint, box.maxPoint
            lower = (lo.x, lo.y, lo.z)
            upper = (hi.x, hi.y, hi.z)
            corners = [(lo.x, lo.y, lo.z), (hi.x, lo.y, lo.z),
                       (hi.x, hi.y, lo.z), (lo.x, hi.y, lo.z),
                       (lo.x, lo.y, hi.z), (hi.x, lo.y, hi.z),
                       (hi.x, hi.y, hi.z), (lo.x, hi.y, hi.z)]
            for a, b in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)):
                lines.append({'points': [corners[a], corners[b]], 'kind': 'scaffold',
                              'priority': 0.12, 'visibility': 0.65, 'clutter': 0.0,
                              'sequence': -1, 'operation': 'envelope'})
                sequence += 1
            # Add a light two-division grid to the three envelope faces that
            # face the camera. Perspective projection turns these axis-aligned
            # guides into the volume scaffold used to establish depth.
            for fixed_axis in range(3):
                varying_axes = [axis for axis in range(3) if axis != fixed_axis]
                for side in (0, 1):
                    normal = [0.0, 0.0, 0.0]
                    normal[fixed_axis] = 1.0 if side else -1.0
                    if _dot(normal, direction) <= 0:
                        continue
                    fixed_value = upper[fixed_axis] if side else lower[fixed_axis]
                    for fraction in (1.0 / 3.0, 2.0 / 3.0):
                        for along_axis, offset_axis in (varying_axes, varying_axes[::-1]):
                            start, end = list(lower), list(lower)
                            start[fixed_axis] = end[fixed_axis] = fixed_value
                            offset_low, offset_high = lower[offset_axis], upper[offset_axis]
                            start[offset_axis] = end[offset_axis] = (
                                offset_low + (offset_high - offset_low) * fraction)
                            start[along_axis], end[along_axis] = lower[along_axis], upper[along_axis]
                            lines.append({'points': [tuple(start), tuple(end)], 'kind': 'scaffold',
                                          'priority': 0.06, 'visibility': 0.45, 'clutter': 0.0,
                                          'sequence': -1, 'operation': 'envelope-grid'})
                            sequence += 1
    if design and constraint_evidence:
        from ..core.constraint_evidence import attach_constraint_evidence
        attach_constraint_evidence(lines, constraint_evidence)
    if not include_construction:
        construction_kinds = {'scaffold', 'profile', 'section', 'projection'}
        lines = [line for line in lines if line.get('kind') not in construction_kinds]
    return lines, center
