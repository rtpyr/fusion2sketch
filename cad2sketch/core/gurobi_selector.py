"""Optional Gurobi line-selection model with explicit reference-style evidence.

The model ports the reference objective terms and the evidence-driven
anchoring, midpoint, overlap, tangency, projection, and descendant constraints
that can be represented by the current line records. Fusion-specific evidence
that is unavailable is not inferred here. Operation-specific extrusion flow
still requires explicit `extrusion_paths` annotations from its extractor.
"""

from .engine import _line_intersections, _overlap_ratio
from .constraint_evidence import MIDPOINT_CATEGORIES


def _line_ids(lines):
    values = [line.get('id', index) for index, line in enumerate(lines)]
    if len(set(values)) != len(values):
        raise ValueError('line ids must be unique for Gurobi selection')
    return values


def _intersection_groups(lines, order, tolerance):
    """Return preceding-line groups at each distinct projected crossing."""
    groups = [[] for _ in lines]
    hits_by_line = [dict() for _ in lines]
    for position, current in enumerate(order):
        point_hits = []
        for previous in order[:position]:
            hits = _line_intersections(lines[previous], lines[current], tolerance)
            if not hits:
                continue
            hits_by_line[current][previous] = hits
            for _, _, hit in hits:
                point_hits.append(((hit[0], hit[1]), previous))

        # Cluster by Euclidean distance instead of rounding into fixed grid
        # cells. A crossing close to a cell boundary must still be the same
        # graph node, and adjacent polyline segments often report the same hit.
        buckets = {}
        parent = list(range(len(point_hits)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first, second):
            first_root, second_root = find(first), find(second)
            if first_root != second_root:
                parent[second_root] = first_root

        for hit_index, (point, _) in enumerate(point_hits):
            cell = (int(point[0] // tolerance), int(point[1] // tolerance))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other_index in buckets.get((cell[0] + dx, cell[1] + dy), ()):
                        other = point_hits[other_index][0]
                        if (point[0] - other[0]) ** 2 + (point[1] - other[1]) ** 2 <= tolerance ** 2:
                            union(hit_index, other_index)
            buckets.setdefault(cell, []).append(hit_index)

        point_groups = {}
        for hit_index, (_, previous) in enumerate(point_hits):
            point_groups.setdefault(find(hit_index), set()).add(previous)
        groups[current] = list(point_groups.values())
    return groups, hits_by_line


def _depth_occlusions(lines, hits_by_line, depth_tolerance):
    pairs = set()
    for current, prior_hits in enumerate(hits_by_line):
        for previous, hits in prior_hits.items():
            depths_a = lines[previous].get('depths')
            depths_b = lines[current].get('depths')
            if not depths_a or not depths_b:
                continue
            for segment_a, segment_b, hit in hits:
                ta, tb = hit[2], hit[3]
                da = depths_a[min(segment_a, len(depths_a) - 1)] * (1 - ta) + \
                     depths_a[min(segment_a + 1, len(depths_a) - 1)] * ta
                db = depths_b[min(segment_b, len(depths_b) - 1)] * (1 - tb) + \
                     depths_b[min(segment_b + 1, len(depths_b) - 1)] * tb
                if abs(da - db) > depth_tolerance:
                    pairs.add((min(previous, current), max(previous, current)))
    for i, line in enumerate(lines):
        for raw_id in line.get('occlusions', ()):
            # Explicit reference-style occlusion links can use stable line IDs.
            try:
                j = next(k for k, item in enumerate(lines) if item.get('id', k) == raw_id)
            except StopIteration:
                continue
            if i != j:
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def _overlap_map(lines, ids, id_to_index, tolerance):
    result = [set() for _ in lines]
    for i, line in enumerate(lines):
        for other in line.get('overlapping_line_ids', ()):
            if other in id_to_index:
                result[i].add(id_to_index[other])
        # Infer only near-complete, symmetric overlaps. Partial shared edges
        # remain useful graph evidence and should not be treated as duplicates.
        for j in range(i):
            forward = _overlap_ratio(line, lines[j], tolerance)
            backward = _overlap_ratio(lines[j], line, tolerance)
            if min(forward, backward) >= 0.85:
                result[i].add(j)
                result[j].add(i)
    return result


def _midpoint_records(lines, ids, id_to_index):
    records = {}
    for i, line in enumerate(lines):
        for group in line.get('midpoint_groups', ()):
            if not isinstance(group, dict):
                continue
            group_id = group.get('id', 'midpoint-%d-%d' % (i, len(records)))
            normalized = {'id': group_id, 'affected': set(), 'roles': {role: set() for role in MIDPOINT_CATEGORIES}}
            for role in MIDPOINT_CATEGORIES:
                normalized['roles'][role].update(id_to_index[v] for v in group.get(role, ()) if v in id_to_index)
            normalized['affected'].add(i)
            if group_id in records:
                records[group_id]['affected'].add(i)
                for role in MIDPOINT_CATEGORIES:
                    records[group_id]['roles'][role].update(normalized['roles'][role])
            else:
                records[group_id] = normalized
    return list(records.values())


def _projection_records(lines, id_to_index):
    records = {}
    evidenced_ids = set()
    for i, line in enumerate(lines):
        for evidence in line.get('constraint_evidence', ()):
            if not isinstance(evidence, dict) or evidence.get('type') != 'projection':
                continue
            group_id = evidence.get('id')
            if group_id is None:
                continue
            evidenced_ids.add(group_id)
            record = records.setdefault(group_id, {'support': set(), 'affected': set()})
            record['support'].update(id_to_index[v] for v in evidence.get('line_ids', ()) if v in id_to_index)
            record['affected'].update(id_to_index[v] for v in evidence.get('affected_line_ids', ()) if v in id_to_index)
        for group_id in line.get('projection_constraint_ids', ()):
            if group_id in evidenced_ids:
                continue
            records.setdefault(group_id, {'support': set(), 'affected': set()})
            # Legacy annotations do not distinguish support from affected lines.
            records[group_id]['support'].add(i)
    return records


def _add_midpoint_constraints(model, gp, GRB, lines, ids, id_to_index,
                              x, full_anchor, tolerance):
    midpoint_mains = {}
    records = _midpoint_records(lines, ids, id_to_index)
    for record_index, record in enumerate(records):
        roles = record['roles']
        all_indices = sorted(set().union(*roles.values()))
        main = model.addVar(vtype=GRB.BINARY, name='midpoint_main_%d' % record_index)
        midpoint_mains[record['id']] = main
        role_vars = {}
        for role_index, role in enumerate(MIDPOINT_CATEGORIES):
            role_vars[role] = {}
            for line_index in sorted(roles[role]):
                variable = model.addVar(vtype=GRB.BINARY,
                    name='midpoint_role_%d_%d_%d' % (record_index, role_index, line_index))
                role_vars[role][line_index] = variable
                model.addConstr(variable <= x[line_index])
            model.addConstr(gp.quicksum(role_vars[role].values()) <= 1)

        selected_group_lines = [role_vars[role][line_index]
                                for role in MIDPOINT_CATEGORIES
                                for line_index in role_vars[role]]
        for line_index in all_indices:
            per_role = [role_vars[role][line_index] for role in MIDPOINT_CATEGORIES
                        if line_index in role_vars[role]]
            if len(per_role) > 1:
                model.addConstr(gp.quicksum(per_role) <= 1)
        model.addConstr(gp.quicksum(selected_group_lines) >= 7 * main)

        # Count selected pair intersections and valence-three intersections
        # among the seven role sets, following the reference midpoint pattern.
        group_set = set(all_indices)
        pair_witnesses, triple_witnesses = [], []
        for source in all_indices:
            source_vars = [role_vars[role][source] for role in MIDPOINT_CATEGORIES
                           if source in role_vars[role]]
            if not source_vars:
                continue
            source_var = gp.quicksum(source_vars)
            point_groups = {}
            for other in group_set:
                if source == other:
                    continue
                for _, _, hit in _line_intersections(lines[source], lines[other], tolerance):
                    key = (round(hit[0] / tolerance), round(hit[1] / tolerance))
                    point_groups.setdefault(key, set()).add(other)
            for point_index, others in enumerate(point_groups.values()):
                other_vars = [role_vars[role][other]
                              for other in others for role in MIDPOINT_CATEGORIES
                              if other in role_vars[role]]
                if not other_vars:
                    continue
                selected_others = gp.quicksum(other_vars)
                pair = model.addVar(vtype=GRB.BINARY,
                    name='midpoint_pair_%d_%d_%d' % (record_index, source, point_index))
                model.addConstr(pair <= source_var)
                model.addConstr(pair <= selected_others)
                for other_var in other_vars:
                    model.addConstr(pair >= source_var + other_var - 1)
                pair_witnesses.append(pair)
                if len(others) > 1:
                    triple = model.addVar(vtype=GRB.BINARY,
                        name='midpoint_triple_%d_%d_%d' % (record_index, source, point_index))
                    model.addConstr(triple <= source_var)
                    model.addConstr(2 * triple <= selected_others)
                    model.addConstr(selected_others <= 1 + (len(other_vars) - 1) * triple)
                    triple_witnesses.append(triple)
        model.addConstr(gp.quicksum(pair_witnesses) >= 7 * main)
        model.addConstr(gp.quicksum(triple_witnesses) >= 5 * main)
        for affected in record['affected']:
            model.addConstr(full_anchor[affected] <= main)
    return midpoint_mains


def select_lines_gurobi(lines, lambda_1=0.5, lambda_2=0.1, lambda_0=1.0,
                        intersection_tolerance=0.0025, depth_tolerance=1e-4,
                        time_limit=None, verbose=False):
    """Select lines with the optional Gurobi backend.

    Supported annotations include `midpoint_groups`, `tangent_intersections`,
    `alignment_support`, `projection` constraint evidence, `extrusion_paths`,
    `descendants`, `overlapping_line_ids`, and explicit `occlusions`. These
    terms are only as complete as their upstream evidence. License and solve
    errors are propagated; a feasible incumbent is returned when available.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as error:
        raise ImportError('Gurobi backend requires gurobipy and a valid Gurobi license') from error

    count = len(lines)
    if count == 0:
        return []
    if intersection_tolerance <= 0:
        raise ValueError('intersection_tolerance must be positive')
    ids = _line_ids(lines)
    id_to_index = {line_id: i for i, line_id in enumerate(ids)}
    order = sorted(range(count), key=lambda i: (lines[i].get('sequence', i), i))
    anchor_groups, hits_by_line = _intersection_groups(lines, order, intersection_tolerance)
    occlusions = _depth_occlusions(lines, hits_by_line, depth_tolerance)
    overlaps = _overlap_map(lines, ids, id_to_index, intersection_tolerance)

    model = gp.Model('cad2sketch_reference_line_selection')
    model.Params.OutputFlag = 1 if verbose else 0
    if time_limit is not None:
        model.Params.TimeLimit = float(time_limit)
    x = model.addVars(count, vtype=GRB.BINARY, name='select')
    full = model.addVars(count, vtype=GRB.BINARY, name='full_anchor')
    half = model.addVars(count, vtype=GRB.BINARY, name='half_anchor')
    positional = model.addVars(count, vtype=GRB.BINARY, name='positional_anchor')
    tangent = model.addVars(count, vtype=GRB.BINARY, name='tangent_anchor')
    align = model.addVars(count, vtype=GRB.BINARY, name='alignment_support')

    intersection_vars, positional_intersection_vars = {}, {}
    positional_patterns = {}
    for i in range(count):
        model.addConstr(full[i] <= x[i])
        model.addConstr(half[i] <= x[i])
        model.addConstr(positional[i] <= x[i])
        model.addConstr(tangent[i] <= x[i])
        model.addConstr(align[i] <= x[i])
        model.addConstr(full[i] + half[i] <= 1)

        groups = anchor_groups[i]
        if groups and not lines[i].get('ellipse_fitting', False):
            group_vars = []
            for group_index, alternatives in enumerate(groups):
                alternative_set = set(alternatives)
                witness = model.addVar(vtype=GRB.BINARY,
                    name='anchor_intersection_%d_%d' % (i, group_index))
                intersection_vars[i, group_index] = witness
                model.addConstr(witness <= x[i])
                alternatives = sorted(alternatives)
                model.addConstr(witness <= gp.quicksum(x[j] for j in alternatives))
                for j in alternatives:
                    model.addConstr(witness >= x[i] + x[j] - 1)
                group_vars.append(witness)
                # A positional intersection is supported by two selected,
                # non-overlapping lines crossing at the same location.
                pattern_vars = []
                for candidate in alternatives:
                    cluster = {candidate}
                    frontier = [candidate]
                    while frontier:
                        current = frontier.pop()
                        for other in overlaps[current] & alternative_set:
                            if other not in cluster:
                                cluster.add(other)
                                frontier.append(other)
                    compatible = sorted((alternative_set - cluster) | {candidate})
                    if len(compatible) < 2:
                        continue
                    pattern = model.addVar(vtype=GRB.BINARY,
                        name='position_pattern_%d_%d_%d' % (i, group_index, candidate))
                    model.addConstr(pattern <= x[i])
                    model.addConstr(gp.quicksum(x[j] for j in compatible) >= 2 * pattern)
                    pattern_vars.append(pattern)
                p_witness = model.addVar(vtype=GRB.BINARY,
                    name='positional_intersection_%d_%d' % (i, group_index))
                positional_intersection_vars[i, group_index] = p_witness
                model.addConstr(p_witness <= x[i])
                model.addConstr(p_witness <= gp.quicksum(pattern_vars))
                positional_patterns[i, group_index] = pattern_vars

            if len(groups) > 1:
                for witness in group_vars:
                    model.addConstr(full[i] <= witness)
                model.addConstr(half[i] <= gp.quicksum(group_vars))
            else:
                model.addConstr(full[i] == 0)
                model.addConstr(half[i] <= gp.quicksum(group_vars))
            model.addConstr(positional[i] <= gp.quicksum(
                positional_intersection_vars[i, group_index] for group_index in range(len(groups))))
        elif lines[i].get('ellipse_fitting', False):
            model.addConstr(full[i] <= tangent[i])
            model.addConstr(half[i] == 0)
            model.addConstr(positional[i] == 0)
        else:
            model.addConstr(full[i] == 0)
            model.addConstr(half[i] == 0)
            model.addConstr(positional[i] == 0)

        tangent_groups = lines[i].get('tangent_intersections', ())
        tangent_witnesses = []
        for group_index, alternatives in enumerate(tangent_groups):
            indices = [id_to_index[v] for v in alternatives if v in id_to_index]
            if not indices:
                continue
            witness = model.addVar(vtype=GRB.BINARY,
                name='tangent_intersection_%d_%d' % (i, group_index))
            model.addConstr(witness <= x[i])
            model.addConstr(witness <= gp.quicksum(x[j] for j in indices))
            for j in indices:
                model.addConstr(witness >= x[i] + x[j] - 1)
            tangent_witnesses.append(witness)
        if tangent_groups and len(tangent_witnesses) == len(tangent_groups):
            for witness in tangent_witnesses:
                model.addConstr(tangent[i] <= witness)
        else:
            model.addConstr(tangent[i] == 0)

        alignment_groups = lines[i].get('alignment_support', ())
        alignment_witnesses = []
        for group_index, alternatives in enumerate(alignment_groups):
            indices = [id_to_index[v] for v in alternatives if v in id_to_index]
            if not indices:
                continue
            witness = model.addVar(vtype=GRB.BINARY,
                name='alignment_group_%d_%d' % (i, group_index))
            model.addConstr(witness <= gp.quicksum(x[j] for j in indices))
            alignment_witnesses.append(witness)
        if alignment_groups and len(alignment_witnesses) == len(alignment_groups):
            for witness in alignment_witnesses:
                model.addConstr(align[i] <= witness)
        else:
            model.addConstr(align[i] == 0)

        # A Fusion feature line marked as fully constructed through an
        # alignment relation must have that explicit relationship selected.
        if lines[i].get('requires_alignment_support', False):
            model.addConstr(full[i] <= align[i])

    midpoint_mains = _add_midpoint_constraints(model, gp, GRB, lines, ids,
        id_to_index, x, full, intersection_tolerance)

    projection_records = _projection_records(lines, id_to_index)
    projection_vars = {}
    for group_id, record in projection_records.items():
        support = sorted(record['support'])
        if not support:
            continue
        active = model.addVar(vtype=GRB.BINARY, name='projection_%s' % len(projection_vars))
        projection_vars[group_id] = active
        model.addConstr(active <= gp.quicksum(x[j] for j in support))
        for affected in record['affected']:
            model.addConstr(full[affected] <= active)

    # The reference extrusion condition is a same-plane directed path from an
    # endpoint anchor group to the opposite endpoint. Callers supply each
    # plane's DAG as plain IDs; unit flow ensures the path uses selected lines.
    for i, line in enumerate(lines):
        graph_records = line.get('extrusion_path_graphs', ())
        graph_flows = []
        for graph_index, graph in enumerate(graph_records):
            nodes = [id_to_index[v] for v in graph.get('nodes', ()) if v in id_to_index]
            node_set = set(nodes)
            starts = sorted(set(id_to_index[v] for v in graph.get('start_ids', ())
                                if v in id_to_index and id_to_index[v] in node_set))
            ends = sorted(set(id_to_index[v] for v in graph.get('end_ids', ())
                              if v in id_to_index and id_to_index[v] in node_set))
            edges = [(id_to_index[a], id_to_index[b])
                     for a, b in graph.get('edges', ())
                     if a in id_to_index and b in id_to_index and
                     id_to_index[a] in node_set and id_to_index[b] in node_set]
            if not starts or not ends or not edges:
                continue
            incoming = {node: [] for node in nodes}
            outgoing = {node: [] for node in nodes}
            for edge_index, (source, target) in enumerate(edges):
                if source == target:
                    continue
                flow = model.addVar(vtype=GRB.BINARY,
                    name='extrude_flow_%d_%d_%d' % (i, graph_index, edge_index))
                outgoing[source].append(flow)
                incoming[target].append(flow)
                model.addConstr(flow <= x[source])
                model.addConstr(flow <= x[target])
            start_vars, end_vars = {}, {}
            for node_index, node in enumerate(nodes):
                if node in starts:
                    start_var = model.addVar(vtype=GRB.BINARY,
                        name='extrude_start_%d_%d_%d' % (i, graph_index, node_index))
                    start_vars[node] = start_var
                    model.addConstr(start_var <= x[node])
                if node in ends:
                    end_var = model.addVar(vtype=GRB.BINARY,
                        name='extrude_end_%d_%d_%d' % (i, graph_index, node_index))
                    end_vars[node] = end_var
                    model.addConstr(end_var <= x[node])
                used = model.addVar(vtype=GRB.BINARY,
                    name='extrude_node_%d_%d_%d' % (i, graph_index, node_index))
                incident = incoming[node] + outgoing[node] + \
                           ([start_vars[node]] if node in start_vars else []) + \
                           ([end_vars[node]] if node in end_vars else [])
                model.addConstr(used <= x[node])
                for variable in incident:
                    model.addConstr(used >= variable)
                model.addConstr(used <= gp.quicksum(incident))
                if len(anchor_groups[node]) > 1 and not lines[node].get('ellipse_fitting', False):
                    model.addConstr(used <= full[node])
                model.addConstr((start_vars[node] if node in start_vars else 0) +
                    gp.quicksum(incoming[node]) ==
                    (end_vars[node] if node in end_vars else 0) +
                    gp.quicksum(outgoing[node]))
            graph_flows.append((gp.quicksum(start_vars.values()),
                                gp.quicksum(end_vars.values())))
        if line.get('requires_extrusion_path', False):
            if graph_flows:
                model.addConstr(gp.quicksum(start for start, _ in graph_flows) == full[i])
                model.addConstr(gp.quicksum(end for _, end in graph_flows) == full[i])
            else:
                model.addConstr(full[i] == 0)

    for i, line in enumerate(lines):
        path_witnesses = []
        for path_index, path in enumerate(line.get('projection_paths', ())):
            indices = [id_to_index[v] for v in path if v in id_to_index]
            if not indices:
                continue
            path_var = model.addVar(vtype=GRB.BINARY,
                name='projection_path_%d_%d' % (i, path_index))
            for j in indices:
                model.addConstr(path_var <= x[j])
            path_witnesses.append(path_var)
        if line.get('requires_projection_support', False):
            if path_witnesses:
                model.addConstr(full[i] <= gp.quicksum(path_witnesses))
            else:
                model.addConstr(full[i] == 0)

    # Midpoint/projection evidence also gates full construction as in the
    # reference. Keep these restrictions separate: both can be required.
    for i, line in enumerate(lines):
        for group_id in line.get('required_midpoint_groups', ()):
            if group_id in midpoint_mains:
                model.addConstr(full[i] <= midpoint_mains[group_id])
        for group_id in line.get('required_projection_groups', ()):
            if group_id in projection_vars:
                model.addConstr(full[i] <= projection_vars[group_id])

    # Descendant penalties are an exact conjunction over supplied lineage
    # records: selected ancestor, selected descendant, and ancestor not full.
    descendant_terms = []
    for ancestor, line in enumerate(lines):
        for raw_descendant in line.get('descendants', ()):
            if raw_descendant not in id_to_index:
                continue
            descendant = id_to_index[raw_descendant]
            unsupported = model.addVar(vtype=GRB.BINARY,
                name='unsupported_descendant_%d_%d' % (ancestor, descendant))
            model.addConstr(unsupported <= x[ancestor])
            model.addConstr(unsupported <= x[descendant])
            model.addConstr(unsupported <= 1 - full[ancestor])
            model.addConstr(unsupported >= x[ancestor] + x[descendant] - full[ancestor] - 1)
            descendant_terms.append(unsupported)

    occlusion_vars = model.addVars(range(len(occlusions)), vtype=GRB.BINARY, name='occlusion')
    for index, (i, j) in enumerate(occlusions):
        model.addConstr(x[i] + x[j] <= 1 + occlusion_vars[index])

    visibility = gp.quicksum(x[i] * max(0.0, min(1.0, float(line.get('visibility', 1.0))))
                             for i, line in enumerate(lines))
    full_penalty = gp.quicksum(x[i] - full[i] for i, line in enumerate(lines)
                               if len(anchor_groups[i]) > 1 and not line.get('ellipse_fitting', False))
    half_penalty = gp.quicksum(0.5 * (x[i] - half[i]) for i, line in enumerate(lines)
                               if len(anchor_groups[i]) == 1 and not line.get('ellipse_fitting', False))
    positional_penalty = gp.quicksum(0.5 * (x[i] - positional[i])
        for i in range(count) if positional_patterns.get(i))
    tangent_penalty = gp.quicksum(x[i] - tangent[i] for i, line in enumerate(lines)
                                  if line.get('tangent_intersections'))
    clutter = gp.quicksum(occlusion_vars.values())
    trivial = gp.quicksum(1e-5 * x[i] for i, line in enumerate(lines)
                          if not line.get('original_feature_line', line.get('kind') in ('feature', 'silhouette')))
    objective = (lambda_0 * visibility - lambda_1 *
        (full_penalty + half_penalty + positional_penalty + tangent_penalty +
         gp.quicksum(descendant_terms)) - lambda_2 * clutter - trivial)
    model.setObjective(objective, GRB.MAXIMIZE)
    model.optimize()
    if model.SolCount == 0:
        raise RuntimeError('Gurobi returned no feasible line-selection solution (status %s)' % model.Status)
    return [line for i, line in enumerate(lines) if x[i].X > 0.5]
