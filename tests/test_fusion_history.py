import unittest

from cad2sketch.fusion.extract import extract_timeline, extract_timeline_history, timeline_summary


class Point:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class Evaluator:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def getParameterExtents(self):
        return True, 0.0, 1.0

    def getPointAtParameter(self, t):
        return True, Point(*(self.a[i] + t*(self.b[i]-self.a[i]) for i in range(3)))


class Edge:
    isDegenerate = False

    def __init__(self, a, b):
        self.evaluator = Evaluator(a, b)


class Body:
    def __init__(self, edges):
        self.edges = edges


class Feature:
    objectType = 'adsk::fusion::ExtrudeFeature'
    isSuppressed = False

    def __init__(self, component, bodies):
        self.parentComponent = component
        self.bodies = bodies


class Row:
    def __init__(self, timeline, entity, name):
        self.timeline, self.entity, self.name = timeline, entity, name

    def rollTo(self, roll_before):
        self.timeline.markerPosition = 1 if roll_before else 2
        return True


class Group:
    isGroup = True

    def __init__(self, children):
        self.children = children
        self.count = len(children)

    def item(self, index):
        return self.children[index]


class Timeline:
    def __init__(self, rows, marker=3):
        self.rows, self.markerPosition = rows, marker
        for row in rows:
            row.timeline = self

    @property
    def count(self):
        return len(self.rows)

    def item(self, index):
        return self.rows[index]


class Design:
    def __init__(self, timeline):
        self.timeline = timeline


class TimelineHistoryTests(unittest.TestCase):
    def test_nested_timeline_groups_are_flattened_in_order(self):
        first = Row(None, None, 'Sketch row')
        second = Row(None, None, 'Feature row')
        timeline = Timeline([Group([first, Group([second])])])
        rows = extract_timeline(Design(timeline))
        self.assertEqual([row['name'] for row in rows], ['Sketch row', 'Feature row'])
        self.assertLess(rows[0]['sequence'], rows[1]['sequence'])

    def test_history_capture_orders_edges_and_restores_marker(self):
        component = object()
        feature = Feature(component, [Body([Edge((0, 0, 0), (1, 0, 0))])])
        timeline = Timeline([Row(None, None, 'Sketch1'), Row(None, feature, 'Extrude1')], marker=2)
        design = Design(timeline)
        summary = timeline_summary(design)
        self.assertEqual(summary[0]['operation'], 'opaque')
        self.assertEqual(summary[1]['operation'], 'extrude')
        lines = extract_timeline_history(design, component)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]['operation'], 'extrude')
        self.assertEqual(lines[0]['points'][0], (0.0, 0.0, 0.0))
        self.assertEqual(timeline.markerPosition, 2)

    def test_history_restores_marker_after_unreadable_feature(self):
        component = object()
        feature = Feature(component, None)
        timeline = Timeline([Row(None, feature, 'Bad body feature')], marker=9)
        lines = extract_timeline_history(Design(timeline), component)
        self.assertEqual(lines, [])
        self.assertEqual(timeline.markerPosition, 9)


if __name__ == '__main__':
    unittest.main()
