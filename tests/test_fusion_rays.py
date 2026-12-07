import sys
import types
import unittest
from unittest.mock import patch

from cad2sketch.fusion.extract import _ray_is_occluded


class Collection:
    def __init__(self, point):
        self.point = point
        self.count = 1

    def item(self, index):
        return self.point


class HitPoints:
    count = 0
    point = None

    def item(self, index):
        return self.point


class RayComponent:
    def __init__(self, hit_point):
        self.hit_point = hit_point

    def findBRepUsingRay(self, origin, direction, entity_type, tolerance, visible_only, hits):
        hits.point = self.hit_point
        return Collection(self.hit_point)


class FusionRayTests(unittest.TestCase):
    def run_ray(self, point_z, hit_z):
        point_type = type('Point3D', (), {'create': staticmethod(lambda x, y, z: types.SimpleNamespace(x=x, y=y, z=z))})
        vector_type = type('Vector3D', (), {'create': staticmethod(lambda x, y, z: (x, y, z))})
        collection_type = type('ObjectCollection', (), {'create': staticmethod(lambda: HitPoints())})
        core = types.ModuleType('adsk.core')
        core.Point3D, core.Vector3D, core.ObjectCollection = point_type, vector_type, collection_type
        fusion = types.ModuleType('adsk.fusion')
        fusion.BRepEntityTypes = types.SimpleNamespace(BRepFaceEntityType=1)
        adsk = types.ModuleType('adsk')
        adsk.core, adsk.fusion = core, fusion
        component = RayComponent(types.SimpleNamespace(x=0, y=0, z=hit_z))
        with patch.dict(sys.modules, {'adsk': adsk, 'adsk.core': core, 'adsk.fusion': fusion}):
            return _ray_is_occluded(component, (0, 0, point_z), (0, 0, 0), (0, 0, 1), 10)

    def test_front_surface_occludes_sample(self):
        self.assertTrue(self.run_ray(point_z=0, hit_z=1))

    def test_hit_behind_or_on_sample_does_not_occlude(self):
        self.assertFalse(self.run_ray(point_z=0, hit_z=-1))
        self.assertFalse(self.run_ray(point_z=0, hit_z=0))


if __name__ == '__main__':
    unittest.main()
