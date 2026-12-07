"""Leakage-free crossed splits for OpenSketch experiments.

Three designer folds x three object folds. Fold ``k`` tests on
(designers in k) x (objects in k) and trains only on designers outside k
drawing objects outside k, so no test designer *and* no test object is seen
in training. Sketches by a test designer of a training object (or vice versa)
are excluded from that fold entirely.

Professionals drew all 12 objects; students drew 3-4 each, and every
designer drew ``house`` and (all but student7 aside) ``wobble_surface``, so
those two common objects sit in different folds. ``mixer`` has no mesh in
``objects.zip``; geometry-conditioned experiments drop it.
"""

DESIGNER_FOLDS = (
    ('Professional1', 'Professional4', 'student2', 'student6', 'student7'),
    ('Professional2', 'Professional5', 'student3', 'student4', 'student8'),
    ('Professional3', 'Professional6', 'student1', 'student5', 'student9'),
)
OBJECT_FOLDS = (
    ('house', 'bumps', 'mouse', 'vacuum_cleaner'),
    ('wobble_surface', 'flange', 'hairdryer', 'waffle_iron'),
    ('mixer', 'potato_chip', 'shampoo_bottle', 'tubes'),
)
OBJECTS_WITHOUT_MESH = ('mixer',)


def fold_of(designer, obj):
    d = next(i for i, f in enumerate(DESIGNER_FOLDS) if designer in f)
    o = next(i for i, f in enumerate(OBJECT_FOLDS) if obj in f)
    return d, o


def role(designer, obj, k):
    """'test', 'train' or None (excluded) for a sketch in fold k."""
    d, o = fold_of(designer, obj)
    if d == k and o == k:
        return 'test'
    if d != k and o != k:
        return 'train'
    return None
