"""Check WARA rack placement before reset relaxation moves the parts."""

from itertools import product

import agxCollide

from agxcave.agxenvs.assets import Pile
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxtasks.WARA.config.wara_task_cfg import WaraChallengeSceneCfg


def test_wara_pile_bounds_keep_parts_clear_of_rack_box(application):
    scene = WaraChallengeSceneCfg()
    box_cfg = scene.box_rack_middle_center
    with CleanupStack() as cleanup:
        box = box_cfg.class_type(box_cfg)
        cleanup.callback(box.close)
        cfg = scene.pile_part_d_rack_middle
        assert cfg.position_bounds is not None
        x_bounds, (low, high), z_bounds = cfg.position_bounds

        # Pin one part at each edge, including the lowest and highest allowed positions.
        cfg.num_objects = 1
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        part = next(iter(pile.bodies.values()))
        pairs = [
            (g, h)
            for g, h in product(part.getGeometries(), box.body.getGeometries())
            if g.getEnableCollisions() and h.getEnableCollisions() and g.canCollide(h)
        ]
        assert pairs
        for x, y in product(x_bounds, (low, (low + high) / 2, high)):
            cfg.position_bounds = ((x, x), (y, y), z_bounds)
            pile.reset()
            for g, h in pairs:
                contact = agxCollide.GeometryCollider.calculateContacts(g, h)
                assert all(point.getDepth() <= 1e-6 for point in contact.points()), (x, y, g.getName(), h.getName())
