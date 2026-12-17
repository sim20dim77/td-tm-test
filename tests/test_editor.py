import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from editor import SceneEditor  # noqa: E402
from scene import Scene  # noqa: E402


def make_editor():
    sc = Scene(10.0, 7.0, 20.0, 10, 1.0)
    return SceneEditor(sc)


def test_sources_go_after_regions():
    ed = make_editor()
    ed.add_source('plane')
    ed.add_region('circle')
    kinds = [o.type for o in ed.scene.objects]
    assert kinds == ['circle', 'plane']


def test_polygon_needs_three_vertices_then_closes():
    ed = make_editor()
    assert ed.add_region('polygon') is None
    assert ed.drawing
    ed.add_vertex(1, 1)
    ed.add_vertex(3, 1)
    with pytest.raises(ValueError, match='минимум 3'):
        ed.finish_polygon()
    ed.add_vertex(2, 3)
    obj = ed.finish_polygon()
    assert obj.type == 'polygon' and len(obj.params['points']) == 3
    assert not ed.drawing and ed.selected is obj


def test_cancel_polygon_clears_state():
    ed = make_editor()
    ed.add_region('polygon')
    ed.add_vertex(1, 1)
    assert ed.cancel_polygon() is True
    assert not ed.drawing and ed.poly_pts == []
    assert ed.cancel_polygon() is False


def test_pick_and_drag_moves_object():
    ed = make_editor()
    obj = ed.add_region('circle')
    x0, y0 = obj.position()
    hit = ed.pick(x0, y0, tol=0.1)
    assert hit is obj
    ed.begin_drag(obj, x0, y0)
    ed.drag_to(x0 + 1.0, y0 + 0.5)
    assert ed.end_drag() is True
    assert obj.position() == pytest.approx((x0 + 1.0, y0 + 0.5))


def test_click_without_move_is_not_a_drag():
    ed = make_editor()
    obj = ed.add_region('circle')
    ed.begin_drag(obj, 0, 0)
    assert ed.end_drag() is False


def test_duplicate_and_delete():
    ed = make_editor()
    first = ed.add_region('rect')
    copy = ed.duplicate_selected()
    assert ed.scene.objects[1] is copy and copy is not first
    ed.delete_selected()
    assert ed.selected is None
    assert len(ed.scene.objects) == 1


def test_move_in_list_swaps_order():
    ed = make_editor()
    a = ed.add_region('circle')
    b = ed.add_region('rect')
    ed.select(a)
    ed.move_in_list(1)
    assert ed.scene.objects[0] is b and ed.scene.objects[1] is a
