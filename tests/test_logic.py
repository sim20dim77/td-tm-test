import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from logic import (apply_params, fmt, large_grid_message, low_ppw_message,  # noqa: E402
                   memory_message, object_info, parse_props, parse_scene_fields, parse_sim_params,
                   sim_summary, sim_summary_text)
from scene import Scene, SceneObject, example_scene, parse_points  # noqa: E402

GOOD_SCENE = dict(width='10', height='7', resolution='30', pml='20', eps_bg='1')


def test_scene_fields_accept_comma_decimal():
    v = parse_scene_fields(dict(GOOD_SCENE, width='10,5'))
    assert v['width'] == 10.5


@pytest.mark.parametrize('field, value, message', [
    ('width', '0', 'положительными'),
    ('resolution', '-3', 'положительными'),
    ('pml', '2.5', 'целое'),
    ('pml', '-1', 'целое'),
    ('eps_bg', '0.3', 'не меньше'),
    ('pml', '900', 'PML слишком толстый'),
    ('width', 'abc', 'корректные числовые'),
])
def test_scene_fields_reject_bad_values(field, value, message):
    with pytest.raises(ValueError, match=message):
        parse_scene_fields(dict(GOOD_SCENE, **{field: value}))


def test_large_grid_warning_threshold():
    assert large_grid_message(2000, 2000) is None
    assert large_grid_message(2001, 2001) is not None


def test_sim_params():
    assert parse_sim_params('1200', '4') == (1200, 4)
    for bad in [('0', '4'), ('10', '0'), ('1.5', '4'), ('x', '4')]:
        with pytest.raises(ValueError):
            parse_sim_params(*bad)


def test_summary_counts_frames_and_text():
    sc = example_scene()
    s = sim_summary(sc, 1200, 4)
    assert s['frames'] == 1200 // 4 + 1
    assert s['ppw'] > 10
    text = sim_summary_text(s)
    assert 'Будет сохранено кадров: 301' in text
    assert 'Ячеек на кратчайшую длину волны' in text


def test_summary_without_sources():
    sc = Scene(5, 5, 20, 10, 1.0)
    s = sim_summary(sc, 100, 1)
    assert s['ppw'] is None
    assert sim_summary_text(s).endswith('На сцене нет источников.')


def test_summary_warns_on_low_resolution():
    sc = example_scene()
    sc.resolution = 3.0
    text = sim_summary_text(sim_summary(sc, 100, 1))
    assert 'мало!' in text


def test_ppw_and_memory_messages():
    assert low_ppw_message(10) is None
    assert 'численной дисперсией' in low_ppw_message(3)
    assert memory_message(1e9) is None
    assert 'ГБ' in memory_message(2e9)


def test_object_info_for_lens_contains_focus():
    sc = example_scene()
    lens = next(o for o in sc.objects if o.type == 'lens')
    assert 'фокусное расстояние' in object_info(sc, lens)


def test_parse_props_plain_numbers():
    raw = {'x': ('float', '1,5'), 'y': ('float', '2'), 'freq': ('float', '300'),
           'angle': ('float', '0'), 'length': ('float', '4'), 'amp': ('float', '1')}
    new = parse_props('plane', raw)
    assert new['x'] == 1.5 and new['freq'] == 300.0


def test_parse_props_rejects_negative_frequency():
    raw = {'x': ('float', '1'), 'y': ('float', '2'), 'freq': ('float', '-1'),
           'angle': ('float', '0'), 'length': ('float', '4'), 'amp': ('float', '1')}
    with pytest.raises(ValueError, match='больше 0'):
        parse_props('plane', raw)


def test_parse_props_friendly_error_on_garbage():
    raw = {'x': ('float', 'abc'), 'y': ('float', '2'), 'freq': ('float', '300'),
           'angle': ('float', '0'), 'length': ('float', '4'), 'amp': ('float', '1')}
    with pytest.raises(ValueError, match='корректные числовые'):
        parse_props('plane', raw)


def test_polygon_moves_only_when_center_field_changed():
    poly = SceneObject('polygon', dict(n=1.5, kappa=0.0, disp=0.0,
                                       points=parse_points('0,0\n2,0\n1,2')))
    x0, y0 = poly.get('x'), poly.get('y')
    new = dict(n=1.5, kappa=0.0, disp=0.0, points=poly.params['points'], x=x0 + 1, y=y0)
    apply_params(poly, new, raw_x=fmt(x0), raw_y=fmt(y0))  # поле центра не меняли
    assert poly.get('x') == pytest.approx(x0)
    apply_params(poly, new, raw_x='9', raw_y=fmt(y0))  # поле центра изменили
    assert poly.get('x') == pytest.approx(x0 + 1)
