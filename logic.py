"""Логика без интерфейса: проверки, сводки, разбор значений, результат расчёта.

Используется настольной версией (main.py) и веб-версией.
"""
import math

import numpy as np

from scene import (C, EPS_MIN, lens_geometry, parse_points, region_outline,
                   validate_params)

MAX_GRID_CELLS_WARN = 4_000_000   # выше — предупреждение о долгом расчёте
MIN_PPW = 6                       # ниже — расчёт сильно искажён численной дисперсией
RECOMMENDED_PPW = 10              # ниже — предупреждение в сводке
MAX_FRAME_BYTES_WARN = 1.5e9      # выше — предупреждение о памяти

HELP_TEXT = """Редактор сцены
• Щелчок по объекту — выбрать его; перетаскивание — переместить.
• Параметры выбранного объекта меняются на вкладке «Объекты»
  (Enter или кнопка «Применить»). Delete — удалить объект.
• Многоугольник: выберите его в списке областей и нажмите «Добавить»,
  затем щёлкайте по сцене, ставя вершины. Двойной щелчок, правая кнопка
  или Enter — завершить, Esc — отменить.
• Области, стоящие ниже в списке, перекрывают вышестоящие.
• Панель инструментов под сценой позволяет масштабировать вид
  (пока включены лупа/сдвиг, редактирование мышью отключено).

Единицы: длины — мкм, частоты — ТГц (λ[мкм] = 299.79 / f[ТГц]).
Шаг сетки dx = 1/разрешение, шаг по времени dt = dx / (2c).
Для точности нужно ≥ 10–15 ячеек на длину волны в самой плотной среде.

Расчёт: задайте число шагов и как часто сохранять кадры, нажмите
«Рассчитать». По окончании откроется окно анимации с перемоткой,
паузой, выбором режима отображения и экспортом в GIF."""


GUIDE_STEPS = [
    'Сцена. Задайте размер в микрометрах, разрешение и толщину PML на вкладке «Сцена». '
    'Больше разрешение — точнее картина, но расчёт медленнее.',
    'Источник. На вкладке «Сцена» выберите тип источника и нажмите «Добавить источник». '
    'Новый объект появится в центре сцены.',
    'Объекты. Перетащите объект мышью или задайте его координаты, частоту и материал '
    'на вкладке «Объекты». Стекло и линзы добавляются кнопкой «Добавить область».',
    'Расчёт. Откройте вкладку «Расчёт», задайте число шагов и нажмите «Рассчитать». '
    'В анимации пробел — пуск и пауза, стрелки — покадровая перемотка.',
    'Проверка. Если программа пишет «мало ячеек на длину волны», увеличьте разрешение сцены.',
]


def guide_text():
    return '\n\n'.join(f'{i}. {step}' for i, step in enumerate(GUIDE_STEPS, 1))


def fmt(v):
    return f'{v:.6g}'


def _number(raw):
    return float(str(raw).replace(',', '.'))


def parse_scene_fields(raw):
    """Разбирает поля сцены (строки) и проверяет их. Возвращает числа или ValueError."""
    try:
        v = {k: _number(s) for k, s in raw.items()}
    except ValueError:
        raise ValueError('Введите корректные числовые значения') from None
    if v['width'] <= 0 or v['height'] <= 0 or v['resolution'] <= 0:
        raise ValueError('Размеры и разрешение должны быть положительными')
    if v['pml'] < 0 or v['pml'] != int(v['pml']):
        raise ValueError('Толщина PML — целое неотрицательное число ячеек')
    if v['eps_bg'] < EPS_MIN:
        raise ValueError(f'ε фона должно быть не меньше {EPS_MIN}')
    nx = round(v['width'] * v['resolution']) + 1
    ny = round(v['height'] * v['resolution']) + 1
    if 2 * v['pml'] + 6 > min(nx, ny):
        raise ValueError('Слой PML слишком толстый для такого размера сцены')
    return v


def large_grid_message(nx, ny):
    """Текст предупреждения о большой сетке или None, если сетка обычная."""
    if nx * ny <= MAX_GRID_CELLS_WARN:
        return None
    return f'Сетка {nx} × {ny} очень велика, расчёт будет медленным. Продолжить?'


def parse_sim_params(steps_raw, every_raw):
    """Число шагов и шаг сохранения кадров — целые числа не меньше 1."""
    steps, every = int(steps_raw), int(every_raw)
    if steps < 1 or every < 1:
        raise ValueError
    return steps, every


def sim_summary(scene, steps, every):
    """Оценка расчёта до его запуска: кадры, память, время, длина волны в сетке."""
    nx, ny = scene.grid_shape()
    dt_fs = scene.dx / (2 * C) * 1000
    nfr = steps // every + 1
    fmax = 0.0
    for o in scene.sources:
        fmax = max(fmax, o.params['fmax'] if o.type == 'white' else o.params['freq'])
    ppw = None
    if fmax > 0:
        eps_max = max([scene.eps_bg] + [o.params['n'] ** 2 for o in scene.regions])
        ppw = C / fmax / math.sqrt(eps_max) / scene.dx
    return dict(frames=nfr, mem_mb=nfr * nx * ny * 4 / 2 ** 20, time_fs=steps * dt_fs,
                light_um=C * steps * dt_fs / 1000, diag_um=math.hypot(scene.width, scene.height),
                ppw=ppw)


def sim_summary_text(s):
    txt = (f'Будет сохранено кадров: {s["frames"]} (≈ {s["mem_mb"]:.0f} МБ).\n'
           f'Моделируемое время: {s["time_fs"]:.1f} фс — за это время свет в вакууме проходит '
           f'{s["light_um"]:.2f} мкм (диагональ сцены {s["diag_um"]:.2f} мкм).')
    if s['ppw'] is None:
        return txt + '\nНа сцене нет источников.'
    txt += f'\nЯчеек на кратчайшую длину волны в самой плотной среде: {s["ppw"]:.1f}'
    if s['ppw'] < RECOMMENDED_PPW:
        txt += ' — мало! Увеличьте разрешение (рекомендуется ≥ 10–15).'
    return txt


def low_ppw_message(ppw):
    if ppw >= MIN_PPW:
        return None
    return (f'На длину волны приходится лишь {ppw:.1f} ячеек — результат будет сильно '
            f'искажён численной дисперсией.\nВсё равно рассчитать?')


def memory_message(frame_bytes):
    if frame_bytes <= MAX_FRAME_BYTES_WARN:
        return None
    return (f'Для хранения кадров потребуется ≈ {frame_bytes / 2 ** 30:.1f} ГБ. '
            f'Продолжить? (Можно увеличить шаг сохранения.)')


def object_info(scene, obj):
    """Пояснение к выбранному объекту: длины волн, λ в ячейках, фокусное расстояние линзы."""
    sc = scene
    if obj.type == 'white':
        l1, l2 = C / obj.params['fmax'], C / obj.params['fmin']
        return (f'Диапазон длин волн в вакууме: {l1 * 1000:.0f}–{l2 * 1000:.0f} нм.\n'
                f'Ячеек на кратчайшую λ (в вакууме): {l1 / sc.dx:.1f}.')
    if obj.is_source:
        lam = C / obj.params['freq']
        return (f'λ в вакууме = {lam * 1000:.1f} нм ({lam / sc.dx:.1f} ячеек), '
                f'период T = {1000 / obj.params["freq"]:.3g} фс.')
    n = obj.params['n']
    txt = f'ñ = {n:.4g} + {obj.params["kappa"]:.4g}i.'
    if obj.type in ('lens', 'concave_lens') and obj.params['kappa'] == 0:
        convex = obj.type == 'lens'
        sag2 = obj.params['thickness'] if convex else 2 * obj.params['sag']
        R, _ = lens_geometry(obj.params['diameter'], sag2)
        nb = math.sqrt(sc.eps_bg)
        rel = n / nb - 1
        power = rel * ((2 if convex else -2) / R - rel * obj.params['thickness'] / (n / nb * R * R))
        if power:
            fl = 1 / power
            txt += (f'\nРадиус кривизны R = {R:.3g} мкм, фокусное расстояние '
                    f'(толстая линза) ≈ {fl:.3g} мкм.')
    return txt


def read_prop(typ, raw):
    """Значение поля свойств: raw — строка из поля ввода (для bool — уже bool)."""
    if typ == 'bool':
        return bool(raw)
    if typ == 'points':
        return parse_points(raw)
    if typ == 'int':
        return int(_number(raw))
    return _number(raw)


def parse_props(otype, raw):
    """raw: ключ → (тип, значение поля). Возвращает новые параметры или ValueError."""
    new = {}
    try:
        for key, (typ, value) in raw.items():
            new[key] = read_prop(typ, value)
        validate_params(otype, new)
    except ValueError as e:
        msg = str(e)
        if 'could not convert' in msg or 'invalid literal' in msg:
            msg = 'Введите корректные числовые значения'
        raise ValueError(msg) from None
    return new


def apply_params(obj, new, raw_x=None, raw_y=None):
    """Применяет новые параметры к объекту. Для многоугольника центр задаётся полями x, y."""
    if obj.type == 'polygon':
        old_x, old_y = obj.get('x'), obj.get('y')
        dx = new['x'] - old_x if raw_x != fmt(old_x) else 0.0
        dy = new['y'] - old_y if raw_y != fmt(old_y) else 0.0
        obj.params.update(n=new['n'], kappa=new['kappa'], disp=new['disp'])
        obj.params['points'] = new['points']
        obj.move(dx, dy)
    else:
        obj.params.update(new)


def make_result(scene, solver, frames, frame_steps, every):
    """Результат расчёта для окна анимации."""
    dx = solver.dx
    period_steps = (1.0 / solver.f_ref) / solver.dt
    return dict(
        frames=frames,
        steps=np.array(frame_steps),
        dt_fs=solver.dt * 1000,
        extent=(-0.5 * dx, (solver.nx - 0.5) * dx, -0.5 * dx, (solver.ny - 0.5) * dx),
        outlines=[region_outline(o) for o in scene.regions],
        sources=[o.position() for o in scene.sources],
        scene_size=(scene.width, scene.height),
        pml_um=scene.pml_um,
        avg_window=max(1, int(round(period_steps / every))),
    )


