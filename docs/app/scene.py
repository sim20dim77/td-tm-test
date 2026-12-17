"""
Модель сцены для 2D FDTD-моделирования (TM-мода: Ez, Hx, Hy).

Сцена — прямоугольник width x height (мкм), разбитый на ячейки с шагом
dx = 1 / resolution. Внешний слой толщиной `pml` ячеек — поглощающий PML.
На сцене размещаются области (круг, прямоугольник, линза, многоугольник),
заполненные средой с комплексным показателем преломления n + iκ, и источники.
"""
import copy
import json
import math

import numpy as np
from matplotlib.path import Path

C = 299.792458  # скорость света, мкм/пс

SOURCE_TYPES = {
    'plane': 'Плоская волна',
    'point': 'Сферическая волна (точечный источник)',
    'beam': 'Направленный (гауссов) пучок',
    'dipole': 'Излучающий диполь',
    'white': 'Случайный белый свет',
}
REGION_TYPES = {
    'circle': 'Круг',
    'rect': 'Прямоугольник',
    'lens': 'Двояковыпуклая линза',
    'concave_lens': 'Двояковогнутая линза',
    'polygon': 'Многоугольник (замкнутая ломаная)',
}
TYPE_NAMES = {**SOURCE_TYPES, **REGION_TYPES}
LINE_SOURCES = ('plane', 'white', 'beam')

_X = ('x', 'X центра, мкм', 'float')
_Y = ('y', 'Y центра, мкм', 'float')
_F = ('freq', 'Частота, ТГц', 'float')
_A = ('amp', 'Амплитуда', 'float')
_N = ('n', 'Действительная часть n', 'float')
_K = ('kappa', 'Коэффициент экстинкции κ', 'float')
_D = ('disp', 'Дисперсия D (0 — без, ~0.03 — стекло)', 'float')

# Описание редактируемых параметров: (ключ, подпись, тип)
PARAM_SPECS = {
    'plane': [_X, _Y, _F, ('angle', 'Направление распространения, °', 'float'),
              ('length', 'Ширина фронта, мкм', 'float'), _A],
    'point': [_X, _Y, _F, ('radius', 'Радиус излучателя, мкм (0 — точка)', 'float'), _A],
    'beam': [_X, _Y, _F, ('angle', 'Направление пучка, °', 'float'),
             ('waist', 'Полуширина пучка w0, мкм', 'float'),
             ('focus', 'Фокусное расстояние, мкм (0 — нет)', 'float'), _A],
    'dipole': [_X, _Y, _F, ('angle', 'Направление момента диполя, °', 'float'),
               ('length', 'Длина диполя, мкм', 'float'), _A],
    'white': [_X, _Y, ('fmin', 'Мин. частота, ТГц', 'float'),
              ('fmax', 'Макс. частота, ТГц', 'float'),
              ('angle', 'Направление распространения, °', 'float'),
              ('length', 'Ширина фронта, мкм', 'float'),
              ('nfreq', 'Число гармоник', 'int'),
              ('coherent', 'Пространственно когерентный', 'bool'),
              ('seed', 'Зерно генератора случайных чисел', 'int'), _A],
    'circle': [_N, _K, _D, _X, _Y, ('r', 'Радиус, мкм', 'float')],
    'rect': [_N, _K, _D, _X, _Y, ('w', 'Ширина, мкм', 'float'), ('h', 'Высота, мкм', 'float'),
             ('angle', 'Поворот, °', 'float')],
    'lens': [_N, _K, _D, _X, _Y, ('diameter', 'Апертура D, мкм', 'float'),
             ('thickness', 'Толщина в центре T, мкм', 'float'),
             ('angle', 'Направление оптической оси, °', 'float')],
    'concave_lens': [_N, _K, _D, _X, _Y, ('diameter', 'Апертура D, мкм', 'float'),
                     ('thickness', 'Толщина в центре T, мкм', 'float'),
                     ('sag', 'Глубина вогнутости одной стороны, мкм', 'float'),
                     ('angle', 'Направление оптической оси, °', 'float')],
    'polygon': [_N, _K, _D, _X, _Y, ('points', 'Вершины (x, y — по одной на строку)', 'points')],
}

# Подсказки к параметрам (показываются в обоих интерфейсах).
PARAM_HELP = {
    'x': 'Координата центра по горизонтали, мкм.',
    'y': 'Координата центра по вертикали, мкм.',
    'freq': 'Частота излучения, ТГц. Длина волны в вакууме = 299.8 / частота, мкм '
            '(300 ТГц ≈ 1 мкм).',
    'amp': 'Амплитуда источника: влияет на яркость картины, но не на её форму.',
    'length': 'Ширина фронта волны, мкм. Для диполя — расстояние между его зарядами.',
    'radius': 'Радиус излучающего диска, мкм. 0 — точечный источник.',
    'waist': 'Полуширина пучка w0, мкм. Чем меньше, тем сильнее пучок расходится.',
    'focus': 'Расстояние до фокуса, мкм. 0 — пучок не фокусируется.',
    'fmin': 'Нижняя граница частот белого света, ТГц (400 ТГц ≈ 750 нм).',
    'fmax': 'Верхняя граница частот белого света, ТГц (750 ТГц ≈ 400 нм).',
    'nfreq': 'Сколько гармоник берётся из диапазона. Больше — точнее спектр, но медленнее.',
    'coherent': 'Все точки фронта колеблются в фазе. Снимите галочку — случайные фазы '
                '(некогерентный свет).',
    'seed': 'Число для генератора случайных фаз. Одно и то же число — одна и та же картина.',
    'n': 'Показатель преломления: во сколько раз медленнее идёт свет в среде. '
         'Для стекла около 1.5, для воды около 1.33.',
    'kappa': 'Поглощение κ. 0 — среда прозрачна, больше 0 — свет затухает.',
    'disp': 'Дисперсия D: зависимость показателя от частоты. 0 — без дисперсии, '
            'около 0.03 — как у стекла.',
    'r': 'Радиус круга, мкм.',
    'w': 'Ширина прямоугольника, мкм.',
    'h': 'Высота прямоугольника, мкм.',
    'diameter': 'Апертура линзы (диаметр), мкм — её размер поперёк оптической оси.',
    'thickness': 'Толщина в центре, мкм. Должна быть меньше апертуры.',
    'sag': 'Глубина каждой вогнутости, мкм. Не больше половины апертуры.',
    'points': 'Вершины многоугольника: по одной паре «x, y» в строке. Нужно не меньше трёх.',
}
PARAM_HELP_BY_TYPE = {
    ('plane', 'angle'): 'Направление распространения волны, градусы: 0 — вправо, 90 — вверх.',
    ('white', 'angle'): 'Направление распространения волны, градусы: 0 — вправо, 90 — вверх.',
    ('beam', 'angle'): 'Направление, куда летит пучок, градусы: 0 — вправо, 90 — вверх.',
    ('dipole', 'angle'): 'Направление магнитного момента диполя, градусы. Вдоль этой оси '
                         'излучения нет.',
    ('lens', 'angle'): 'Направление оптической оси линзы, градусы (0 — горизонтальная ось).',
    ('concave_lens', 'angle'): 'Направление оптической оси линзы, градусы '
                               '(0 — горизонтальная ось).',
    ('rect', 'angle'): 'Поворот прямоугольника вокруг центра, градусы.',
}


def param_help(otype, key):
    """Текст подсказки для параметра объекта данного типа."""
    return PARAM_HELP_BY_TYPE.get((otype, key), PARAM_HELP.get(key, ''))


_POSITIVE = {'freq', 'fmin', 'fmax', 'r', 'w', 'h', 'diameter', 'thickness',
             'waist', 'length', 'nfreq', 'sag'}
_NONNEG = {'radius', 'focus'}
EPS_MIN = 0.55  # ниже нарушается условие устойчивости при числе Куранта 0.5


def validate_params(otype, p):
    """Проверяет параметры объекта; при ошибке бросает ValueError."""
    for key, label, _typ in PARAM_SPECS[otype]:
        v = p.get(key)
        if _typ == 'float' and not math.isfinite(v):
            raise ValueError(f'«{label}» должно быть конечным числом')
        if key in _POSITIVE and not v > 0:
            raise ValueError(f'«{label}» должно быть больше 0')
        if key in _NONNEG and v < 0:
            raise ValueError(f'«{label}» не может быть отрицательным')
    if otype in REGION_TYPES:
        n, kappa = p['n'], p['kappa']
        disp = p.get('disp', 0.0)
        if not (0 <= n <= 100 and 0 <= kappa <= 100 and (n > 0 or kappa > 0)):
            raise ValueError('n и κ должны лежать в диапазоне [0; 100] и не могут оба быть нулём')
        if not (0.0 <= disp <= 0.4):
            raise ValueError('Дисперсия D должна лежать в диапазоне [0; 0.4]')
    if otype == 'lens' and p['thickness'] > p['diameter']:
        raise ValueError('Толщина линзы не может превышать её апертуру')
    if otype == 'concave_lens' and p['sag'] > p['diameter'] / 2:
        raise ValueError('Глубина вогнутости не может превышать половину апертуры')
    if otype == 'white':
        if p['fmin'] >= p['fmax']:
            raise ValueError('Мин. частота должна быть меньше макс.')
        if p['nfreq'] > 500:
            raise ValueError('Слишком много гармоник (максимум 500)')
    if otype == 'polygon' and len(p['points']) < 3:
        raise ValueError('Многоугольник должен иметь не менее 3 вершин')



def parse_points(text):
    """Разбирает текст вида «x, y» (по строке или через «;») в список точек."""
    pts = []
    for chunk in text.replace(';', '\n').splitlines():
        chunk = chunk.strip()
        if not chunk:
            continue
        if any(ch.isspace() for ch in chunk):
            parts = chunk.replace(',', ' ').split() if chunk.count(',') == 1 and ', ' in chunk \
                else chunk.replace(',', '.').split()
        else:
            parts = chunk.split(',')
        if len(parts) != 2:
            raise ValueError(f'Не удалось разобрать вершину: «{chunk}»')
        pts.append([float(parts[0]), float(parts[1])])
    return pts


def format_points(pts):
    return '\n'.join(f'{x:.4g}, {y:.4g}' for x, y in pts)


class SceneObject:
    """Источник или область. Все параметры хранятся в словаре params."""

    def __init__(self, otype, params):
        self.type = otype
        self.params = copy.deepcopy(params)
        if otype in REGION_TYPES:
            if 'eps' in self.params:
                self.params.setdefault('n', math.sqrt(self.params.pop('eps')))
                self.params.setdefault('kappa', 0.0)
            self.params.setdefault('disp', 0.0)

    @property
    def refractive_index(self):
        return complex(self.params['n'], self.params['kappa'])

    @property
    def is_source(self):
        return self.type in SOURCE_TYPES

    def get(self, key):
        if self.type == 'polygon' and key in ('x', 'y'):
            c = np.mean(np.asarray(self.params['points'], float), axis=0)
            return float(c[0] if key == 'x' else c[1])
        return self.params.get(key)

    def position(self):
        return self.get('x'), self.get('y')

    def move(self, dx, dy):
        if self.type == 'polygon':
            self.params['points'] = [[x + dx, y + dy] for x, y in self.params['points']]
        else:
            self.params['x'] += dx
            self.params['y'] += dy

    def copy(self):
        return SceneObject(self.type, self.params)

    def label(self):
        name = TYPE_NAMES[self.type]
        p = self.params
        if self.type == 'white':
            return f'{name}, {p["fmin"]:g}–{p["fmax"]:g} ТГц'
        if self.is_source:
            return f'{name}, {p["freq"]:g} ТГц'
        return f'{name}, ñ = {p["n"]:g} + {p["kappa"]:g}i'

    def to_dict(self):
        return {'type': self.type, 'params': copy.deepcopy(self.params)}

    @classmethod
    def from_dict(cls, d):
        return cls(d['type'], d['params'])


# ---------------------------------------------------------------- геометрия
def _to_local(X, Y, x0, y0, angle_deg):
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    dx, dy = X - x0, Y - y0
    return dx * c + dy * s, -dx * s + dy * c


def _to_global(u, v, x0, y0, angle_deg):
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return x0 + u * c - v * s, y0 + u * s + v * c


def lens_geometry(diameter, thickness):
    """Возвращает (R, off): радиус кривизны поверхностей и смещение их центров."""
    s = thickness / 2
    R = (diameter ** 2 / 4 + s ** 2) / (2 * s)
    return R, R - s


def concave_half_width(v, p):
    """Полутолщина линзы на расстоянии v от оптической оси."""
    radius, _ = lens_geometry(p['diameter'], 2 * p['sag'])
    # Эквивалент R - sqrt(R² - v²), без вычитания близких величин.
    root = np.sqrt(np.maximum(0, (radius - np.abs(v)) * (radius + np.abs(v))))
    return p['thickness'] / 2 + v ** 2 / (radius + root)


def region_mask(obj, X, Y):
    """Булева маска точек (X, Y), попадающих в область."""
    p = obj.params
    t = obj.type
    if t == 'circle':
        return (X - p['x']) ** 2 + (Y - p['y']) ** 2 <= p['r'] ** 2
    if t == 'rect':
        u, v = _to_local(X, Y, p['x'], p['y'], p['angle'])
        return (np.abs(u) <= p['w'] / 2) & (np.abs(v) <= p['h'] / 2)
    if t == 'lens':
        u, v = _to_local(X, Y, p['x'], p['y'], p['angle'])
        R, off = lens_geometry(p['diameter'], p['thickness'])
        return ((u - off) ** 2 + v ** 2 <= R * R) & ((u + off) ** 2 + v ** 2 <= R * R)
    if t == 'concave_lens':
        u, v = _to_local(X, Y, p['x'], p['y'], p['angle'])
        h = p['diameter'] / 2
        return (np.abs(v) <= h) & (np.abs(u) <= concave_half_width(np.clip(v, -h, h), p))
    if t == 'polygon':
        path = Path(np.asarray(p['points'], float))
        pts = np.column_stack([np.ravel(X), np.ravel(Y)])
        return path.contains_points(pts).reshape(np.shape(X))
    raise ValueError(t)


def region_outline(obj, n=160):
    """Контур области — массив точек (M, 2)."""
    p = obj.params
    t = obj.type
    if t == 'circle':
        a = np.linspace(0, 2 * np.pi, n)
        return np.column_stack([p['x'] + p['r'] * np.cos(a), p['y'] + p['r'] * np.sin(a)])
    if t == 'rect':
        u = np.array([-1, 1, 1, -1]) * p['w'] / 2
        v = np.array([-1, -1, 1, 1]) * p['h'] / 2
        return np.column_stack(_to_global(u, v, p['x'], p['y'], p['angle']))
    if t == 'lens':
        R, off = lens_geometry(p['diameter'], p['thickness'])
        h = p['diameter'] / 2
        th = math.atan2(h, -off)  # левая поверхность (центр в +off)
        a1 = np.linspace(th, 2 * np.pi - th, n // 2)
        ph = math.atan2(h, off)  # правая поверхность (центр в -off)
        a2 = np.linspace(-ph, ph, n // 2)
        u = np.concatenate([off + R * np.cos(a1), -off + R * np.cos(a2)])
        v = np.concatenate([R * np.sin(a1), R * np.sin(a2)])
        return np.column_stack(_to_global(u, v, p['x'], p['y'], p['angle']))
    if t == 'concave_lens':
        h = p['diameter'] / 2
        v = np.linspace(-h, h, n // 2)
        half_width = concave_half_width(v, p)
        return np.column_stack(_to_global(np.r_[-half_width, half_width[::-1]],
                                          np.r_[v, v[::-1]], p['x'], p['y'], p['angle']))
    if t == 'polygon':
        return np.asarray(p['points'], float)
    raise ValueError(t)


def source_segment(obj):
    """Отрезок, изображающий линейный источник / диполь: ((x1, y1), (x2, y2))."""
    p = obj.params
    if 'angle' not in p:
        return None
    a = math.radians(p['angle'])
    if obj.type in ('plane', 'white'):
        half, tx, ty = p['length'] / 2, -math.sin(a), math.cos(a)
    elif obj.type == 'beam':
        half, tx, ty = 2.5 * p['waist'], -math.sin(a), math.cos(a)
    elif obj.type == 'dipole':
        half, tx, ty = p['length'] / 2, math.cos(a), math.sin(a)
    else:
        return None
    x, y = p['x'], p['y']
    return (x - half * tx, y - half * ty), (x + half * tx, y + half * ty)


def _dist_to_segment(x, y, a, b):
    ax_, ay = a
    bx, by = b
    dx, dy = bx - ax_, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax_) * dx + (y - ay) * dy) / L2))
    return math.hypot(x - ax_ - t * dx, y - ay - t * dy)


def hit_test(obj, x, y, tol):
    if obj.is_source:
        px, py = obj.position()
        if math.hypot(x - px, y - py) <= 1.5 * tol:
            return True
        seg = source_segment(obj)
        return seg is not None and _dist_to_segment(x, y, *seg) <= tol
    return bool(region_mask(obj, np.array([x]), np.array([y]))[0])


# -------------------------------------------------------------------- сцена
class Scene:
    def __init__(self, width=10.0, height=7.0, resolution=30.0, pml=20, eps_bg=1.0):
        self.width = float(width)
        self.height = float(height)
        self.resolution = float(resolution)  # ячеек на мкм
        self.pml = int(pml)                  # толщина PML в ячейках
        self.eps_bg = float(eps_bg)
        self.objects = []

    @property
    def dx(self):
        return 1.0 / self.resolution

    @property
    def pml_um(self):
        return self.pml * self.dx

    @property
    def sources(self):
        return [o for o in self.objects if o.is_source]

    @property
    def regions(self):
        return [o for o in self.objects if not o.is_source]

    def grid_shape(self):
        nx = int(round(self.width * self.resolution)) + 1
        ny = int(round(self.height * self.resolution)) + 1
        return nx, ny

    def rasterize_eps(self):
        """Карты ε и дисперсии D на сетке (nx, ny) со сглаживанием границ."""
        nx, ny = self.grid_shape()
        dx = self.dx
        ss = 3 if nx * ny <= 250_000 else (2 if nx * ny <= 1_000_000 else 1)
        off = (np.arange(ss) - (ss - 1) / 2) / ss * dx
        xs = (np.arange(nx)[:, None] * dx + off[None, :]).ravel()
        ys = (np.arange(ny)[:, None] * dx + off[None, :]).ravel()
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        eps = np.full(X.shape, self.eps_bg, dtype=np.complex64)
        disp = np.zeros(X.shape, dtype=np.float32)
        for obj in self.regions:
            msk = region_mask(obj, X, Y)
            eps[msk] = obj.refractive_index ** 2
            disp[msk] = obj.params.get('disp', 0.0)
        return (eps.reshape(nx, ss, ny, ss).mean(axis=(1, 3)),
                disp.reshape(nx, ss, ny, ss).mean(axis=(1, 3)))

    def default_params(self, otype):
        W, H = self.width, self.height
        cx, cy = W / 2, H / 2
        s = min(W, H)
        x_left = self.pml_um + 0.3
        return {
            'plane': dict(x=x_left, y=cy, freq=300.0, angle=0.0, length=2 * max(W, H), amp=1.0),
            'point': dict(x=cx, y=cy, freq=300.0, radius=0.0, amp=1.0),
            'beam': dict(x=x_left, y=cy, freq=300.0, angle=0.0, waist=round(0.12 * s, 3),
                         focus=0.0, amp=1.0),
            'dipole': dict(x=cx, y=cy, freq=300.0, angle=90.0,
                           length=round(max(0.1, 2 * self.dx), 4), amp=1.0),
            'white': dict(x=x_left, y=cy, fmin=400.0, fmax=750.0, angle=0.0,
                          length=2 * max(W, H), nfreq=24, coherent=True, seed=1, amp=1.0),
            'circle': dict(n=1.5, kappa=0.0, x=cx, y=cy, r=round(0.15 * s, 3), disp=0.0),
            'rect': dict(n=1.5, kappa=0.0, x=cx, y=cy, w=round(0.3 * s, 3), h=round(0.2 * s, 3), angle=0.0, disp=0.0),
            'lens': dict(n=1.5, kappa=0.0, x=cx, y=cy, diameter=round(0.5 * s, 3),
                         thickness=round(0.15 * s, 3), angle=0.0, disp=0.0),
            'concave_lens': dict(n=1.5, kappa=0.0, x=cx, y=cy, diameter=round(0.5 * s, 3),
                                 thickness=round(0.05 * s, 3), sag=round(0.06 * s, 3), angle=0.0, disp=0.0),
        }[otype]

    # ---- сохранение / загрузка
    def to_dict(self):
        return {'width': self.width, 'height': self.height, 'resolution': self.resolution,
                'pml': self.pml, 'eps_bg': self.eps_bg,
                'objects': [o.to_dict() for o in self.objects]}

    @classmethod
    def from_dict(cls, d):
        sc = cls(d['width'], d['height'], d['resolution'], d['pml'], d.get('eps_bg', 1.0))
        sc.objects = [SceneObject.from_dict(o) for o in d.get('objects', [])]
        return sc

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))


def example_scene():
    """Пример: плоская волна фокусируется стеклянной линзой."""
    sc = Scene(10.0, 7.0, 30.0, 20, 1.0)
    sc.objects.append(SceneObject('lens', dict(n=1.5, kappa=0.0, disp=0.0, x=4.0, y=3.5,
                                               diameter=4.0, thickness=1.2, angle=0.0)))
    sc.objects.append(SceneObject('plane', sc.default_params('plane')))
    return sc

