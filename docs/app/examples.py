"""Готовые сцены для быстрого знакомства. Общий код для настольной и веб-версии."""
from scene import Scene, SceneObject, example_scene


def _lens():
    return example_scene()


def _white_glass():
    sc = Scene(10.0, 7.0, 30.0, 20, 1.0)
    sc.objects.append(SceneObject('rect', dict(n=1.5, kappa=0.0, disp=0.03, x=5.5, y=3.5,
                                               w=3.0, h=2.5, angle=0.0)))
    sc.objects.append(SceneObject('white', sc.default_params('white')))
    return sc


def _dipole():
    sc = Scene(8.0, 6.0, 30.0, 20, 1.0)
    sc.objects.append(SceneObject('dipole', sc.default_params('dipole')))
    return sc


def _absorbing():
    sc = Scene(10.0, 7.0, 30.0, 20, 1.0)
    sc.objects.append(SceneObject('rect', dict(n=1.5, kappa=0.3, disp=0.0, x=5.5, y=3.5,
                                               w=3.0, h=2.5, angle=0.0)))
    sc.objects.append(SceneObject('plane', sc.default_params('plane')))
    return sc


EXAMPLES = [
    ('Фокусировка линзой',
     'Плоская волна проходит через стеклянную линзу и собирается в фокус.', _lens),
    ('Белый свет через стекло',
     'Случайный белый свет падает на стеклянный прямоугольник. Стекло обладает дисперсией, '
     'поэтому разные цвета по-разному преломляются.', _white_glass),
    ('Излучающий диполь',
     'Магнитный диполь в центре сцены. Диаграмма направленности — «восьмёрка».', _dipole),
    ('Поглощающая среда',
     'Плоская волна проходит через поглощающий прямоугольник (κ = 0.3): волна за ним слабеет.',
     _absorbing),
]


def example_names():
    return [name for name, _desc, _make in EXAMPLES]


def make_example(index):
    """Возвращает (сцена, описание) для примера с номером index."""
    _name, desc, make = EXAMPLES[index]
    return make(), desc
