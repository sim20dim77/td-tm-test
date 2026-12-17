"""Эталонные расчёты: одни и те же сцены использует desktop, веб-версия и тесты."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from scene import Scene, SceneObject, example_scene  # noqa: E402
from solver import FDTDSolver  # noqa: E402


def case_lens():
    return example_scene(), 400, 4


def case_mixed():
    sc = Scene(8.0, 6.0, 15.0, 10, 1.0)
    sc.objects.append(SceneObject('rect', dict(n=2.0, kappa=0.3, disp=0.0, x=4.0, y=3.0,
                                               w=2.0, h=1.5, angle=20.0)))
    sc.objects.append(SceneObject('circle', dict(n=1.6, kappa=0.0, disp=0.03, x=5.5, y=2.5,
                                                 r=0.8)))
    sc.objects.append(SceneObject('white', sc.default_params('white')))
    return sc, 300, 5


CASES = {'lens': case_lens, 'mixed': case_mixed}


def run_case(name):
    """Возвращает сводку расчёта: энергия кадров и итоговые суммы поля."""
    scene, steps, every = CASES[name]()
    solver = FDTDSolver(scene)
    energy = [float(np.sum(solver.ez.astype(np.float64) ** 2))]
    for _ in range(steps):
        solver.step()
        if solver.n % every == 0:
            energy.append(float(np.sum(solver.ez.astype(np.float64) ** 2)))
    ez = solver.ez.astype(np.float64)
    return {
        'energy': energy,
        'sum_ez': float(ez.sum()),
        'sum_abs_ez': float(np.abs(ez).sum()),
        'max_abs_ez': float(np.abs(ez).max()),
    }


if __name__ == '__main__':
    # python tests/cases.py — пересоздать tests/reference.json (делать только осознанно)
    import json
    import os

    out = {name: run_case(name) for name in CASES}
    path = os.path.join(os.path.dirname(__file__), 'reference.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('записано:', path)
