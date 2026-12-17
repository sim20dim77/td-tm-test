import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from examples import EXAMPLES, make_example  # noqa: E402
from logic import GUIDE_STEPS, parse_sim_params, sim_summary  # noqa: E402
from scene import PARAM_SPECS, param_help  # noqa: E402
from solver import FDTDSolver  # noqa: E402


@pytest.mark.parametrize('index', range(len(EXAMPLES)))
def test_example_runs(index):
    scene, desc = make_example(index)
    assert desc
    solver = FDTDSolver(scene)
    for _ in range(30):
        solver.step()
    assert solver.n == 30


def test_examples_have_unique_names():
    names = [name for name, _d, _m in EXAMPLES]
    assert len(names) == len(set(names))


def test_every_parameter_has_help():
    missing = []
    for otype, specs in PARAM_SPECS.items():
        for key, _label, _typ in specs:
            if not param_help(otype, key):
                missing.append((otype, key))
    assert missing == []


def test_guide_has_steps():
    assert len(GUIDE_STEPS) >= 4
    assert parse_sim_params('10', '2') == (10, 2)


def test_example_summary_is_available():
    scene, _ = make_example(0)
    assert sim_summary(scene, 100, 1)['frames'] == 101
