import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

from cases import CASES, run_case  # noqa: E402

REF_PATH = os.path.join(os.path.dirname(__file__), 'reference.json')
with open(REF_PATH, encoding='utf-8') as f:
    REFERENCE = json.load(f)


@pytest.mark.parametrize('name', sorted(CASES))
def test_solver_matches_reference(name):
    got = run_case(name)
    ref = REFERENCE[name]
    assert len(got['energy']) == len(ref['energy'])
    np.testing.assert_allclose(got['energy'], ref['energy'], rtol=1e-5, atol=1e-9)
    for key in ('sum_ez', 'sum_abs_ez', 'max_abs_ez'):
        assert got[key] == pytest.approx(ref[key], rel=1e-5, abs=1e-9), key
