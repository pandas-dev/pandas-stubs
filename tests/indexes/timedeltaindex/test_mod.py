from datetime import timedelta
from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import check


@pytest.fixture
def left() -> pd.TimedeltaIndex:
    """Left operand"""
    lo = pd.Index([pd.Timedelta(seconds=s) for s in (1, 2, 3)])
    return check(assert_type(lo, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)


def test_mod_timedelta_scalar(left: pd.TimedeltaIndex) -> None:
    """Test timedelta scalars % pd.TimedeltaIndex"""
    # GH 2023
    s, a, d = timedelta(days=1), np.timedelta64(1, "D"), pd.Timedelta(days=1)

    check(assert_type(s % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(a % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(d % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)


def test_mod_timedelta_sequence(left: pd.TimedeltaIndex) -> None:
    """Test sequences of timedelta scalars % pd.TimedeltaIndex"""
    # GH 2023
    s = [timedelta(days=d) for d in (1, 2, 3)]
    a = [np.timedelta64(d, "D") for d in (1, 2, 3)]
    d = [pd.Timedelta(days=d) for d in (1, 2, 3)]

    check(assert_type(s % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(a % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(d % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
