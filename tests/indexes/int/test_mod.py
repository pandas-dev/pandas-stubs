from datetime import timedelta
from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import check


@pytest.fixture
def left() -> "pd.Index[int]":
    """Left operand"""
    lo = pd.Index([1, 2, 3])
    return check(assert_type(lo, "pd.Index[int]"), pd.Index, np.integer)


def test_mod_timedelta_scalar(left: "pd.Index[int]") -> None:
    """Test timedelta scalars % pd.Index[int]"""
    # GH 2023
    s, a, d = timedelta(days=1), np.timedelta64(1, "D"), pd.Timedelta(days=1)

    check(assert_type(s % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(a % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(d % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)


def test_mod_timedelta_sequence(left: "pd.Index[int]") -> None:
    """Test sequences of timedelta scalars % pd.Index[int]"""
    # GH 2023
    s = [timedelta(days=d) for d in (1, 2, 3)]
    a = [np.timedelta64(d, "D") for d in (1, 2, 3)]
    d = [pd.Timedelta(days=d) for d in (1, 2, 3)]

    check(assert_type(s % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(a % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(d % left, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)


def test_mod_int(left: "pd.Index[int]") -> None:
    """Test integers % pd.Index[int]"""
    i, n = 7, np.int64(7)
    s, a = [7, 8, 9], np.array([7, 8, 9], np.int64)

    check(assert_type(i % left, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(n % left, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(s % left, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(left.__rmod__(a), "pd.Index[int]"), pd.Index, np.integer)
