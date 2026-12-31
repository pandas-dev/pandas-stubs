from datetime import timedelta
from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import check


@pytest.fixture
def left() -> "pd.Series[pd.Timedelta]":
    """Left operand"""
    lo = pd.Series([pd.Timedelta(seconds=s) for s in (1, 2, 3)])
    return check(assert_type(lo, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_mod_timedelta_scalar(left: "pd.Series[pd.Timedelta]") -> None:
    """Test timedelta scalars % pd.Series[pd.Timedelta]"""
    # GH 2023
    s, a, d = timedelta(days=1), np.timedelta64(1, "D"), pd.Timedelta(days=1)

    check(assert_type(s % left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(a % left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(d % left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_mod_timedelta_sequence(left: "pd.Series[pd.Timedelta]") -> None:
    """Test sequences of timedelta scalars % pd.Series[pd.Timedelta]"""
    # GH 2023
    s = [timedelta(days=d) for d in (1, 2, 3)]
    a = [np.timedelta64(d, "D") for d in (1, 2, 3)]
    d = [pd.Timedelta(days=d) for d in (1, 2, 3)]

    check(assert_type(s % left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(a % left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(d % left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
