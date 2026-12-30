from datetime import timedelta
from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import check


@pytest.fixture
def left_i() -> pd.Series:
    """Left operand"""
    lo = pd.DataFrame({"a": [1, 2, 3]})["a"]
    return check(assert_type(lo, pd.Series), pd.Series, np.integer)


def test_mod_timedelta_scalar(left_i: pd.Series) -> None:
    """Test timedelta scalars % pd.Series[Any]"""
    # GH 2023
    s, a, d = timedelta(days=1), np.timedelta64(1, "D"), pd.Timedelta(days=1)

    check(assert_type(s % left_i, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(a % left_i, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(d % left_i, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
