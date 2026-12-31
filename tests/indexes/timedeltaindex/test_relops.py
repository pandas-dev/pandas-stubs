from typing import assert_type

import pandas as pd
import pytest

from tests import check
from tests._typing import np_1darray_bool


@pytest.fixture
def left() -> pd.TimedeltaIndex:
    """Left operand"""
    lo = pd.Index([pd.Timedelta(seconds=10)])
    return check(assert_type(lo, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)


def test_relops_pd_scalar(left: pd.TimedeltaIndex) -> None:
    """Test pd.TimedeltaIndex <comparison> pd.Timedelta"""
    # GH 2023
    td = pd.Timedelta(seconds=10)

    check(assert_type(left < td, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= td, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > td, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= td, np_1darray_bool), np_1darray_bool)

    check(assert_type(td < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(td <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(td > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(td >= left, np_1darray_bool), np_1darray_bool)
