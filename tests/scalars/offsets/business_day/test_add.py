from datetime import (
    date,
    datetime,
    timedelta,
)
from typing import (
    Never,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing import NaTType
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)

from pandas.tseries.offsets import (
    BusinessDay,
    CustomBusinessDay,
    Day,
    Hour,
    MonthEnd,
)


@pytest.fixture
def left() -> BusinessDay:
    """Left operand"""
    lo = BusinessDay()
    return check(assert_type(lo, BusinessDay), BusinessDay)


def test_add_py_scalar(left: BusinessDay) -> None:
    """Test BusinessDay + Python native scalars"""
    datum = date(2026, 10, 2)
    s = datetime(2026, 10, 2)
    d = timedelta(hours=2)

    check(assert_type(left + datum, pd.Timestamp), pd.Timestamp)
    check(assert_type(datum + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + s, pd.Timestamp), pd.Timestamp)
    check(assert_type(s + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + d, BusinessDay), BusinessDay)
    check(assert_type(d + left, BusinessDay), BusinessDay)


def test_add_numpy_scalar(left: BusinessDay) -> None:
    """Test BusinessDay + numpy scalars"""
    s = np.datetime64("2026-10-02")
    d = np.timedelta64(2, "h")

    check(assert_type(left + s, pd.Timestamp), pd.Timestamp)
    check(assert_type(s + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + d, BusinessDay), BusinessDay)
    check(assert_type(d + left, BusinessDay), BusinessDay)


def test_add_pd_scalar(left: BusinessDay) -> None:
    """Test BusinessDay + pandas scalars"""
    s = pd.Timestamp("2026-10-02")
    d = pd.Timedelta("2h")
    day = Day()
    h = Hour()
    cbd = CustomBusinessDay()
    me = MonthEnd()

    check(assert_type(left + s, pd.Timestamp), pd.Timestamp)
    check(assert_type(s + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + pd.NaT, NaTType), NaTType)
    check(assert_type(pd.NaT + left, NaTType), NaTType)

    check(assert_type(left + d, BusinessDay), BusinessDay)
    check(assert_type(d + left, BusinessDay), BusinessDay)

    check(assert_type(left + h, BusinessDay), BusinessDay)
    check(assert_type(h + left, BusinessDay), BusinessDay)

    # pandas drops the custom calendar and returns a plain `BusinessDay`, which
    # `check` cannot tell from a `CustomBusinessDay`.
    result = check(assert_type(cbd + day, BusinessDay), BusinessDay)
    assert type(result) is BusinessDay

    if TYPE_CHECKING_INVALID_USAGE:
        _l_l = left + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _l_me = left + me  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _me_l = me + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_add_py_sequence(left: BusinessDay) -> None:
    """Test BusinessDay + Python native sequences"""
    s = [datetime(2026, 10, 2)]
    d = [timedelta(hours=2)]

    if TYPE_CHECKING_INVALID_USAGE:
        _l_s = left + s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _s_l = s + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _l_d = left + d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _d_l = d + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_add_numpy_array(left: BusinessDay) -> None:
    """Test BusinessDay + numpy arrays"""
    s = np.array([np.datetime64("2026-10-02")], np.datetime64)
    d = np.array([np.timedelta64(2, "h")], np.timedelta64)
    o = np.array([datetime(2026, 10, 2)], np.object_)

    if TYPE_CHECKING_INVALID_USAGE:
        # zuban takes the `Never` overload when no overload matches an ndarray, so
        # each negative gets its own function, like the `Never` asserts below.
        def _l_s() -> None:  # pyright: ignore[reportUnusedFunction]
            _ = left + s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        def _s_l() -> None:  # pyright: ignore[reportUnusedFunction]
            _ = s + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        def _l_d() -> None:  # pyright: ignore[reportUnusedFunction]
            _ = left + d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        def _d_l() -> None:  # pyright: ignore[reportUnusedFunction]
            _ = d + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        def _l_o() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(left + o, Never)

        # numpy's `__add__` wins `o + left` statically, so the reflected overload is
        # checked directly, in its own function since `Never` ends reachability.
        def _o_l() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(left.__radd__(o), Never)


def test_add_pd_index(left: BusinessDay) -> None:
    """Test BusinessDay + pandas Indexes"""
    s = pd.Index([pd.Timestamp("2026-10-02")])
    d = pd.Index([pd.Timedelta("2h")])

    check(assert_type(left + s, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(assert_type(s + left, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)

    if TYPE_CHECKING_INVALID_USAGE:
        _l_d = left + d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _d_l = d + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_add_pd_series(left: BusinessDay) -> None:
    """Test BusinessDay + pandas Series"""
    s = pd.Series([pd.Timestamp("2026-10-02")])

    check(assert_type(left + s, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(s + left, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
