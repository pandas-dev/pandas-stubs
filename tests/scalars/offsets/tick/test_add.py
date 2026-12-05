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
    Hour,
    Micro,
    Milli,
    Minute,
    MonthEnd,
    Nano,
    Second,
    Tick,
)


@pytest.fixture
def left() -> Tick:
    """Left operand"""
    lo = Hour()
    return check(assert_type(lo, Hour), Hour)


def test_add_py_scalar(left: Tick) -> None:
    """Test Tick + Python native scalars"""
    datum = date(2026, 10, 2)
    s = datetime(2026, 10, 2)
    d = timedelta(hours=2)

    check(assert_type(left + datum, pd.Timestamp), pd.Timestamp)
    check(assert_type(datum + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + s, pd.Timestamp), pd.Timestamp)
    check(assert_type(s + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + d, pd.Timedelta), pd.Timedelta)
    check(assert_type(d + left, pd.Timedelta), pd.Timedelta)


def test_add_numpy_scalar(left: Tick) -> None:
    """Test Tick + numpy scalars"""
    s = np.datetime64("2026-10-02")
    d = np.timedelta64(2, "h")

    check(assert_type(left + s, pd.Timestamp), pd.Timestamp)
    check(assert_type(s + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + d, pd.Timedelta), pd.Timedelta)
    check(assert_type(d + left, pd.Timedelta), pd.Timedelta)


def test_add_pd_scalar(left: Tick) -> None:
    """Test Tick + pandas scalars"""
    s = pd.Timestamp("2026-10-02")
    d = pd.Timedelta("2h")
    me = MonthEnd()

    check(assert_type(left + s, pd.Timestamp), pd.Timestamp)
    check(assert_type(s + left, pd.Timestamp), pd.Timestamp)

    check(assert_type(left + pd.NaT, NaTType), NaTType)
    check(assert_type(pd.NaT + left, NaTType), NaTType)

    check(assert_type(left + d, pd.Timedelta), pd.Timedelta)
    check(assert_type(d + left, pd.Timedelta), pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        _l_me = left + me  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _me_l = me + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_add_tick_units() -> None:
    """Test Tick subclasses + Tick subclasses"""
    h = Hour(2)
    m = Minute(2)
    sec = Second(2)
    ms = Milli(2)
    us = Micro(2)
    ns = Nano(2)
    m30 = Minute(30)
    m60 = Minute(60)

    check(assert_type(h + h, Hour), Hour)
    check(assert_type(m + m, Minute), Minute)
    check(assert_type(sec + sec, Second), Second)
    check(assert_type(ms + ms, Milli), Milli)
    check(assert_type(us + us, Micro), Micro)
    check(assert_type(ns + ns, Nano), Nano)

    # At runtime these give `Minute(150)` and `Hour(3)`.
    check(assert_type(h + m30, Tick), Tick)
    check(assert_type(h + m60, Tick), Tick)


def test_add_py_sequence(left: Tick) -> None:
    """Test Tick + Python native sequences"""
    s = [datetime(2026, 10, 2)]
    d = [timedelta(hours=2)]

    if TYPE_CHECKING_INVALID_USAGE:
        _l_s = left + s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _s_l = s + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _l_d = left + d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _d_l = d + left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_add_numpy_array(left: Tick) -> None:
    """Test Tick + numpy arrays"""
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


def test_add_pd_index(left: Tick) -> None:
    """Test Tick + pandas Indexes"""
    s = pd.Index([pd.Timestamp("2026-10-02")])

    check(assert_type(left + s, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(assert_type(s + left, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)


def test_add_pd_series(left: Tick) -> None:
    """Test Tick + pandas Series"""
    s = pd.Series([pd.Timestamp("2026-10-02")])
    d = pd.Series([pd.Timedelta("2h")])

    check(assert_type(left + s, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(s + left, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)

    check(assert_type(left + d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
    check(assert_type(d + left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
