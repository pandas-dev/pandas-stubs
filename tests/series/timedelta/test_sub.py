from datetime import (
    datetime,
    timedelta,
)
from typing import (
    Never,
    assert_type,
)

import numpy as np
import pandas as pd
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)
from tests._typing import (
    np_ndarray_dt,
    np_ndarray_td,
)


@pytest.fixture
def left() -> "pd.Series[pd.Timedelta]":
    """Left operand"""
    lo = pd.Series([pd.Timedelta(1, "s")])
    return check(assert_type(lo, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_sub_py_scalar(left: "pd.Series[pd.Timedelta]") -> None:
    """Test pd.Series[pd.Timedelta] - Python native scalars"""
    s = datetime(2025, 8, 20)
    d = timedelta(seconds=1)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left - s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left - d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(s - left, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(d - left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        left.sub(s)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check(assert_type(left.sub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left.rsub(s), "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(left.rsub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_sub_numpy_scalar(left: "pd.Series[pd.Timedelta]") -> None:
    """Test pd.Series[pd.Timedelta] - numpy scalars"""
    s = np.datetime64("2025-08-20")
    d = np.timedelta64(1, "s")

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left - s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left - d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(s - left, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(d - left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        left.sub(s)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check(assert_type(left.sub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left.rsub(s), "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(left.rsub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_sub_pd_scalar(left: "pd.Series[pd.Timedelta]") -> None:
    """Test pd.Series[pd.Timedelta] - pandas scalars"""
    s = pd.Timestamp("2025-08-20")
    d = pd.Timedelta(seconds=1)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left - s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left - d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(s - left, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(d - left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        left.sub(s)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check(assert_type(left.sub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left.rsub(s), "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(left.rsub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_sub_py_sequence(left: "pd.Series[pd.Timedelta]") -> None:
    """Test pd.Series[pd.Timedelta] - Python native sequences"""
    s = [datetime(2025, 8, 20)]
    d = [timedelta(seconds=1)]

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left - s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        # Series[Timedelta] - Sequence[timedelta] should work, see pandas-dev/pandas#62353
        _a = left - d  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _1 = s - left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _b = d - left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

    if TYPE_CHECKING_INVALID_USAGE:
        left.sub(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check(assert_type(left.sub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left.rsub(s), "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(left.rsub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_sub_numpy_array(left: "pd.Series[pd.Timedelta]") -> None:
    """Test pd.Series[pd.Timedelta] - numpy arrays"""
    s = np.array([np.datetime64("2025-08-20")], np.datetime64)
    d = np.array([np.timedelta64(1, "s")], np.timedelta64)

    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(left - s, Never)
    check(assert_type(left - d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rsub__` cannot override. At runtime, they return
    # `Series`.
    check(assert_type(s - left, np_ndarray_dt), pd.Series, pd.Timestamp)
    check(assert_type(d - left, np_ndarray_td), pd.Series, pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        left.sub(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
    check(assert_type(left.sub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left.rsub(s), "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(left.rsub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_sub_pd_index(left: "pd.Series[pd.Timedelta]") -> None:
    """Test pd.Series[pd.Timedelta] - pandas Indexes"""
    s = pd.Index([pd.Timestamp("2025-08-20")])
    d = pd.Index([pd.Timedelta(seconds=1)])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left - s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left - d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(s - left, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(d - left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        left.sub(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check(assert_type(left.sub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left.rsub(s), "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(left.rsub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)


def test_sub_pd_series(left: "pd.Series[pd.Timedelta]") -> None:
    """Test pd.Series[pd.Timedelta] - pandas Series"""
    s = pd.Series([pd.Timestamp("2025-08-20")])
    d = pd.Series([pd.Timedelta(seconds=1)])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left - s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
    check(assert_type(left - d, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(s - left, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(d - left, "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    if TYPE_CHECKING_INVALID_USAGE:
        left.sub(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check(assert_type(left.sub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)

    check(assert_type(left.rsub(s), "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(left.rsub(d), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta)
