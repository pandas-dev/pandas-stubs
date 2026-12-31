import datetime as dt
from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.api.typing.aliases import IntervalClosedType
from pandas.core.arrays import BooleanArray

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)
from tests._typing import np_1darray_bool


def test_masks() -> None:
    """The element-wise members of IntervalIndex return one bool per interval."""
    ii = pd.interval_range(0, 3)

    check(assert_type(ii.is_empty, np_1darray_bool), np_1darray_bool)
    check(assert_type(ii.overlaps(pd.Interval(0, 1)), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii.contains(1), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(ii.contains(np.array([1, 2, 3])), np_1darray_bool), np_1darray_bool
    )
    check(
        assert_type(ii.contains(pd.Index([1, 2, 3])), np_1darray_bool), np_1darray_bool
    )
    check(assert_type(ii.contains([1, 2, 3]), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii.contains((0.5, 1.5, 2.5)), np_1darray_bool), np_1darray_bool)
    check_series(
        assert_type(ii.contains(pd.Series([1, 2, 3])), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool,
    )
    check(assert_type(ii.contains(pd.array([1, 2, 3])), BooleanArray), BooleanArray)
    check(
        assert_type(ii.contains(pd.array([0.5, 1.5, 2.5])), BooleanArray), BooleanArray
    )
    check(
        assert_type(ii.contains(pd.array([True, False, True])), BooleanArray),
        BooleanArray,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        # TypeError: unsupported operand type(s) for &
        ii.contains(pd.Series([1, 2, 3]).array)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        ii.contains("a")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        ii.contains(pd.Timestamp("2025-01-01"))  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_contains_float() -> None:
    ii = pd.interval_range(0.0, 3.0)
    check(assert_type(ii.contains(1), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii.contains(0.5), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii.contains([0.5, 1.5, 2.5]), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(ii.contains(np.array([0.5, 1.5, 2.5])), np_1darray_bool),
        np_1darray_bool,
    )
    check_series(
        assert_type(
            ii.contains(pd.Series([0.5, 1.5, 2.5])), "pd.Series[bool, DtypeObj]"
        ),
        np.dtypes.BoolDType,
        np.bool,
    )


def test_contains_datetimelike() -> None:
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
    ii_dt = pd.interval_range(pd.Timestamp("2025-01-01"), periods=2)
    check(assert_type(ii_dt.contains(dates[0]), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(ii_dt.contains(dates.to_list()), np_1darray_bool), np_1darray_bool
    )
    check(assert_type(ii_dt.contains(pd.NaT), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii_dt.contains(dates.array), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii_dt.contains(dates), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(ii_dt.contains(dt.datetime(2025, 1, 1)), np_1darray_bool),
        np_1darray_bool,
    )
    check(
        assert_type(ii_dt.contains(np.datetime64("2025-01-01")), np_1darray_bool),
        np_1darray_bool,
    )
    check_series(
        assert_type(ii_dt.contains(pd.Series(dates)), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        ii_dt.contains(1)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        ii_dt.contains("2025-01-01")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    deltas = pd.to_timedelta(["1 days", "2 days"])
    ii_td = pd.interval_range(pd.Timedelta(0), periods=2, freq="D")
    check(assert_type(ii_td.contains(deltas[0]), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii_td.contains(pd.NaT), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii_td.contains(deltas.array), np_1darray_bool), np_1darray_bool)
    check(assert_type(ii_td.contains(deltas), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(ii_td.contains(dt.timedelta(days=1)), np_1darray_bool),
        np_1darray_bool,
    )
    check(
        assert_type(ii_td.contains(np.timedelta64(1, "D")), np_1darray_bool),
        np_1darray_bool,
    )
    check_series(
        assert_type(ii_td.contains(pd.Series(deltas)), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        ii_td.contains(1)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        ii_td.contains(dates[0])  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_set_closed() -> None:
    ii = pd.interval_range(0, 3)
    check(
        assert_type(ii.set_closed("both"), "pd.IntervalIndex[pd.Interval[int]]"),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_is_non_overlapping_monotonic() -> None:
    ii = pd.interval_range(0, 3)
    check(assert_type(ii.is_non_overlapping_monotonic, bool), bool)


def test_closed() -> None:
    ii = pd.interval_range(0, 3)
    check(assert_type(ii.closed, IntervalClosedType), str)
    check(assert_type(ii.closed_left, bool), bool)
    check(assert_type(ii.closed_right, bool), bool)
    check(assert_type(ii.open_left, bool), bool)
    check(assert_type(ii.open_right, bool), bool)
