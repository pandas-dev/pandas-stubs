"""Test module for methods in pandas.core.arrays.interval."""

from typing import assert_type

import numpy as np
import pandas as pd
from pandas import (
    Index,
    Interval,
    Series,
)
from pandas.api.typing.aliases import (
    IntervalClosedType,
)
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.core.arrays import (
    BooleanArray,
    IntervalArray,
)

from pandas.core.dtypes.dtypes import IntervalDtype

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)
from tests._typing import (
    np_1darray_bool,
    np_1darray_object,
)


def test_construction_sequence() -> None:
    itv = pd.Interval(0, 1)
    check(assert_type(pd.array([itv]), IntervalArray), IntervalArray)
    check(assert_type(pd.array([itv, None]), IntervalArray), IntervalArray)


def test_construction_array_like() -> None:
    itv = pd.Interval(0, 1)
    check(assert_type(pd.array(pd.array([itv])), IntervalArray), IntervalArray)
    check(assert_type(pd.array(pd.Index([itv])), IntervalArray), IntervalArray)
    check(assert_type(pd.array(pd.Series([itv])), IntervalArray), IntervalArray)


def test_construction_dtype() -> None:
    check(assert_type(pd.array([], IntervalDtype()), IntervalArray), IntervalArray)


def test_constructor() -> None:
    """Test constructor method for IntervalArray."""
    intervals = [Interval(0, 1), Interval(1, 2), Interval(2, 3)]
    arr = IntervalArray(intervals)
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray(intervals, closed="right")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray(intervals, closed="left")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray(intervals, closed="both")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray(intervals, closed="neither")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray(intervals, copy=True)
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray(intervals, verify_integrity=True)
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray(intervals, verify_integrity=False)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_constructor_from_index() -> None:
    """Test constructor method for IntervalArray from Index."""
    idx = pd.IntervalIndex.from_breaks([0, 1, 2, 3])
    arr = IntervalArray(idx)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_constructor_from_series() -> None:
    """Test constructor method for IntervalArray from Series."""
    intervals = [Interval(0, 1), Interval(1, 2), Interval(2, 3)]
    series = Series(intervals)
    arr = IntervalArray(series)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_breaks() -> None:
    """Test from_breaks class method for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_breaks([0, 1, 2, 3], closed="right")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_breaks([0, 1, 2, 3], closed="left")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_breaks([0, 1, 2, 3], copy=True)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_breaks_ndarray() -> None:
    """Test from_breaks class method for IntervalArray with ndarray."""
    breaks = np.array([0, 1, 2, 3])
    arr = IntervalArray.from_breaks(breaks)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_breaks_index() -> None:
    """Test from_breaks class method for IntervalArray with Index."""
    breaks = Index([0, 1, 2, 3])
    arr = IntervalArray.from_breaks(breaks)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_breaks_series() -> None:
    """Test from_breaks class method for IntervalArray with Series."""
    breaks = Series([0, 1, 2, 3])
    arr = IntervalArray.from_breaks(breaks)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_arrays() -> None:
    """Test from_arrays class method for IntervalArray."""
    arr = IntervalArray.from_arrays([0, 1, 2], [1, 2, 3])
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_arrays([0, 1, 2], [1, 2, 3], closed="right")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_arrays([0, 1, 2], [1, 2, 3], closed="left")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_arrays([0, 1, 2], [1, 2, 3], copy=True)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_arrays_ndarray() -> None:
    """Test from_arrays class method for IntervalArray with ndarray."""
    left = np.array([0, 1, 2])
    right = np.array([1, 2, 3])
    arr = IntervalArray.from_arrays(left, right)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_arrays_index() -> None:
    """Test from_arrays class method for IntervalArray with Index."""
    left = Index([0, 1, 2])
    right = Index([1, 2, 3])
    arr = IntervalArray.from_arrays(left, right)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_arrays_index_ndarray() -> None:
    """Test from_arrays class method for IntervalArray with Sequence/ndarray."""
    left = [0, 1, 2]
    right = np.array([1, 2, 3])
    arr = IntervalArray.from_arrays(left, right)
    check(assert_type(arr, IntervalArray), IntervalArray)

    left_arr = np.array([0, 1, 2])
    right_list = [1, 2, 3]
    arr = IntervalArray.from_arrays(left_arr, right_list)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_arrays_series() -> None:
    """Test from_arrays class method for IntervalArray with Series."""
    left = Series([0, 1, 2])
    right = Series([1, 2, 3])
    arr = IntervalArray.from_arrays(left, right)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_from_tuples() -> None:
    """Test from_tuples class method for IntervalArray."""
    arr = IntervalArray.from_tuples([(0, 1), (1, 2), (2, 3)])
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_tuples([(0, 1), (1, 2), (2, 3)], closed="right")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_tuples([(0, 1), (1, 2), (2, 3)], closed="left")
    check(assert_type(arr, IntervalArray), IntervalArray)

    arr = IntervalArray.from_tuples([(0, 1), (1, 2), (2, 3)], copy=True)
    check(assert_type(arr, IntervalArray), IntervalArray)


def test_array() -> None:
    """Test __array__ method for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    result = arr.__array__()
    check(assert_type(result, np_1darray_object), np_1darray_object)


def test_getitem_scalar() -> None:
    """Test __getitem__ with scalar indexer for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    result = arr[0]
    check(assert_type(result, "Interval | float"), Interval)

    ia_with_na = IntervalArray(pd.Index([Interval(0, 1), None]))
    check(assert_type(ia_with_na[1], "Interval | float"), float)


def test_getitem_sequence() -> None:
    """Test __getitem__ with sequence indexer for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    result = arr[[0, 1]]
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr[np.array([0, 1])]
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr[0:2]
    check(assert_type(result, IntervalArray), IntervalArray)


def test_eq_ne() -> None:
    """Test __eq__ and __ne__ methods for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    other = Interval(0, 1)

    eq_result = arr == other
    check(assert_type(eq_result, np_1darray_bool), np_1darray_bool)

    ne_result = arr != other
    check(assert_type(ne_result, np_1darray_bool), np_1darray_bool)


def test_properties() -> None:
    """Test properties for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])

    check(assert_type(arr.dtype, IntervalDtype), IntervalDtype)
    check(assert_type(arr.nbytes, int), int)
    check(assert_type(arr.size, int), int)


def test_left_right() -> None:
    """Test left and right properties for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])

    check(assert_type(arr.left, Index), Index)
    check(assert_type(arr.right, Index), Index)


def test_closed() -> None:
    """Test closed property for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    check(assert_type(arr.closed, IntervalClosedType), str)


def test_set_closed() -> None:
    """Test set_closed method for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])

    result = arr.set_closed("left")
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr.set_closed("right")
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr.set_closed("both")
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr.set_closed("neither")
    check(assert_type(result, IntervalArray), IntervalArray)


def test_length() -> None:
    """Test length property for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    check(assert_type(arr.length, Index), Index)


def test_mid() -> None:
    """Test mid property for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    check(assert_type(arr.mid, Index), Index)


def test_is_non_overlapping_monotonic() -> None:
    """Test is_non_overlapping_monotonic property for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    check(assert_type(arr.is_non_overlapping_monotonic, bool), bool)


def test_shift() -> None:
    """Test shift method for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    result = arr.shift()
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr.shift(periods=2)
    check(assert_type(result, IntervalArray), IntervalArray)


def test_take() -> None:
    """Test take method for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    result = arr.take([0, 1])
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr.take(np.array([0, 1]))
    check(assert_type(result, IntervalArray), IntervalArray)

    result = arr.take([0, 1], allow_fill=False)
    check(assert_type(result, IntervalArray), IntervalArray)


def test_to_tuples() -> None:
    """Test to_tuples method for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    result = arr.to_tuples()
    check(assert_type(result, np_1darray_object), np_1darray_object)

    result = arr.to_tuples(na_tuple=True)
    check(assert_type(result, np_1darray_object), np_1darray_object)

    result = arr.to_tuples(na_tuple=False)
    check(assert_type(result, np_1darray_object), np_1darray_object)


def test_contains_scalar() -> None:
    """Test contains method with scalar for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    result = arr.contains(0.5)
    check(assert_type(result, np_1darray_bool), np_1darray_bool)


def test_contains_sequence() -> None:
    """Test contains method with list and tuple for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    check(assert_type(arr.contains([1, 2, 3]), np_1darray_bool), np_1darray_bool)
    check(assert_type(arr.contains((0.5, 1.5, 2.5)), np_1darray_bool), np_1darray_bool)


def test_contains_extension_array() -> None:
    """Test contains method with extension arrays for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    check(assert_type(arr.contains(pd.array([1, 2, 3])), BooleanArray), BooleanArray)
    check(
        assert_type(arr.contains(pd.array([0.5, 1.5, 2.5])), BooleanArray), BooleanArray
    )
    check(
        assert_type(arr.contains(pd.array([True, False, True])), BooleanArray),
        BooleanArray,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        # TypeError: unsupported operand type(s) for &
        arr.contains(pd.Series([1, 2, 3]).array)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        arr.contains("a")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_contains_datetimelike() -> None:
    """Test contains method with datetime-like values for IntervalArray."""
    dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
    arr_dt = IntervalArray.from_breaks(dates)
    check(assert_type(arr_dt.contains(dates[0]), np_1darray_bool), np_1darray_bool)
    check(assert_type(arr_dt.contains(pd.NaT), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(arr_dt.contains(dates[:2].to_list()), np_1darray_bool),
        np_1darray_bool,
    )
    check(
        assert_type(arr_dt.contains(dates[:2].array), np_1darray_bool), np_1darray_bool
    )

    deltas = pd.to_timedelta(["1 days", "2 days", "3 days"])
    arr_td = IntervalArray.from_breaks(deltas)
    check(assert_type(arr_td.contains(deltas[0]), np_1darray_bool), np_1darray_bool)
    check(assert_type(arr_td.contains(pd.NaT), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(arr_td.contains(deltas[:2].array), np_1darray_bool), np_1darray_bool
    )


def test_contains_index() -> None:
    """Test contains method with Index for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    idx = Index([0.5, 1.5, 2.5])
    result = arr.contains(idx)
    check(assert_type(result, np_1darray_bool), np_1darray_bool)


def test_contains_ndarray() -> None:
    """Test contains method with ndarray for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    values = np.array([0.5, 1.5, 2.5])
    result = arr.contains(values)
    check(assert_type(result, np_1darray_bool), np_1darray_bool)


def test_contains_series() -> None:
    """Test contains method with Series for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    series = Series([0.5, 1.5, 2.5])
    result = arr.contains(series)
    check_series(
        assert_type(result, "Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool_
    )


def test_overlaps() -> None:
    """Test overlaps method for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])
    other = Interval(0.5, 1.5)
    result = arr.overlaps(other)
    check(assert_type(result, np_1darray_bool), np_1darray_bool)


def test_interval_mixin_properties() -> None:
    """Test IntervalMixin properties for IntervalArray."""
    arr = IntervalArray.from_breaks([0, 1, 2, 3])

    check(assert_type(arr.closed_left, bool), bool)
    check(assert_type(arr.closed_right, bool), bool)
    check(assert_type(arr.open_left, bool), bool)
    check(assert_type(arr.open_right, bool), bool)
    check(assert_type(arr.is_empty, np_1darray_bool), np_1darray_bool)


def test_item() -> None:
    itv = pd.Interval(0, 1)
    check(assert_type(pd.array([itv]).item(), Interval | float), Interval)
    check(assert_type(pd.array([itv]).item(0), Interval | float), Interval)
    check(assert_type(pd.array([itv, None])[1:].item(), Interval | float), float)
