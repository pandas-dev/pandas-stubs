from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    assert_type,
)

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pandas.api.typing.aliases import IntervalClosedType  # noqa: F401

from tests import check
from tests._typing import np_1darray_bool


def test_from_breaks() -> None:
    check(
        assert_type(
            pd.IntervalIndex.from_breaks([0, 1, 2, 3], name="test"),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks([0, 1, 2, 3], closed="right", name=123),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_from_arrays() -> None:
    check(
        assert_type(
            pd.IntervalIndex.from_arrays([0, 1, 2], [1, 2, 3], name="test"),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_arrays(
                [0, 1, 2], [1, 2, 3], closed="right", name=123
            ),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_from_tuples() -> None:
    check(
        assert_type(
            pd.IntervalIndex.from_tuples([(0, 1), (1, 2), (2, 3)], name="test"),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples(
                [(0, 1), (1, 2), (2, 3)], closed="right", name=123
            ),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_to_tuples() -> None:
    ind = pd.IntervalIndex.from_tuples([(0, 1), (1, 2)]).to_tuples()
    check(assert_type(ind, pd.Index), pd.Index, tuple)


def test_subclass() -> None:
    assert issubclass(pd.IntervalIndex, pd.Index)

    def index(test: pd.Index) -> None: ...

    interval_index = pd.IntervalIndex.from_tuples([(0, 1), (1, 2)])
    index(interval_index)
    pd.DataFrame({"a": [1, 2]}, index=interval_index)


def test_is_overlapping() -> None:
    ind = pd.IntervalIndex.from_tuples([(0, 2), (1, 3), (4, 5)])
    check(assert_type(ind.is_overlapping, bool), bool)

    check(assert_type(ind.closed, "IntervalClosedType"), str)


def test_interval_index_masks() -> None:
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
    check(
        assert_type(ii.contains(pd.Series([1, 2, 3])), "pd.Series[bool]"),
        pd.Series,
        np.bool,
    )


def test_interval_index_set_closed() -> None:
    ii = pd.interval_range(0, 3)
    check(
        assert_type(ii.set_closed("both"), "pd.IntervalIndex[pd.Interval[int]]"),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_interval_index_is_non_overlapping_monotonic() -> None:
    ii = pd.interval_range(0, 3)
    check(assert_type(ii.is_non_overlapping_monotonic, bool), bool)
