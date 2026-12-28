from __future__ import annotations

from collections import (
    UserList,
    deque,
)
from collections.abc import (
    Hashable,
    Sequence,
)
import datetime as dt
import re
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Never,
    assert_type,
    cast,
)

import numpy as np
import pandas as pd
from pandas.core.arrays.base import ExtensionArray
from pandas.core.arrays.categorical import Categorical
from pandas.core.arrays.datetimes import DatetimeArray
from pandas.core.arrays.interval import IntervalArray
from pandas.core.arrays.timedeltas import TimedeltaArray
from pandas.core.indexes.base import Index
from pandas.core.indexes.category import CategoricalIndex
from pandas.core.indexes.datetimes import DatetimeIndex
from pandas.core.indexes.frozen import FrozenList
import pytest

from pandas._libs.tslibs.offsets import BaseOffset
from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    pytest_warns_bounded,
)
from tests._typing import (
    np_1darray,
    np_1darray_bool,
    np_1darray_intp,
    np_2darray,
    np_ndarray,
    np_ndarray_dt,
)

if TYPE_CHECKING:
    from pandas.api.typing.aliases import (  # noqa: F401
        Dtype,
        Scalar,
    )


def test_index_unique() -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4]}, index=pd.Index([1, 2, 3, 2]))
    ind = df.index
    check(assert_type(ind, pd.Index), pd.Index)
    i2 = ind.unique()
    check(assert_type(i2, pd.Index), pd.Index)


def test_index_duplicated() -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4]}, index=pd.Index([1, 2, 3, 2]))
    ind = df.index
    with pytest_warns_bounded(
        Pandas4Warning,
        match="all arguments of Index.duplicated will be keyword-only",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check(assert_type(ind.duplicated("first"), np_1darray_bool), np_1darray_bool)


def test_index_any_all() -> None:
    ind = pd.Index([0, 1, 2])
    check(assert_type(ind.any(), np.bool), np.bool)
    check(assert_type(ind.all(), np.bool), np.bool)
    check(assert_type(pd.Index([1.5, 0.0]).any(), np.bool), np.bool)
    check(assert_type(pd.Index([True, False]).all(), np.bool), np.bool)
    check(assert_type(pd.to_timedelta(["1D", "0D"]).any(), np.bool), np.bool)
    check(assert_type(pd.Index(["a", ""], dtype=object).all(), np.bool), np.bool)
    # numpy-compatible arguments are accepted positionally and by keyword,
    # but only with their default values
    check(assert_type(ind.any(None), np.bool), np.bool)
    check(assert_type(ind.any(None, None, False), np.bool), np.bool)
    check(assert_type(ind.all(axis=None), np.bool), np.bool)
    check(assert_type(ind.all(axis=None, out=None, keepdims=False), np.bool), np.bool)

    check(assert_type(pd.RangeIndex(3).any(), bool), bool)
    check(assert_type(pd.RangeIndex(3).all(), bool), bool)

    if TYPE_CHECKING_INVALID_USAGE:
        # ValueError: the 'axis' parameter is not supported in the pandas implementation of any()
        ind.any(axis=0)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        # ValueError: the 'keepdims' parameter is not supported in the pandas implementation of all()
        ind.all(keepdims=True)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]

        def _any_all_invalid0() -> None:  # pyright: ignore[reportUnusedFunction]
            # TypeError: cannot perform any with MultiIndex
            assert_type(pd.MultiIndex.from_tuples([(0, 1)]).any(), Never)

        def _any_all_invalid1() -> None:  # pyright: ignore[reportUnusedFunction]
            # TypeError: datetime64 type does not support operation 'all'
            assert_type(pd.DatetimeIndex(["2024-01-01"]).all(), Never)

        def _any_all_invalid2() -> None:  # pyright: ignore[reportUnusedFunction]
            # TypeError: 'PeriodArray' with dtype period[D] does not support operation 'any'
            assert_type(pd.period_range("2024", periods=1, freq="D").any(), Never)

        def _any_all_invalid3() -> None:  # pyright: ignore[reportUnusedFunction]
            # TypeError: 'Categorical' with dtype category does not support operation 'all'
            assert_type(pd.CategoricalIndex(["a"]).all(), Never)

        def _any_all_invalid4() -> None:  # pyright: ignore[reportUnusedFunction]
            # TypeError: 'IntervalArray' with dtype interval[int64, right] does not support operation 'any'
            assert_type(pd.interval_range(0, 2).any(), Never)


def test_index_isin() -> None:
    ind = pd.Index([1, 2, 3, 4, 5])
    check(assert_type(ind.isin([2, 4]), np_1darray_bool), np_1darray_bool)
    check(assert_type(ind.isin({2, 4}), np_1darray_bool), np_1darray_bool)
    check(assert_type(ind.isin(pd.Series([2, 4])), np_1darray_bool), np_1darray_bool)
    check(assert_type(ind.isin(pd.Index([2, 4])), np_1darray_bool), np_1darray_bool)
    check(assert_type(ind.isin(iter([2, "4"])), np_1darray_bool), np_1darray_bool)
    check(assert_type(ind.isin([[[1]]]), np_1darray_bool), np_1darray_bool)

    check(assert_type(ind.isin([2], 0), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(pd.Index([1], name="a").isin([2], "a"), np_1darray_bool),
        np_1darray_bool,
    )

    mi = pd.MultiIndex.from_arrays(
        [[1, 2, 3], ["red", "blue", "green"]], names=["number", "color"]
    )
    check(assert_type(mi.isin([[1, "red"]]), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(
            mi.isin(["red", "orange", "yellow"], level="color"), np_1darray_bool
        ),
        np_1darray_bool,
    )
    check(assert_type(mi.isin(["1"], level=0), np_1darray_bool), np_1darray_bool)
    check(assert_type(mi.isin([1, 2, 3], "number"), np_1darray_bool), np_1darray_bool)
    check(assert_type(mi.isin([1, 2, 3], 0), np_1darray_bool), np_1darray_bool)
    check(assert_type(mi.isin(ind, 0), np_1darray_bool), np_1darray_bool)
    check(assert_type(mi.isin(ind.to_series(), 0), np_1darray_bool), np_1darray_bool)
    check(
        assert_type(mi.isin([(1, "red"), (3, "red")]), np_1darray_bool), np_1darray_bool
    )
    check(
        assert_type(mi.isin({(1, "red"), (3, "red")}), np_1darray_bool), np_1darray_bool
    )
    check(
        assert_type(mi.isin({(1, "red"): 0, (3, "red"): 0}), np_1darray_bool),
        np_1darray_bool,
    )
    # TODO: pandas-dev/pandas#66514 drop pytest.raises once fixed
    with pytest.raises(TypeError, match="has no len"):
        check(
            assert_type(
                mi.isin({iter((1, "red")): 0, (3, "red"): 0}.keys()), np_1darray_bool
            ),
            np_1darray_bool,
        )
    check(assert_type(mi.isin(mi), np_1darray_bool), np_1darray_bool)
    check(assert_type(mi.isin(iter(["1"]), 1), np_1darray_bool), np_1darray_bool)
    check(assert_type(mi.isin(iter([["1"]]), 1), np_1darray_bool), np_1darray_bool)
    check(assert_type(mi.isin({1: 0}.keys(), 0), np_1darray_bool), np_1darray_bool)

    # TODO: pandas-dev/pandas#66514 drop pytest.raises once fixed
    with pytest.raises(TypeError, match="has no len"):
        check(assert_type(mi.isin({iter([3])}), np_1darray_bool), np_1darray_bool)

    if TYPE_CHECKING_INVALID_USAGE:
        mi.isin({3})  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        mi.isin(iter([[3]]))  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        mi.isin(iter([(3,)]))  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        mi.isin({1: 0})  # type: ignore[dict-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-assignment] # ty: ignore[invalid-argument-type]
        mi.isin({1: 0}.keys())  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        mi.isin([[[1, "red"]]])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        mi.isin([1, 2, 3])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_index_astype() -> None:
    indi = pd.Index([1, 2, 3])
    inds = pd.Index(["a", "b", "c"])
    indc = indi.astype(inds.dtype)
    check(assert_type(indc, pd.Index), pd.Index)
    mi = pd.MultiIndex.from_product([["a", "b"], ["c", "d"]], names=["ab", "cd"])
    check(
        assert_type(mi.to_frame(name=[3, 7], allow_duplicates=True), pd.DataFrame),
        pd.DataFrame,
    )

    df = pd.DataFrame({"a": [1, 2, 3]})
    check(
        assert_type(
            pd.MultiIndex.from_product([["x", "y"], df.columns]), pd.MultiIndex
        ),
        pd.MultiIndex,
    )
    check(
        assert_type(
            pd.MultiIndex.from_product([["x", "y"], pd.Series([1, 2])]), pd.MultiIndex
        ),
        pd.MultiIndex,
    )


def test_multiindex_get_level_values() -> None:
    mi = pd.MultiIndex.from_product([["a", "b"], ["c", "d"]], names=["ab", "cd"])
    i1 = mi.get_level_values("ab")
    check(assert_type(i1, pd.Index), pd.Index)


def test_multiindex_constructors() -> None:
    check(
        assert_type(
            pd.MultiIndex([[1], [4]], codes=[[0], [0]], names=["a", "b"]), pd.MultiIndex
        ),
        pd.MultiIndex,
    )
    check(
        assert_type(
            pd.MultiIndex(
                [[1], [4]],
                codes=[[0], [0]],
                names=["a", "b"],
                sortorder=0,
                copy=True,
                verify_integrity=True,
            ),
            pd.MultiIndex,
        ),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.MultiIndex.from_arrays([[1], [4]]), pd.MultiIndex), pd.MultiIndex
    )
    check(
        assert_type(
            pd.MultiIndex.from_arrays([np.arange(3), np.arange(3)]), pd.MultiIndex
        ),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.MultiIndex.from_tuples(zip([1, 2], [3, 4])), pd.MultiIndex),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.MultiIndex.from_tuples([(1, 3), (2, 4)]), pd.MultiIndex),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.MultiIndex.from_frame(pd.DataFrame({"a": [1]})), pd.MultiIndex),
        pd.MultiIndex,
    )

    check(
        assert_type(
            pd.MultiIndex(levels=[[1, 2, 3], [4, 5, 6]], codes=[[0, 1, 2], [0, 1, 2]]),
            pd.MultiIndex,
        ),
        pd.MultiIndex,
    )
    check(
        assert_type(
            pd.MultiIndex(levels=UserList([[1, 2], [4, 5]]), codes=[[0, 1], [0, 1]]),
            pd.MultiIndex,
        ),
        pd.MultiIndex,
    )
    check(
        assert_type(
            pd.MultiIndex(
                levels=UserList([UserList([1, 2]), UserList([4, 5])]),
                codes=[[0, 1], [0, 1]],
            ),
            pd.MultiIndex,
        ),
        pd.MultiIndex,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        pd.MultiIndex()  # type: ignore[call-arg] # pyrefly: ignore[missing-argument] # pyright: ignore[reportCallIssue] # ty: ignore[missing-argument]

        data = [(1,), (2,)]
        pd.MultiIndex(data)  # type: ignore[call-arg] # pyrefly: ignore[missing-argument] # pyright: ignore[reportCallIssue] # ty: ignore[missing-argument]
        pd.MultiIndex(UserList(data))  # type: ignore[call-arg] # pyrefly: ignore[missing-argument] # pyright: ignore[reportCallIssue] # ty: ignore[missing-argument]
        pd.MultiIndex(deque(data))  # type: ignore[call-arg] # pyrefly: ignore[missing-argument] # pyright: ignore[reportCallIssue] # ty: ignore[missing-argument]

        pd.MultiIndex(UserList([[1, 2, 3], [4, 5, 6]]))  # type: ignore[call-arg] # pyrefly: ignore[missing-argument] # pyright: ignore[reportCallIssue] # ty: ignore[missing-argument]
        pd.MultiIndex(UserList([UserList([1, 2, 3]), UserList([4, 5, 6])]))  # type: ignore[call-arg] # pyrefly: ignore[missing-argument] # pyright: ignore[reportCallIssue] # ty: ignore[missing-argument]

        pd.MultiIndex("12345", "abcde")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        pd.MultiIndex([[1, 2, 3], [4, 5, 6]], "abcdef")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        pd.MultiIndex("abcdef", [[1, 2, 3], [4, 5, 6]])  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        pd.MultiIndex(["abcdef"], [[1, 2, 3], [4, 5, 6]])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        pd.MultiIndex([[1], [4]], codes=[["b"], ["a"]])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_index_tolist() -> None:
    i1 = pd.Index([1, 2, 3])
    check(assert_type(i1.tolist(), list[int]), list, int)
    check(assert_type(i1.to_list(), list[int]), list, int)


def test_column_getitem() -> None:
    # https://github.com/microsoft/python-type-stubs/issues/199#issuecomment-1132806594
    df = pd.DataFrame([[1, 2, 3]], columns=["a", "b", "c"])

    column = df.columns[0]
    check(assert_type(column, str), str)
    check(assert_type(df[column], pd.Series), pd.Series, np.integer)


def test_column_contains() -> None:
    # https://github.com/microsoft/python-type-stubs/issues/199
    df = pd.DataFrame({"A": [1, 2], "B": ["c", "d"], "E": [3, 4]})

    collist = list(df.columns)
    check(assert_type(collist, list[str]), list, str)

    collist2 = list(df.columns[df.columns.str.contains("A|B")])
    check(assert_type(collist2, list[str]), list, str)

    length = len(df.columns[df.columns.str.contains("A|B")])
    check(assert_type(length, int), int)


def test_column_sequence() -> None:
    df = pd.DataFrame([1, 2, 3])
    col_list = list(df.columns)
    check(
        assert_type(col_list, list[str]),
        list,
        int,
    )


def test_difference_none() -> None:
    # https://github.com/pandas-dev/pandas-stubs/issues/17
    ind = pd.Index([1, 2, 3])
    check(assert_type(ind.difference([1, None]), "pd.Index[int]"), pd.Index)
    # GH 253
    check(assert_type(ind.difference([1]), "pd.Index[int]"), pd.Index)

    # check with sort parameter
    check(assert_type(ind.difference([1, None], sort=False), "pd.Index[int]"), pd.Index)
    check(assert_type(ind.difference([1], sort=True), "pd.Index[int]"), pd.Index)


def test_str_split() -> None:
    # GH 194
    ind = pd.Index(["a-b", "c-d"])

    check(assert_type(ind.str.split("-"), "pd.Index[list[str]]"), pd.Index, list)

    check(assert_type(ind.str.split("-", expand=True), pd.MultiIndex), pd.MultiIndex)

    check(
        assert_type(ind.str.split("-", expand=False), "pd.Index[list[str]]"),
        pd.Index,
        list,
    )


def test_str_rsplit() -> None:
    # GH 1074
    ind = pd.Index(["a-b", "c-d"])

    check(assert_type(ind.str.rsplit("-"), "pd.Index[list[str]]"), pd.Index, list)

    check(assert_type(ind.str.rsplit("-", expand=True), pd.MultiIndex), pd.MultiIndex)

    check(
        assert_type(ind.str.rsplit("-", expand=False), "pd.Index[list[str]]"),
        pd.Index,
        list,
    )


def test_index_rename() -> None:
    """Test that index rename returns an element of type Index."""
    ind = pd.Index([1, 2, 3], name="foo")
    ind2 = ind.rename("goo")
    check(assert_type(ind2, "pd.Index[int]"), pd.Index, np.integer)


def test_multiindex_rename_names() -> None:
    """Test that rename accepts one name per level of a MultiIndex."""
    mi = pd.MultiIndex.from_arrays([[1, 2], [3, 4]], names=["a", "b"])
    check(assert_type(mi.rename(["x", "y"]), pd.MultiIndex), pd.MultiIndex)
    check(assert_type(mi.rename(("x", "y")), pd.MultiIndex), pd.MultiIndex)
    assert mi.rename(["x", "y"]).names == ["x", "y"]
    check(assert_type(mi.rename(["x", "y"], inplace=True), None), type(None))
    if TYPE_CHECKING_INVALID_USAGE:
        mi.rename("x")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        pd.Index([1, 2]).rename(["x"])  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_index_rename_inplace() -> None:
    """Test that index rename in-place does not return anything (None)."""
    ind = pd.Index([1, 2, 3], name="foo")
    ind2 = ind.rename("goo", inplace=True)
    check(assert_type(ind2, None), type(None))
    assert ind2 is None


def test_index_dropna() -> None:
    idx = pd.Index([1, 2])

    check(assert_type(idx.dropna(how="all"), "pd.Index[int]"), pd.Index)
    check(assert_type(idx.dropna(how="any"), "pd.Index[int]"), pd.Index)

    midx = pd.MultiIndex.from_arrays([[1, 2], [3, 4]])

    check(assert_type(midx.dropna(how="all"), pd.MultiIndex), pd.MultiIndex)
    check(assert_type(midx.dropna(how="any"), pd.MultiIndex), pd.MultiIndex)


def test_index_isna_notna() -> None:
    """Index.isna and Index.notna return a numpy array of bool, not an Index."""
    idx = pd.Index([1.0, float("nan")])
    check(assert_type(idx.isna(), np_1darray_bool), np_1darray_bool)
    check(assert_type(idx.notna(), np_1darray_bool), np_1darray_bool)

    dt_idx = pd.DatetimeIndex(["2024-01-01", None])
    check(assert_type(dt_idx.isna(), np_1darray_bool), np_1darray_bool)
    check(assert_type(dt_idx.notna(), np_1darray_bool), np_1darray_bool)

    if TYPE_CHECKING_INVALID_USAGE:

        def _isna_invalid() -> None:  # pyright: ignore[reportUnusedFunction]
            # NotImplementedError: isna is not defined for MultiIndex
            assert_type(pd.MultiIndex.from_tuples([("a", 1)]).isna(), Never)

        def _notna_invalid() -> None:  # pyright: ignore[reportUnusedFunction]
            # NotImplementedError: isna is not defined for MultiIndex
            assert_type(pd.MultiIndex.from_tuples([("a", 1)]).notna(), Never)


def test_index_neg() -> None:
    # GH 253
    idx = pd.Index([1, 2])
    check(assert_type(-idx, "pd.Index[int]"), pd.Index)


def test_index_array() -> None:
    idx = pd.Index([1, 2, 3])
    check(assert_type(idx.__array__(), np_1darray), np_1darray, np.integer)
    check(assert_type(idx.__array__(dtype="f8"), np_1darray), np_1darray, np.float64)
    check(
        assert_type(idx.__array__(dtype=np.dtype(np.float64)), np_1darray),
        np_1darray,
        np.float64,
    )

    check(assert_type(idx.__array__(copy=True), np_1darray), np_1darray, np.integer)
    check(assert_type(np.asarray(idx, "f8"), np_ndarray), np_ndarray, np.float64)


def test_range_index_union() -> None:
    check(
        assert_type(
            pd.RangeIndex(0, 10).union(pd.RangeIndex(10, 20)),
            "pd.Index[int] | pd.RangeIndex",
        ),
        pd.RangeIndex,
    )
    check(
        assert_type(
            pd.RangeIndex(0, 10).union([11, 12, 13]), "pd.Index[int] | pd.RangeIndex"
        ),
        pd.Index,
        np.integer,
    )
    check(assert_type(pd.RangeIndex(0, 10).union(["a", "b", "c"]), pd.Index), pd.Index)


def test_index_union_sort() -> None:
    """Test sort argument in pd.Index.union GH1264."""
    check(
        assert_type(
            pd.Index(["e", "f"]).union(["a", "b", "c"], sort=True), "pd.Index[str]"
        ),
        pd.Index,
        str,
    )
    check(
        assert_type(
            pd.Index(["e", "f"]).union(["a", "b", "c"], sort=False), "pd.Index[str]"
        ),
        pd.Index,
        str,
    )


def test_range_index_start_stop_step() -> None:
    idx = pd.RangeIndex(3)
    check(assert_type(idx.start, int), int)
    check(assert_type(idx.stop, int), int)
    check(assert_type(idx.step, int), int)


def test_interval_range() -> None:
    check(
        assert_type(pd.interval_range(0, 10), "pd.IntervalIndex[pd.Interval[int]]"),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(0, 10, name="something", closed="both"),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(pd.interval_range(0.0, 10), "pd.IntervalIndex[pd.Interval[float]]"),
        pd.IntervalIndex,
        pd.Interval,
    )
    # TODO: facebook/pyrefly#5317
    check(
        assert_type(  # pyrefly: ignore[assert-type]
            pd.interval_range(  # pyrefly: ignore[no-matching-overload]
                start=0, periods=4, freq=1.5
            ),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(0.0, 3.0, freq=0.5),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    # TODO: facebook/pyrefly#5317
    check(
        assert_type(  # pyrefly: ignore[assert-type]
            pd.interval_range(  # pyrefly: ignore[no-matching-overload]
                end=6, periods=4, freq=1.5
            ),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    # TODO: facebook/pyrefly#5317
    check(
        assert_type(  # pyrefly: ignore[assert-type]
            pd.interval_range(0, None, 4, 1.5),  # pyrefly: ignore[no-matching-overload]
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(0.0, 3.0, None, 0.5, "x", "left"),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(dt.datetime(2000, 1, 1), dt.datetime(2010, 1, 1), 5),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(
                np.datetime64("2000-01-01"), np.datetime64("2020-01-01"), 5
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(pd.Timestamp(2000, 1, 1), pd.Timestamp(2010, 1, 1), 5),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(
                pd.Timestamp(2000, 1, 1),
                pd.Timestamp(2010, 1, 1),
                freq=pd.DateOffset(months=2),
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(
                pd.Timestamp(2000, 1, 1),
                pd.Timestamp(2010, 1, 1),
                freq=pd.Timedelta(days=30),
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(
                pd.Timestamp(2000, 1, 1),
                pd.Timestamp(2010, 1, 1),
                freq=dt.timedelta(days=30),
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(pd.Timestamp(2000, 1, 1), dt.datetime(2010, 1, 1), 5),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )

    check(
        assert_type(
            pd.interval_range(pd.Timedelta("1D"), pd.Timedelta("10D")),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(
                pd.Timedelta("1D"), pd.Timedelta("10D"), freq=pd.Timedelta("2D")
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(
                pd.Timedelta("1D"), pd.Timedelta("10D"), freq=dt.timedelta(days=2)
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(end=pd.Timedelta("10D"), periods=10, freq="D"),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(start=pd.Timedelta("1D"), periods=10, freq="D"),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.interval_range(None, pd.Timestamp("2020-01-01"), 2, "1D"),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )

    check(
        assert_type(
            pd.interval_range(
                None, end=pd.Timestamp("2020-01-01"), periods=2, freq="1D"
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_interval_index_breaks() -> None:
    check(
        assert_type(
            pd.IntervalIndex.from_breaks([1, 2, 3, 4]),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks([1.0, 2.0, 3.0, 4.0]),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(
                [pd.Timestamp(2000, 1, 1), pd.Timestamp(2000, 1, 2)]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks([pd.Timedelta(1, "D"), pd.Timedelta(2, "D")]),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )

    check(
        assert_type(
            pd.IntervalIndex.from_breaks(np.array([1, 2, 3, 4], dtype=np.int64)),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(
                np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
            ),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        arr_2d: np_2darray[np.floating] = np.array([[1.0, 2.0], [3.0, 4.0]])
        pd.IntervalIndex.from_breaks(arr_2d)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        int_2d: np_2darray[np.integer] = np.array([[1, 2], [3, 4]])
        dt_2d: np_2darray[np.datetime64] = np.array(
            [[np.datetime64("2000-01-01"), np.datetime64("2001-01-01")]]
        )
        pd.IntervalIndex.from_breaks(int_2d)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.IntervalIndex.from_breaks(dt_2d)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    np_ndarray_dt64 = np.array(
        [
            np.datetime64("2000-01-01"),
            np.datetime64("2001-01-01"),
            np.datetime64("2002-01-01"),
            np.datetime64("2003-01-01"),
        ],
        dtype=np.datetime64,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(np_ndarray_dt64),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    np_ndarray_td64 = np.array(
        [
            np.timedelta64(1, "D"),
            np.timedelta64(2, "D"),
            np.timedelta64(3, "D"),
            np.timedelta64(4, "D"),
        ],
        dtype=np.timedelta64,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(np_ndarray_td64),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(pd.Series([1, 2, 3, 4], dtype=int)),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
    )
    pd_series_float = pd.Series([1.0, 2.0, 3.0, 4.0], dtype=float)
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(pd_series_float),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    timestamp_series = pd.Series(pd.date_range("2000-01-01", "2003-01-01", freq="D"))
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(timestamp_series),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_breaks(
                [
                    dt.datetime(2000, 1, 1),
                    dt.datetime(2001, 1, 1),
                    dt.datetime(2002, 1, 1),
                    dt.datetime(2003, 1, 1),
                ]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_interval_index_arrays() -> None:
    check(
        assert_type(
            pd.IntervalIndex.from_arrays([1, 2, 3, 4], [2, 3, 4, 5]),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_arrays([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_arrays(
                np.array([1, 2, 3, 4], dtype=np.int64),
                np.array([2, 3, 4, 5], dtype=np.int64),
            ),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_arrays(
                np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
                np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64),
            ),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        arr_2d: np_2darray[np.floating] = np.array([[1.0, 2.0], [3.0, 4.0]])
        pd.IntervalIndex.from_arrays(arr_2d, arr_2d)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        int_2d: np_2darray[np.integer] = np.array([[1, 2], [3, 4]])
        dt_2d: np_2darray[np.datetime64] = np.array(
            [[np.datetime64("2000-01-01"), np.datetime64("2001-01-01")]]
        )
        pd.IntervalIndex.from_arrays(int_2d, int_2d)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        pd.IntervalIndex.from_arrays(dt_2d, dt_2d)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    left_dt64_arr: np_ndarray_dt = np.array(
        [
            np.datetime64("2000-01-01"),
            np.datetime64("2001-01-01"),
            np.datetime64("2002-01-01"),
            np.datetime64("2003-01-01"),
        ],
        dtype="datetime64[ns]",
    )
    right_dt_arr: np_ndarray_dt = np.array(
        [
            np.datetime64("2001-01-01"),
            np.datetime64("2002-01-01"),
            np.datetime64("2003-01-01"),
            np.datetime64("2004-01-01"),
        ],
        dtype="datetime64[ns]",
    )
    check(
        assert_type(
            pd.IntervalIndex.from_arrays(left_dt64_arr, right_dt_arr),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )

    check(
        assert_type(
            pd.IntervalIndex.from_arrays(
                pd.Series([1, 2, 3, 4], dtype=int), pd.Series([2, 3, 4, 5], dtype=int)
            ),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    series_float_left = pd.Series([1.0, 2.0, 3.0, 4.0], dtype=float)
    series_float_right = pd.Series([2.0, 3.0, 4.0, 5.0], dtype=float)
    check(
        assert_type(
            pd.IntervalIndex.from_arrays(series_float_left, series_float_right),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )

    left_s_ts = pd.Series(pd.date_range("2000-01-01", "2003-01-01", freq="YS"))
    right_s_ts = pd.Series(pd.date_range("2001-01-01", "2004-01-01", freq="YS"))
    check(
        assert_type(
            pd.IntervalIndex.from_arrays(left_s_ts, right_s_ts),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_arrays(
                [
                    dt.datetime(2000, 1, 1),
                    dt.datetime(2001, 1, 1),
                    dt.datetime(2002, 1, 1),
                    dt.datetime(2003, 1, 1),
                ],
                [
                    dt.datetime(2001, 1, 1),
                    dt.datetime(2002, 1, 1),
                    dt.datetime(2003, 1, 1),
                    dt.datetime(2004, 1, 1),
                ],
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_interval_index_tuples() -> None:
    check(
        assert_type(
            pd.IntervalIndex.from_tuples([(1, 2), (2, 3)]),
            "pd.IntervalIndex[pd.Interval[int]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples([(1.0, 2.0), (2.0, 3.0)]),
            "pd.IntervalIndex[pd.Interval[float]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples(
                [
                    (pd.Timestamp(2000, 1, 1), pd.Timestamp(2001, 1, 1)),
                    (pd.Timestamp(2001, 1, 1), pd.Timestamp(2002, 1, 1)),
                ]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples(
                [
                    (dt.datetime(2000, 1, 1), dt.datetime(2001, 1, 1)),
                    (dt.datetime(2001, 1, 1), dt.datetime(2002, 1, 1)),
                ]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples(
                [
                    (np.datetime64("2000-01-01"), np.datetime64("2001-01-01")),
                    (np.datetime64("2001-01-01"), np.datetime64("2002-01-01")),
                ]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples(
                [
                    (pd.Timedelta(1, "D"), pd.Timedelta(2, "D")),
                    (pd.Timedelta(2, "D"), pd.Timedelta(3, "D")),
                ]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples(
                [
                    (dt.timedelta(days=1), dt.timedelta(days=2)),
                    (dt.timedelta(days=2), dt.timedelta(days=3)),
                ]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(
        assert_type(
            pd.IntervalIndex.from_tuples(
                [
                    (np.timedelta64(1, "D"), np.timedelta64(2, "D")),
                    (np.timedelta64(2, "D"), np.timedelta64(3, "D")),
                ]
            ),
            "pd.IntervalIndex[pd.Interval[pd.Timedelta]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


dt_l, dt_r = dt.datetime(2025, 12, 14), dt.datetime(2025, 12, 15)
td_l, td_r = dt.timedelta(seconds=1), dt.timedelta(seconds=2)


@pytest.mark.parametrize(
    ("itv_idx", "typ_left", "typ_mid", "typ_length"),
    [
        (pd.interval_range(0, 10), np.integer, np.floating, np.integer),
        (pd.interval_range(0.0, 10), np.floating, np.floating, np.floating),
        (pd.interval_range(dt_l, dt_r), pd.Timestamp, pd.Timestamp, pd.Timedelta),
        (pd.interval_range(td_l, td_r, 2), pd.Timedelta, pd.Timedelta, pd.Timedelta),
    ],
)
def test_interval_properties(
    itv_idx: pd.IntervalIndex[Any], typ_left: type, typ_mid: type, typ_length: type
) -> None:
    check(itv_idx.left, pd.Index, typ_left)
    check(itv_idx.right, pd.Index, typ_left)
    check(itv_idx.mid, pd.Index, typ_mid)
    check(itv_idx.length, pd.Index, typ_length)

    if TYPE_CHECKING:
        assert_type(pd.interval_range(0, 10).left, "pd.Index[int]")
        assert_type(pd.interval_range(0, 10).right, "pd.Index[int]")
        assert_type(pd.interval_range(0, 10).mid, "pd.Index[float]")
        assert_type(pd.interval_range(0, 10).length, "pd.Index[int]")

        assert_type(pd.interval_range(0.0, 10).left, "pd.Index[float]")
        assert_type(pd.interval_range(0.0, 10).right, "pd.Index[float]")
        assert_type(pd.interval_range(0.0, 10).mid, "pd.Index[float]")
        assert_type(pd.interval_range(0.0, 10).length, "pd.Index[float]")

        assert_type(pd.interval_range(dt_l, dt_r).left, "pd.Index[pd.Timestamp]")
        assert_type(pd.interval_range(dt_l, dt_r).right, "pd.Index[pd.Timestamp]")
        assert_type(pd.interval_range(dt_l, dt_r).mid, "pd.Index[pd.Timestamp]")
        assert_type(pd.interval_range(dt_l, dt_r).length, "pd.Index[pd.Timedelta]")

        assert_type(pd.interval_range(td_l, td_r).left, "pd.Index[pd.Timedelta]")
        assert_type(pd.interval_range(td_l, td_r).right, "pd.Index[pd.Timedelta]")
        assert_type(pd.interval_range(td_l, td_r).mid, "pd.Index[pd.Timedelta]")
        assert_type(pd.interval_range(td_l, td_r, 2).length, "pd.Index[pd.Timedelta]")


def test_sorted_and_list() -> None:
    # GH 497
    i1 = pd.Index([3, 2, 1])
    check(assert_type(sorted(i1), list[int]), list, int)
    check(assert_type(list(i1), list[int]), list, int)


def test_index_operators() -> None:
    # GH 405
    i1 = pd.Index([1, 2, 3])
    i2 = pd.Index([4, 5, 6])

    check(assert_type(i1**i2, "pd.Index[int]"), pd.Index)
    check(assert_type(i1**2, "pd.Index[int]"), pd.Index)
    check(assert_type(2**i1, "pd.Index[int]"), pd.Index)
    check(assert_type(i1 % i2, "pd.Index[int]"), pd.Index)
    check(assert_type(i1 % 10, "pd.Index[int]"), pd.Index)
    check(assert_type(10 % i1, "pd.Index[int]"), pd.Index)
    check(assert_type(divmod(i1, i2), tuple["pd.Index[int]", "pd.Index[int]"]), tuple)
    check(assert_type(divmod(i1, 10), tuple["pd.Index[int]", "pd.Index[int]"]), tuple)
    check(assert_type(divmod(10, i1), tuple["pd.Index[int]", "pd.Index[int]"]), tuple)

    if TYPE_CHECKING_INVALID_USAGE:
        _i1_a_i2 = i1 & i2  # type: ignore[operator,var-annotated] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i1_a_10 = i1 & 10  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1_a_i1 = 1 & i1  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i1_o_i2 = i1 | i2  # type: ignore[operator,var-annotated] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i1_o_10 = i1 | 10  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1_o_i1 = 1 | i1  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i1_x_i2 = i1 ^ i2  # type: ignore[operator,var-annotated] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _i1_x_10 = i1 ^ 10  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1_x_i1 = 1 ^ i1  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_getitem() -> None:
    # GH 536
    ip = pd.period_range(start="2022-06-01", periods=10)
    check(assert_type(ip, pd.PeriodIndex), pd.PeriodIndex, pd.Period)
    check(assert_type(ip[0], pd.Period), pd.Period)
    check(assert_type(ip[[0, 2, 4]], pd.PeriodIndex), pd.PeriodIndex, pd.Period)

    idt = pd.DatetimeIndex(["2022-08-14", "2022-08-20", "2022-08-24"])
    check(assert_type(idt, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(assert_type(idt[0], pd.Timestamp), pd.Timestamp)
    check(assert_type(idt[[0, 2]], pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)

    itd = pd.date_range("1/1/2021", "1/5/2021") - pd.Timestamp("1/3/2019")
    check(assert_type(itd, pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(assert_type(itd[0], pd.Timedelta), pd.Timedelta)
    check(
        assert_type(itd[[0, 2, 4]], pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta
    )

    iini = pd.interval_range(0, 10)
    check(
        assert_type(iini, "pd.IntervalIndex[pd.Interval[int]]"),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(assert_type(iini[0], "pd.Interval[int]"), pd.Interval)
    check(
        assert_type(iini[[0, 2, 4]], "pd.IntervalIndex[pd.Interval[int]]"),
        pd.IntervalIndex,
        pd.Interval,
    )

    iinf = pd.interval_range(0.0, 10)
    check(
        assert_type(iinf, "pd.IntervalIndex[pd.Interval[float]]"),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(assert_type(iinf[0], "pd.Interval[float]"), pd.Interval)
    check(
        assert_type(iinf[[0, 2, 4]], "pd.IntervalIndex[pd.Interval[float]]"),
        pd.IntervalIndex,
        pd.Interval,
    )

    iints = pd.interval_range(dt.datetime(2000, 1, 1), dt.datetime(2010, 1, 1), 5)
    check(
        assert_type(iints, "pd.IntervalIndex[pd.Interval[pd.Timestamp]]"),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(assert_type(iints[0], "pd.Interval[pd.Timestamp]"), pd.Interval)
    check(
        assert_type(iints[[0, 2, 4]], "pd.IntervalIndex[pd.Interval[pd.Timestamp]]"),
        pd.IntervalIndex,
        pd.Interval,
    )

    iintd = pd.interval_range(pd.Timedelta("1D"), pd.Timedelta("10D"))
    check(
        assert_type(iintd, "pd.IntervalIndex[pd.Interval[pd.Timedelta]]"),
        pd.IntervalIndex,
        pd.Interval,
    )
    check(assert_type(iintd[0], "pd.Interval[pd.Timedelta]"), pd.Interval)
    check(
        assert_type(iintd[[0, 2, 4]], "pd.IntervalIndex[pd.Interval[pd.Timedelta]]"),
        pd.IntervalIndex,
        pd.Interval,
    )

    iri = pd.RangeIndex(0, 10)
    check(assert_type(iri, pd.RangeIndex), pd.RangeIndex, int)
    check(assert_type(iri[0], int), int)
    check(
        assert_type(iri[[0, 2, 4]], pd.Index),
        pd.Index,
        int,
    )

    mi = pd.MultiIndex.from_product([["a", "b"], ["c", "d"]], names=["ab", "cd"])
    check(assert_type(mi, pd.MultiIndex), pd.MultiIndex)
    check(assert_type(mi[0], tuple[Hashable, ...]), tuple, str)
    check(assert_type(mi[[0, 2]], pd.MultiIndex), pd.MultiIndex, tuple)

    i0 = pd.Index(["a", "b", "c"])
    check(assert_type(i0, "pd.Index[str]"), pd.Index)
    check(assert_type(i0[0], str), str)
    check(assert_type(i0[[0, 2]], "pd.Index[str]"), pd.Index, str)

    if TYPE_CHECKING_INVALID_USAGE:
        st = {"a"}
        dc = {"a": 1}
        _0 = i0[st]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        _1 = i0[dc]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        _2 = mi[st]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        _3 = mi[dc]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]


def test_append_mix() -> None:
    """Test pd.Index.append with mixed types"""
    first = pd.Index([1])
    second = pd.Index(["a"])
    third = pd.Index([1, "a"])
    check(assert_type(first.append(second), pd.Index), pd.Index)
    check(assert_type(first.append([second]), pd.Index), pd.Index)

    check(assert_type(first.append(third), pd.Index), pd.Index)
    check(assert_type(first.append([third]), pd.Index), pd.Index)
    check(assert_type(first.append([second, third]), pd.Index), pd.Index)

    check(assert_type(third.append([]), pd.Index), pd.Index)
    check(assert_type(third.append(cast("list[Index[Any]]", [])), pd.Index), pd.Index)
    check(assert_type(third.append([first]), pd.Index), pd.Index)
    check(assert_type(third.append([first, second]), pd.Index), pd.Index)


def test_append_int() -> None:
    """Test pd.Index[int].append"""
    first = pd.Index([1])
    second = pd.Index([2])
    # TODO: remove the ignore astral-sh/ty#4055
    check(
        assert_type(
            first.append([]), "pd.Index[int]"
        ),  # ty: ignore[type-assertion-failure]
        pd.Index,
        np.int64,
    )
    check(assert_type(first.append(second), "pd.Index[int]"), pd.Index, np.int64)
    check(assert_type(first.append([second]), "pd.Index[int]"), pd.Index, np.int64)


def test_append_str() -> None:
    """Test pd.Index[str].append"""
    first = pd.Index(["str"])
    second = pd.Index(["rts"])
    # TODO: remove the ignore astral-sh/ty#4055
    check(
        assert_type(
            first.append([]), "pd.Index[str]"
        ),  # ty: ignore[type-assertion-failure]
        pd.Index,
        str,
    )
    check(assert_type(first.append(second), "pd.Index[str]"), pd.Index, str)
    check(assert_type(first.append([second]), "pd.Index[str]"), pd.Index, str)


def test_append_timestamp() -> None:
    """Test pd.DatetimeIndex.append"""
    first = pd.DatetimeIndex(["2020-01-01"])
    second = pd.DatetimeIndex(["2020-01-02"])
    check(
        assert_type(first.append(second), pd.DatetimeIndex),
        pd.DatetimeIndex,
        pd.Timestamp,
    )
    check(
        assert_type(first.append([second]), pd.DatetimeIndex),
        pd.DatetimeIndex,
        pd.Timestamp,
    )
    check(assert_type(first.append(pd.Index([1])), pd.Index), pd.Index)


def test_append_timedelta() -> None:
    """Test pd.TimedeltaIndex.append"""
    first = pd.TimedeltaIndex(["1D"])
    second = pd.TimedeltaIndex(["2D"])
    check(
        assert_type(first.append(second), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
        pd.Timedelta,
    )
    check(
        assert_type(first.append([second]), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
        pd.Timedelta,
    )
    check(assert_type(first.append(pd.Index([1])), pd.Index), pd.Index)


def test_range_index_range() -> None:
    """Test that pd.RangeIndex can be initialized from range."""
    iri = pd.RangeIndex(range(5))
    check(assert_type(iri, pd.RangeIndex), pd.RangeIndex, int)


def test_multiindex_dtypes() -> None:
    # GH-597
    mi = pd.MultiIndex.from_tuples([(1, 2.0), (2, 3.0)], names=["foo", "bar"])
    check(assert_type(mi.dtypes, "pd.Series[Dtype]"), pd.Series)


def test_index_constructors() -> None:
    # See if we can pick up the different index types in 2.0
    # Eventually should be using a generic index
    ilist = [1, 2, 3]
    check(
        assert_type(pd.Index(ilist, dtype="int"), "pd.Index[int]"), pd.Index, np.integer
    )
    check(
        assert_type(pd.Index(ilist, dtype=int), "pd.Index[int]"), pd.Index, np.integer
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.int8), "pd.Index[int]"), pd.Index, np.int8
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.int16), "pd.Index[int]"),
        pd.Index,
        np.int16,
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.int32), "pd.Index[int]"),
        pd.Index,
        np.int32,
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.int64), "pd.Index[int]"),
        pd.Index,
        np.int64,
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.uint8), "pd.Index[int]"),
        pd.Index,
        np.uint8,
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.uint16), "pd.Index[int]"),
        pd.Index,
        np.uint16,
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.uint32), "pd.Index[int]"),
        pd.Index,
        np.uint32,
    )
    check(
        assert_type(pd.Index(ilist, dtype=np.uint64), "pd.Index[int]"),
        pd.Index,
        np.uint64,
    )

    flist = [1.1, 2.2, 3.3]
    check(
        assert_type(pd.Index(flist, dtype="float"), "pd.Index[float]"),
        pd.Index,
        np.float64,
    )
    check(
        assert_type(pd.Index(flist, dtype=float), "pd.Index[float]"),
        pd.Index,
        np.float64,
    )
    check(
        assert_type(pd.Index(flist, dtype=np.float32), "pd.Index[float]"),
        pd.Index,
        np.float32,
    )
    check(
        assert_type(pd.Index(flist, dtype=np.float64), "pd.Index[float]"),
        pd.Index,
        np.float64,
    )

    clist = [1 + 1j, 2 + 2j, 3 + 4j]
    check(
        assert_type(pd.Index(clist, dtype="complex"), "pd.Index[complex]"),
        pd.Index,
        complex,
    )
    check(
        assert_type(pd.Index(clist, dtype=complex), "pd.Index[complex]"),
        pd.Index,
        complex,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # This should be detected by the type checker, but for it to work,
        # we need to change the last overload of __new__ in core/indexes/base.pyi
        # to specify all the possible dtype options.  For right now, we will leave the
        # test here as a reminder that we would like this to be seen as incorrect usage.
        pd.Index(flist, dtype=np.float16)


def test_annotate() -> None:
    # GH 502
    df = pd.DataFrame({"a": [1, 2]})

    columns: pd.Index[str] = df.columns
    for column in columns:
        check(assert_type(column, str), str)

    names: list[str] = list(df.columns)
    for name in names:
        check(assert_type(name, str), str)


def test_new() -> None:
    check(assert_type(pd.Index([1]), "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(pd.Index([1], dtype=float), "pd.Index[float]"), pd.Index, float)
    check(
        assert_type(pd.Index([pd.Timestamp(0)]), pd.DatetimeIndex),
        pd.DatetimeIndex,
        pd.Timestamp,
    )
    check(
        assert_type(pd.Index([pd.Timedelta(0)]), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
        pd.Timedelta,
    )
    check(
        assert_type(pd.Index([pd.Period("2012-1-1", freq="D")]), pd.PeriodIndex),
        pd.PeriodIndex,
        pd.Period,
    )
    check(
        assert_type(
            pd.Index([pd.Interval(pd.Timestamp(0), pd.Timestamp(1))]),
            "pd.IntervalIndex[pd.Interval[pd.Timestamp]]",
        ),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_get_loc() -> None:
    unique_index = pd.Index(list("abc"))
    check(
        assert_type(unique_index.get_loc("b"), int | slice | np_1darray_bool),
        int,
    )

    monotonic_index = pd.Index(list("abbc"))
    check(
        assert_type(monotonic_index.get_loc("b"), int | slice | np_1darray_bool),
        slice,
    )

    non_monotonic_index = pd.Index(list("abcb"))
    check(
        assert_type(non_monotonic_index.get_loc("b"), int | slice | np_1darray_bool),
        np_1darray_bool,
    )

    i1, i2, i3 = pd.Interval(0, 1), pd.Interval(1, 2), pd.Interval(0, 2)
    unique_interval_index = pd.IntervalIndex([i1, i2])
    check(
        assert_type(unique_interval_index.get_loc(i1), int | slice | np_1darray_bool),
        np.int64,
    )
    overlap_interval_index = pd.IntervalIndex([i1, i2, i3])
    check(
        assert_type(overlap_interval_index.get_loc(1), int | slice | np_1darray_bool),
        np_1darray_bool,
    )


def test_value_counts() -> None:
    nmi = pd.Index(list("abcb"))
    check(assert_type(nmi.value_counts(), "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(nmi.value_counts(normalize=True), "pd.Series[float]"),
        pd.Series,
        float,
    )


def test_index_factorize() -> None:
    """Test Index.factorize method."""
    codes, idx_uniques = pd.Index(["b", "b", "a", "c", "b"]).factorize()
    check(assert_type(codes, np_1darray), np_1darray)
    check(assert_type(idx_uniques, np_1darray | Index | Categorical), pd.Index)

    codes, idx_uniques = pd.Index(["b", "b", "a", "c", "b"]).factorize(
        use_na_sentinel=False
    )
    check(assert_type(codes, np_1darray), np_1darray)
    check(assert_type(idx_uniques, np_1darray | Index | Categorical), pd.Index)


def test_index_categorical() -> None:
    """Test creating an index with Categorical type GH1383."""
    sr = pd.Index([1], dtype="category")
    check(assert_type(sr, CategoricalIndex), CategoricalIndex)


def test_disallow_empty_index() -> None:
    # From GH 826
    if TYPE_CHECKING_INVALID_USAGE:
        _0 = pd.Index()  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_timedeltaindex_shift() -> None:
    ind = pd.date_range("1/1/2021", "1/5/2021") - pd.Timestamp("1/3/2019")
    check(assert_type(ind.shift(1), pd.TimedeltaIndex), pd.TimedeltaIndex)


def test_index_insert() -> None:
    """Test the return type of Index.insert GH1196."""
    idx = pd.Index([1, 2, 3, 4, 5])
    check(assert_type(idx.insert(2, 3), "pd.Index[int]"), pd.Index, np.integer)

    ind = pd.date_range("1/1/2021", "1/5/2021") - pd.Timestamp("1/3/2019")
    check(
        assert_type(ind.insert(2, pd.Timedelta("1D")), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
    )

    dt_ind = pd.date_range("2023-01-01", "2023-02-01")
    check(
        assert_type(dt_ind.insert(2, pd.Timestamp(2024, 3, 5)), pd.DatetimeIndex),
        pd.DatetimeIndex,
    )


def test_index_delete() -> None:
    """Test the return type of Index.delete GH1196."""
    idx = pd.Index([1, 2, 3, 4, 5])
    check(assert_type(idx.delete(2), "pd.Index[int]"), pd.Index, np.integer)

    ind = pd.date_range("1/1/2021", "1/5/2021") - pd.Timestamp("1/3/2019")
    check(assert_type(ind.delete(2), pd.TimedeltaIndex), pd.TimedeltaIndex)

    dt_ind = pd.date_range("2023-01-01", "2023-02-01")
    check(assert_type(dt_ind.delete(2), pd.DatetimeIndex), pd.DatetimeIndex)


def test_index_dict() -> None:
    """Test passing an ordered iterables to Index and subclasses constructor GH828."""
    check(
        assert_type(pd.Index({"Jan. 1, 2008": "New Year's Day"}), "pd.Index[str]"),
        pd.Index,
        str,
    )
    check(
        assert_type(
            pd.DatetimeIndex({"Jan. 1, 2008": "New Year's Day"}), pd.DatetimeIndex
        ),
        pd.DatetimeIndex,
    )
    check(
        assert_type(
            pd.TimedeltaIndex({pd.Timedelta(days=1): "New Year's Day"}),
            pd.TimedeltaIndex,
        ),
        pd.TimedeltaIndex,
    )


def test_index_infer_objects() -> None:
    """Test infer_objects method on Index."""
    df = pd.DataFrame({"A": ["a", 1, 2, 3]})
    idx = df.set_index("A").index[1:]
    check(assert_type(idx.infer_objects(), pd.Index), pd.Index)


def test_multiindex_range() -> None:
    """Test using range in `MultiIndex.from_product` GH1285."""
    midx = pd.MultiIndex.from_product(
        [range(3), range(5)],
    )
    check(assert_type(midx, pd.MultiIndex), pd.MultiIndex)

    midx_mixed_types = pd.MultiIndex.from_product(
        [range(3), pd.Series([2, 3, 5])],
    )
    check(assert_type(midx_mixed_types, pd.MultiIndex), pd.MultiIndex)


def test_multiindex_from_product_with_sets() -> None:
    """Test using sets in `MultiIndex.from_product` GH1637."""
    midx = pd.MultiIndex.from_product([{1, 2, 3}, {"a", "b", "c"}])
    check(assert_type(midx, pd.MultiIndex), pd.MultiIndex)


def test_multiindex_from_product_with_iterables() -> None:
    """Test using genuinely iterable inputs in `MultiIndex.from_product` GH1637."""
    # Test with generator expressions
    midx = pd.MultiIndex.from_product([iter([1, 2, 3]), iter(["a", "b", "c"])])
    check(assert_type(midx, pd.MultiIndex), pd.MultiIndex)

    # Test with map object (iterator)
    midx2 = pd.MultiIndex.from_product([map(str, [1, 2, 3]), iter(["x", "y"])])
    check(assert_type(midx2, pd.MultiIndex), pd.MultiIndex)


def test_multiindex_from_product_forbid_strings() -> None:
    """Test that passing strings directly to `MultiIndex.from_product` is forbidden."""
    if TYPE_CHECKING_INVALID_USAGE:

        def _0() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(pd.MultiIndex.from_product(["12", "34"]), Never)


def test_index_naming() -> None:
    """
    Test index names type both for the getter and the setter.
    The names of an index should be settable with a sequence (not str) and names
    property is a FrozenList[Hashable | None].
    """
    df = pd.DataFrame({"a": ["a", "b", "c"], "i": [10, 11, 12]})

    df.index.names = ["idx"]
    check(assert_type(df.index.names, FrozenList[Hashable | None]), FrozenList)
    df.index.names = [3]
    check(assert_type(df.index.names, FrozenList[Hashable | None]), FrozenList)
    df.index.names = ("idx2",)
    check(assert_type(df.index.names, FrozenList[Hashable | None]), FrozenList)
    df.index.names = [None]
    check(assert_type(df.index.names, FrozenList[Hashable | None]), FrozenList)
    df.index.names = (None,)
    check(assert_type(df.index.names, FrozenList[Hashable | None]), FrozenList)


def test_index_searchsorted() -> None:
    idx = pd.Index([1, 2, 3])
    check(assert_type(idx.searchsorted(1), np.intp), np.intp)
    check(assert_type(idx.searchsorted([1]), np_1darray_intp), np_1darray_intp)
    check(assert_type(idx.searchsorted(range(1, 2)), np_1darray_intp), np_1darray_intp)
    check(
        assert_type(idx.searchsorted(pd.Series([1])), np_1darray_intp), np_1darray_intp
    )
    check(
        assert_type(idx.searchsorted(np.array([1])), np_1darray_intp), np_1darray_intp
    )
    check(assert_type(idx.searchsorted(1, side="left"), np.intp), np.intp)
    check(assert_type(idx.searchsorted(1, sorter=[1, 0, 2]), np.intp), np.intp)
    check(assert_type(idx.searchsorted(1, sorter=range(3)), np.intp), np.intp)


def test_array_property() -> None:
    """Test that Index.array and semantic Index.array return ExtensionArray and its subclasses"""
    # casting due to pandas-dev/pandas-stubs#1383
    check(
        assert_type(Index([1], dtype="category").array, pd.Categorical),
        pd.Categorical,
        int,
    )
    check(
        assert_type(pd.interval_range(0, 1).array, IntervalArray),
        IntervalArray,
        pd.Interval,
    )

    # Test with pd.to_datetime().array - this is the main issue reported
    arr = pd.to_datetime(["2020-01-01", "2020-01-02"]).array
    check(assert_type(arr, DatetimeArray), DatetimeArray, pd.Timestamp)

    # Test with DatetimeIndex constructor directly
    dt_index = pd.DatetimeIndex(["2020-01-01", "2020-01-02"])
    check(assert_type(dt_index.array, DatetimeArray), DatetimeArray, pd.Timestamp)

    check(
        assert_type(pd.to_timedelta(["1s"]).array, TimedeltaArray),
        TimedeltaArray,
        pd.Timedelta,
    )
    check(assert_type(Index([1]).array, ExtensionArray), ExtensionArray, np.integer)


def test_to_series() -> None:
    """Test that Index.to_series return typed Series"""
    check(
        assert_type(pd.interval_range(0, 1).to_series(), "pd.Series[pd.Interval[int]]"),
        pd.Series,
        pd.Interval,
    )
    check(
        assert_type(
            pd.date_range(start="2022-06-01", periods=10).to_series(),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )

    check(
        assert_type(
            pd.timedelta_range(start="1 day", periods=10).to_series(),
            "pd.Series[pd.Timedelta]",
        ),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(
            pd.period_range(start="2022-06-01", periods=10).to_series(),
            "pd.Series[pd.Period]",
        ),
        pd.Series,
        pd.Period,
    )

    check(
        assert_type(Index([True]).to_series(), "pd.Series[bool]"), pd.Series, np.bool_
    )
    check(assert_type(Index([1]).to_series(), "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(Index([1.0]).to_series(), "pd.Series[float]"),
        pd.Series,
        np.floating,
    )
    check(
        assert_type(Index([1j]).to_series(), "pd.Series[complex]"),
        pd.Series,
        np.complexfloating,
    )
    check(assert_type(Index(["1"]).to_series(), "pd.Series[str]"), pd.Series, str)


def test_multiindex_union() -> None:
    """Test that MultiIndex.union returns MultiIndex"""
    mi = pd.MultiIndex.from_product([["a", "b"], [1, 2]], names=["let", "num"])
    mi2 = pd.MultiIndex.from_product([["a", "b"], [3, 4]], names=["let", "num"])

    check(assert_type(mi.union(mi2), "pd.MultiIndex"), pd.MultiIndex)
    check(assert_type(mi.union([("c", 3), ("d", 4)]), "pd.MultiIndex"), pd.MultiIndex)


def test_multiindex_swaplevel() -> None:
    """Test that MultiIndex.swaplevel returns MultiIndex"""
    mi = pd.MultiIndex.from_product([["a", "b"], [1, 2]], names=["let", "num"])
    check(assert_type(mi.swaplevel(0, 1), "pd.MultiIndex"), pd.MultiIndex)


def test_index_replace_scalar() -> None:
    index = pd.Index([1, 2, 3], name="source")

    check(assert_type(index.replace(2, "two"), pd.Index), pd.Index)


def test_index_replace_mapping_and_list() -> None:
    index = pd.Index([1, 2, 3])

    check(assert_type(index.replace({1: 10, 3: 30}), pd.Index), pd.Index)
    check(assert_type(index.replace([1, 3], [10, 30]), pd.Index), pd.Index)
    check(assert_type(index.replace(pd.Series({1: 10, 3: 30})), pd.Index), pd.Index)


def test_index_replace_regex() -> None:
    index = pd.Index(["alpha", "beta"])

    check(assert_type(index.replace(re.compile("^a"), "x", True), pd.Index), pd.Index)
    check(assert_type(index.replace(value="x", regex="^a"), pd.Index), pd.Index)


def test_multiindex_replace_unsupported() -> None:
    if TYPE_CHECKING_INVALID_USAGE:

        def _0() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(pd.MultiIndex.from_tuples([(1, 2)]).replace(1, 3), Never)


def test_index_replace_pandas_scalars() -> None:
    periods = pd.period_range("2026-01", periods=2, freq="M")
    period = pd.Period("2026-03", freq="M")
    check(assert_type(periods.replace(periods[0], period), pd.Index), pd.Index)

    intervals = pd.IntervalIndex.from_breaks([0, 1, 2])
    interval = pd.Interval(2, 3)
    check(assert_type(intervals.replace(intervals[0], interval), pd.Index), pd.Index)

    timestamp = pd.Timestamp("2026-01-01")
    dates = pd.DatetimeIndex([pd.NaT, timestamp])
    check(assert_type(dates.replace(pd.NaT, timestamp), pd.Index), pd.Index)


def test_index_where() -> None:
    """Test Index.where with multiple types of other GH1419."""
    idx = pd.Index(range(48))
    mask = np.ones(48, dtype=bool)

    val_idx = idx.where(mask, idx)
    check(
        assert_type(val_idx, "pd.Index[int]"),
        pd.Index,
        np.integer,
    )

    val_sr = idx.where(mask, idx.to_series())

    check(assert_type(val_sr, "pd.Index[int]"), pd.Index, np.int64)


def test_datetimeindex_where() -> None:
    """Test DatetimeIndex.where with multiple types of other GH1419."""
    datetime_index = pd.date_range(start="2025-01-01", freq="h", periods=48)
    mask = np.ones(48, dtype=bool)
    val_idx = datetime_index.where(mask, datetime_index - pd.Timedelta(days=1))
    check(assert_type(val_idx, DatetimeIndex), DatetimeIndex)

    val_sr = datetime_index.where(
        mask, (datetime_index - pd.Timedelta(days=1)).to_series()
    )
    check(assert_type(val_sr, DatetimeIndex), DatetimeIndex)

    val_idx_scalar = datetime_index.where(mask, pd.Index(range(len(datetime_index))))
    check(assert_type(val_idx_scalar, pd.Index), pd.Index)

    val_sr_scalar = datetime_index.where(mask, pd.Series(range(len(datetime_index))))
    check(assert_type(val_sr_scalar, pd.Index), pd.Index)

    val_scalar = datetime_index.where(mask, 1)
    check(assert_type(val_scalar, pd.Index), pd.Index)

    val_range = pd.RangeIndex(2).where(pd.Series([True, False]), 3)
    check(assert_type(val_range, pd.Index), pd.Index)


def test_index_set_names() -> None:
    idx = pd.Index([1, 2])
    check(
        assert_type(idx.set_names("chinchilla"), "pd.Index[int]"), pd.Index, np.integer
    )
    check(assert_type(idx.set_names((0,)), "pd.Index[int]"), pd.Index, np.integer)
    check(
        assert_type(idx.set_names(["chinchilla"]), "pd.Index[int]"),
        pd.Index,
        np.integer,
    )

    mi = pd.MultiIndex.from_arrays([[1, 2, 3], [4, 5, 6]], names=["elk", "owl"])
    check(assert_type(mi.set_names(["beluga", "pig"]), pd.MultiIndex), pd.MultiIndex)
    check(
        assert_type(mi.set_names({"elk": "beluga", "owl": "pig"}), pd.MultiIndex),
        pd.MultiIndex,
    )
    mi = assert_type(pd.Index([(1,)]), pd.MultiIndex)
    check(assert_type(mi.set_names(1), pd.MultiIndex), pd.MultiIndex, tuple)


def test_index_droplevel() -> None:
    idx = pd.Index([1, 2])
    check(assert_type(idx.droplevel([]), "pd.Index[int]"), pd.Index, np.integer)
    mi = pd.MultiIndex.from_arrays([[1, 2, 3], [4, 5, 6]], names=["elk", "owl"])
    check(assert_type(mi.droplevel([]), pd.MultiIndex | pd.Index), pd.MultiIndex)
    check(assert_type(mi.droplevel([0]), pd.MultiIndex | pd.Index), pd.Index)
    check(assert_type(mi.droplevel((0,)), pd.MultiIndex | pd.Index), pd.Index)
    check(assert_type(mi.droplevel(["elk"]), pd.MultiIndex | pd.Index), pd.Index)
    check(assert_type(mi.droplevel(("elk",)), pd.MultiIndex | pd.Index), pd.Index)
    check(assert_type(mi.droplevel(0), pd.MultiIndex | pd.Index), pd.Index)
    if TYPE_CHECKING_INVALID_USAGE:
        idx.droplevel()  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[missing-argument] # ty: ignore[missing-argument]
        idx.droplevel(0)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        idx.droplevel([0])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        idx.droplevel("name")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_index_setitem() -> None:
    idx = pd.Index([1, 2])
    if TYPE_CHECKING_INVALID_USAGE:
        idx[0] = 999  # type: ignore[index] # pyright: ignore[reportIndexIssue] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]


def test_index_putmask() -> None:
    idx = pd.Index([1, 2])
    check(assert_type(idx.putmask([True, False], 11.4), "pd.Index"), pd.Index)
    check(assert_type(idx.putmask(np.array([True, False]), 11.4), "pd.Index"), pd.Index)
    check(
        assert_type(idx.putmask(pd.Series([True, False]), 11.4), "pd.Index"), pd.Index
    )
    check(assert_type(idx.putmask(pd.Index([True, False]), 11.4), "pd.Index"), pd.Index)
    check(assert_type(idx.putmask(pd.array([True, False]), 11.5), "pd.Index"), pd.Index)


def test_index_asof() -> None:
    check(assert_type(pd.Index([1, 2]).asof(1), "Scalar"), np.integer)
    check(assert_type(pd.Index(["a", "b", "c"]).asof("c"), "Scalar"), str)


def test_index_asof_locs() -> None:
    idx = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"])
    check(
        assert_type(
            idx.asof_locs(
                pd.DatetimeIndex(["2020-01-01 11:00"]), np.array([True, True, True])
            ),
            np_1darray_intp,
        ),
        np_1darray_intp,
    )


def test_index_sort_values() -> None:
    idx = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"])
    check(assert_type(idx.sort_values(), pd.DatetimeIndex), pd.DatetimeIndex)
    sorted_index, indexer = idx.sort_values(return_indexer=True)
    check(assert_type(sorted_index, pd.DatetimeIndex), pd.DatetimeIndex)
    check(assert_type(indexer, np_1darray_intp), np_1darray_intp)


def test_index_get_indexer_non_unique() -> None:
    idx = pd.Index([1, 3])
    indexer, missing = idx.get_indexer_non_unique(pd.Index([3]))
    check(assert_type(indexer, np_1darray_intp), np_1darray_intp)
    check(assert_type(missing, np_1darray_intp), np_1darray_intp)


def test_index_get_indexer_for() -> None:
    idx = pd.Index([1, 3])
    check(
        assert_type(idx.get_indexer_for(pd.Index([3])), np_1darray_intp),
        np_1darray_intp,
    )


def test_index_map() -> None:
    idx = pd.Index([1, 3])
    check(assert_type(idx.map(lambda x: str(x)), pd.Index), pd.Index)


def test_index_slice_indexer() -> None:
    idx = pd.Index([1, 3])
    check(assert_type(idx.slice_indexer(0, 1), slice), slice)


def test_index_get_slice_bound() -> None:
    idx = pd.Index([1, 3])
    check(assert_type(idx.get_slice_bound(1, side="left"), int), int)


def test_index_slice_locs() -> None:
    idx = pd.Index([1, 3])
    start, end = idx.slice_locs(0, 1)
    check(assert_type(start, np.intp | int), np.integer)
    check(assert_type(end, np.intp | int), int)


def test_index_view() -> None:
    ind = pd.Index([1, 2])
    check(assert_type(ind.view("int64"), np_1darray), np_1darray)
    check(assert_type(ind.view(), "pd.Index[int]"), pd.Index)
    # mypy and pyright differ here in what they report:
    # - mypy: ndarray[Any, Any]"
    # - pyright: ndarray[tuple[Any, ...], dtype[Any]]
    check(assert_type(ind.view(np.ndarray), np.ndarray), np_ndarray)  # type: ignore[assert-type] # noqa: TID251

    class MyArray(np.ndarray): ...  # noqa: TID251

    check(assert_type(ind.view(MyArray), MyArray), MyArray)


def test_index_drop() -> None:
    ind = pd.Index([1, 2, 3])
    check(assert_type(ind.drop([1, 2]), "pd.Index[int]"), pd.Index, np.integer)
    check(
        assert_type(ind.drop(pd.Index([1, 2])), "pd.Index[int]"), pd.Index, np.integer
    )
    check(
        assert_type(ind.drop(pd.Series([1, 2])), "pd.Index[int]"), pd.Index, np.integer
    )
    check(
        assert_type(ind.drop(np.array([1, 2])), "pd.Index[int]"), pd.Index, np.integer
    )
    check(assert_type(ind.drop(iter([1, 2])), "pd.Index[int]"), pd.Index, np.integer)


@pytest.mark.parametrize(
    ("data", "klass", "element_type"),
    [
        ([True, False, True], pd.Index, np.bool_),
        ([1, 2, 3], pd.Index, np.integer),
        ([1.0, 2.0, 3.0], pd.Index, np.floating),
        ([1j, 2 + 2j, 3j], pd.Index, np.complexfloating),
        (pd.RangeIndex(0, 3), pd.RangeIndex, int),
        ([pd.Timestamp("2022-01-01")], pd.DatetimeIndex, pd.Timestamp),
        ([pd.Timedelta(days=1)], pd.TimedeltaIndex, pd.Timedelta),
        ([pd.Period("2022-01", freq="M")], pd.PeriodIndex, pd.Period),
        (["a", "b", "c"], pd.Index, str),
    ],
)
def test_ravel(
    data: Sequence[Any] | pd.RangeIndex, klass: type[Index], element_type: type
) -> None:
    check(pd.Index(data).ravel(), klass, element_type)

    if TYPE_CHECKING:
        assert_type(pd.Index([True, False, True]).ravel(), "pd.Index[bool]")
        assert_type(pd.Index([1, 2, 3]).ravel(), "pd.Index[int]")
        assert_type(pd.Index([1.0, 2.0, 3.0]).ravel(), "pd.Index[float]")
        assert_type(pd.Index([1j, 2 + 2j, 3j]).ravel(), "pd.Index[complex]")
        assert_type(pd.RangeIndex(0, 3).ravel(), pd.RangeIndex)
        assert_type(
            pd.DatetimeIndex([pd.Timestamp("2022-01-01")]).ravel(), pd.DatetimeIndex
        )
        assert_type(
            pd.TimedeltaIndex([pd.Timedelta(days=1)]).ravel(), pd.TimedeltaIndex
        )
        assert_type(
            pd.PeriodIndex([pd.Period("2022-01", freq="M")]).ravel(), pd.PeriodIndex
        )


@pytest.mark.filterwarnings("ignore::pandas.errors.PerformanceWarning")
def test_get_loc_named_tuples() -> None:
    """Test get_loc for Index with named tuples."""

    class NamedIndex(NamedTuple):
        a: str
        b: str

    midx = pd.MultiIndex.from_tuples(
        [NamedIndex("i1", "i2"), NamedIndex("i3", "i4"), NamedIndex("i5", "i6")]
    )
    flat_midx = midx.to_flat_index()

    check(
        assert_type(
            midx.get_loc(NamedIndex("i1", "i2")), int | slice | np_1darray_bool
        ),
        int,
    )
    check(assert_type(midx.get_loc(("i1", "i2")), int | slice | np_1darray_bool), int)
    check(assert_type(midx.get_loc(("i3", "i4")), int | slice | np_1darray_bool), int)
    check(assert_type(midx.get_loc(("i5", "i6")), int | slice | np_1darray_bool), int)

    check(
        assert_type(
            flat_midx.get_loc(NamedIndex("i1", "i2")), int | slice | np_1darray_bool
        ),
        int,
    )
    check(
        assert_type(flat_midx.get_loc(("i1", "i2")), int | slice | np_1darray_bool), int
    )
    check(
        assert_type(flat_midx.get_loc(("i3", "i4")), int | slice | np_1darray_bool), int
    )
    check(
        assert_type(flat_midx.get_loc(("i5", "i6")), int | slice | np_1darray_bool), int
    )

    # Duplicate entries in sorted order → get_loc returns a slice
    flat_midx_sorted_dupes = pd.Index(
        [NamedIndex("i1", "i2"), NamedIndex("i1", "i2"), NamedIndex("i5", "i6")]
    )
    check(
        assert_type(
            flat_midx_sorted_dupes.get_loc(NamedIndex("i1", "i2")),
            int | slice | np_1darray_bool,
        ),
        slice,
    )

    # Duplicate entries in contiguous order → get_loc returns a slice
    flat_midx_unsorted_dupes = pd.Index(
        [NamedIndex("i5", "i6"), NamedIndex("i1", "i2"), NamedIndex("i1", "i2")]
    )
    check(
        assert_type(
            flat_midx_unsorted_dupes.get_loc(NamedIndex("i1", "i2")),
            int | slice | np_1darray_bool,
        ),
        np_1darray_bool,
    )


def test_get_loc_bool_array() -> None:
    """Test that get_loc returns a boolean ndarray for non-contiguous duplicates."""
    idx = pd.Index(["a", "b", "a", "c"])
    check(
        assert_type(idx.get_loc("a"), int | slice | np_1darray_bool),
        np_1darray_bool,
        np.bool_,
    )


def test_multiindex_get_loc() -> None:
    """Test the different returns type of MultiIndex.get_loc."""
    mi = pd.MultiIndex.from_arrays([["a", "b", "b"], ["d", "e", "f"]])

    # int
    loc_int = mi.get_loc(("b", "e"))
    check(assert_type(loc_int, int | slice | np_1darray_bool), int)

    # slice
    loc_slice = mi.get_loc("b")
    check(assert_type(loc_slice, int | slice | np_1darray_bool), slice)

    # boolean mask
    # (non-sorted level causes a mask to be returned)
    mi_unsorted = pd.MultiIndex.from_arrays([["a", "b", "a"], ["d", "e", "f"]])
    loc_mask = mi_unsorted.get_loc("a")
    check(
        assert_type(loc_mask, int | slice | np_1darray_bool), np_1darray_bool, np.bool_
    )


def test_index_from_tuples() -> None:
    """Test creating pd.Index with a sequence of tuples should return MultiIndex."""
    check(
        assert_type(pd.Index([(1, 2), (3, 4)]), pd.MultiIndex),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.Index(UserList([(1, 2), (3, 4)])), pd.MultiIndex),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.Index(deque([(1, 2), (3, 4)])), pd.MultiIndex),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.Index([("a", 1), ("b", 2)]), pd.MultiIndex),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.Index(frozenset(((1,), (2,)))), pd.MultiIndex),
        pd.MultiIndex,
    )
    check(
        assert_type(pd.Index(((1,), (2,))), pd.MultiIndex),
        pd.MultiIndex,
    )

    # tupleize_cols=False: should not be MultiIndex
    check(
        assert_type(pd.Index([(1, 2), (3, 4)], tupleize_cols=False), pd.Index),
        pd.Index,
    )


def test_diff() -> None:
    ind = pd.Index([1, 1, 2, 3, 5, 8])
    # int -> float
    check(assert_type(ind.diff(), "pd.Index[float]"), pd.Index, float)
    # unint -> float
    check(assert_type(ind.astype(np.uint32).diff(), "pd.Index[float]"), pd.Index, float)
    # float -> float
    check(assert_type(ind.astype(float).diff(), "pd.Index[float]"), pd.Index, float)
    # datetime.date -> timeDelta
    check(
        assert_type(
            pd.Index([dt.datetime.now(), dt.datetime.now()]).diff(),
            pd.TimedeltaIndex,
        ),
        pd.TimedeltaIndex,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # timestamp -> timedelta
    times = pd.Index([pd.Timestamp(0), pd.Timestamp(1)])
    check(
        assert_type(times.diff(), pd.TimedeltaIndex),
        pd.Index,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # timedelta -> timedelta64
    check(
        assert_type(
            pd.Index([pd.Timedelta(0), pd.Timedelta(1)]).diff(),
            pd.TimedeltaIndex,
        ),
        pd.Index,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # period -> object
    check(
        assert_type(
            pd.period_range(start="2017-01-01", end="2017-02-01", freq="D").diff(),
            pd.Index,  # "pd.Index[BaseOffset]" has dtype object
        ),
        pd.Index,
        BaseOffset,
        index_to_check_for_type=-1,
    )
    # bool -> Any
    check(
        assert_type(pd.Index([True, True, False, False, True]).diff(), pd.Index),
        pd.Index,
        bool,
        index_to_check_for_type=-1,
    )
    # nullable bool -> Any
    check(
        assert_type(
            pd.Index([True, True, False, False, True], dtype="boolean").diff(),
            pd.Index,
        ),
        pd.Index,
        np.bool_,
        index_to_check_for_type=-1,
    )
    # Any -> Any
    s_o = ind.astype(object)
    assert_type(s_o, pd.Index)
    check(assert_type(s_o.diff(), pd.Index), pd.Index, float)
    mi = pd.MultiIndex.from_arrays(
        [range(4), pd.date_range("2026-01-30", "2026-02-02")], names=["a", "b"]
    )
    check(assert_type(mi.get_level_values("a").diff(), pd.Index), pd.Index, float)
    check(
        assert_type(mi.get_level_values("b").diff(), pd.Index),
        pd.Index,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # complex -> complex
    check(
        assert_type(ind.astype(complex).diff(), "pd.Index[complex]"), pd.Index, complex
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # dtype -> TypeError: unsupported operand type(s) for -: 'type' and 'type'
        pd.Index([str, int, bool]).diff()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        # str -> TypeError: unsupported operand type(s) for -: 'str' and 'str'
        pd.Index(["a", "b"]).diff()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        def _diff_invalid0() -> None:  # pyright: ignore[reportUnusedFunction]
            # interval -> TypeError: IntervalArray has no 'diff' method. Convert to a suitable dtype prior to calling 'diff'.
            assert_type(pd.Index([pd.Interval(0, 2), pd.Interval(1, 4)]).diff(), Never)


def test_to_flat_index() -> None:
    idx = pd.Index([1, 2, 3])
    check(assert_type(idx.to_flat_index(), "pd.Index[int]"), pd.Index, np.integer)

    dti = pd.date_range("2020-01-01", periods=3)
    check(
        assert_type(dti.to_flat_index(), pd.DatetimeIndex),
        pd.DatetimeIndex,
        pd.Timestamp,
    )

    tdi = pd.timedelta_range("1D", periods=3)
    check(
        assert_type(tdi.to_flat_index(), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
        pd.Timedelta,
    )

    mi = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])
    check(assert_type(mi.to_flat_index(), pd.Index), pd.Index, tuple)


def test_index_array_ufunc() -> None:
    """Test `Index.__array_ufunc__`.

    Since numpy/numpy#33367 (numpy 2.6), the typing of `ndarray` binary operators
    defers to the reflected operators of types that declare `__array_ufunc__`.
    """
    idx = pd.Index([1, 2, 3])
    check(
        assert_type(idx.__array_ufunc__(np.add, "__call__", idx, 1), Any),
        pd.Index,
        np.int64,
    )
    # TODO: numpy/numpy#33367 (numpy 2.6): assert that `np.array([1, 2, 3]) + idx`
    # is `pd.Index[int]`. With older numpy it is typed as `ndarray`.
