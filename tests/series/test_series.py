from __future__ import annotations

from collections import UserDict
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
)
import datetime
from decimal import Decimal
from enum import Enum
import io
import math
from pathlib import Path
import re
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Never,
    TypeAlias,
    TypedDict,
    TypeVar,
    assert_type,
    cast,
)
import uuid

import numpy as np
import pandas as pd
from pandas.api.extensions import (
    ExtensionArray,
    ExtensionDtype,
)
from pandas.api.typing import (
    NaTType,
    NAType,
)
from pandas.api.typing.aliases import (
    DtypeObj,
    Scalar,
)
from pandas.core.arrays.datetimes import DatetimeArray
from pandas.core.arrays.string_ import BaseStringArray
from pandas.core.arrays.timedeltas import TimedeltaArray
from pandas.core.window import ExponentialMovingWindow
from pandas.core.window.expanding import Expanding
from pandas.core.window.rolling import Rolling
import pytest
import xarray as xr

from pandas._libs.tslibs.offsets import Day
from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
    pytest_warns_bounded,
    pytest_warns_inplace_pandas4,
)
from tests._typing import (
    np_1darray,
    np_1darray_anyint,
    np_1darray_bool,
    np_1darray_bytes,
    np_1darray_complex,
    np_1darray_dt,
    np_1darray_float,
    np_1darray_int64,
    np_1darray_object,
    np_1darray_str,
    np_1darray_td,
    np_ndarray,
)
from tests.dtypes import (
    ASTYPE_BOOL_ARGS,
    ASTYPE_BYTES_ARGS,
    ASTYPE_CATEGORICAL_ARGS,
    ASTYPE_COMPLEX_ARGS,
    ASTYPE_FLOAT_ARGS,
    ASTYPE_INT_ARGS,
    ASTYPE_OBJECT_ARGS,
    ASTYPE_STRING_ARGS,
    ASTYPE_TIMEDELTA_ARGS,
    ASTYPE_TIMESTAMP_ARGS,
    ASTYPE_UINT_ARGS,
    ASTYPE_VOID_ARGS,
)
from tests.extension.decimal.array import DecimalDtype

if TYPE_CHECKING:
    from typing import Any

from pandas.io.formats.format import EngFormatter
from pandas.tseries.offsets import (
    BaseOffset,
    YearEnd,
)

# Tests will use numpy 2.1 in python 3.10 or later
# From Numpy 2.1 __init__.pyi
_DTypeKind: TypeAlias = Literal[
    "b",  # boolean
    "i",  # signed integer
    "u",  # unsigned integer
    "f",  # floating-point
    "c",  # complex floating-point
    "m",  # timedelta64
    "M",  # datetime64
    "O",  # python object
    "S",  # byte-string (fixed-width)
    "U",  # unicode-string (fixed-width)
    "V",  # void
    "T",  # unicode-string (variable-width)
]

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


def test_types_init() -> None:
    pd.Series(1)
    pd.Series((1, 2, 3))
    pd.Series(np.array([1, 2, 3]))
    pd.Series(pd.NaT)
    pd.Series(pd.NA)
    pd.Series(data=[1, 2, 3, 4], name="series")
    pd.Series(data=[1, 2, 3, 4], dtype=np.int8)
    pd.Series(data={"row1": [1, 2], "row2": [3, 4]})
    pd.Series(data=[1, 2, 3, 4], index=[4, 3, 2, 1], copy=True)
    # GH 90
    dt: pd.DatetimeIndex = pd.to_datetime(
        [1, 2], unit="D", origin=pd.Timestamp("01/01/2000")
    )
    pd.Series(data=dt, index=None)
    pd.Series(data=[1, 2, 3, 4], dtype=int, index=None)
    pd.Series(data={"row1": [1, 2], "row2": [3, 4]}, dtype=int, index=None)
    pd.Series(data=[1, 2, 3, 4], index=None)
    pd.Series(data={"row1": [1, 2], "row2": [3, 4]}, index=None)

    groupby = pd.Series(np.array([1, 2])).groupby(level=0)
    resampler = pd.Series(np.array([1, 2]), index=dt).resample("1D")
    check_series(
        assert_type(pd.Series(data=groupby), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        tuple,
    )
    check_series(
        assert_type(pd.Series(data=resampler), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        tuple,
    )

    frame_groupby = pd.DataFrame({"value": [1, 2]}).groupby(level=0)
    frame_resampler = pd.DataFrame({"value": [1, 2]}, index=dt).resample("1D")
    check_series(
        assert_type(pd.Series(data=frame_groupby), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        tuple,
    )
    check_series(
        assert_type(pd.Series(data=frame_resampler), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        tuple,
    )

    pd.Series([], pd.DatetimeIndex([]), float, "name")
    check_series(
        assert_type(
            pd.Series([1.0], pd.DatetimeIndex([1]), float), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(
            pd.Series([1.0], pd.Index([1]), float, "f"), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(
            pd.Series([pd.Interval(pd.Timestamp(0), pd.Timestamp(1))]),
            "pd.Series[pd.Interval[pd.Timestamp], DtypeObj]",
        ),
        pd.IntervalDtype,
        pd.Interval,
    )
    check_series(
        assert_type(
            pd.Series([pd.Timestamp(0), pd.NaT]), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            pd.Series([pd.Timedelta(0), pd.NaT]), "pd.Series[pd.Timedelta, DtypeObj]"
        ),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(pd.Series([pd.NaT]), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        NaTType,
    )


def test_types_any() -> None:
    check(assert_type(pd.Series([False, False]).any(), np.bool), np.bool)
    check(assert_type(pd.Series([False, False]).any(bool_only=False), np.bool), np.bool)
    check(assert_type(pd.Series([np.nan]).any(skipna=False), np.bool), np.bool)

    if TYPE_CHECKING_INVALID_USAGE:
        pd.Series([False, True]).any(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]


def test_types_all() -> None:
    check(assert_type(pd.Series([False, False]).all(), np.bool), np.bool)
    check(assert_type(pd.Series([False, False]).all(bool_only=False), np.bool), np.bool)
    check(assert_type(pd.Series([np.nan]).all(skipna=False), np.bool), np.bool)

    if TYPE_CHECKING_INVALID_USAGE:
        pd.Series([False, True]).all(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]


def test_types_csv(tmp_path: Path) -> None:
    s = pd.Series(data=[1, 2, 3])
    check(assert_type(s.to_csv(), str), str)

    path_str = str(tmp_path / f"{uuid.uuid4()}test0.csv")
    s.to_csv(path_str)
    check(assert_type(pd.read_csv(path_str), pd.DataFrame), pd.DataFrame)

    path = tmp_path / f"{uuid.uuid4()}test1.csv"
    s.to_csv(path)
    check(assert_type(pd.read_csv(path), pd.DataFrame), pd.DataFrame)

    # This keyword was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    path_str = str(tmp_path / f"{uuid.uuid4()}test2.csv")
    with pytest_warns_bounded(
        Pandas4Warning,
        "The 'errors' keyword in Series.to_csv is deprecated",
        lower="3.2.0",
        upper="4.0.0",
    ):
        s.to_csv(path_str, errors="replace")
    check(assert_type(pd.read_csv(path_str), pd.DataFrame), pd.DataFrame)


def test_types_copy() -> None:
    s = pd.Series(data=[1, 2, 3, 4])
    check_series(
        assert_type(s.copy(), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_df_to_df_comparison() -> None:
    s = pd.Series(data={"col1": [1, 2]})
    s2 = pd.Series(data={"col1": [3, 2]})
    check_series(
        assert_type(s > s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )
    check_series(
        assert_type(s >= s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )
    check_series(
        assert_type(s < s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )
    check_series(
        assert_type(s <= s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )
    check_series(
        assert_type(s == s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )


def test_types_head_tail() -> None:
    s = pd.Series([0, 1, 2])
    check_series(
        assert_type(s.head(1), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.tail(1), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_sample() -> None:
    s = pd.Series([0, 1, 2])
    check_series(
        assert_type(s.sample(frac=0.5), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.sample(n=1), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_nlargest_nsmallest() -> None:
    s = pd.Series([0, 1, 2])
    check_series(
        assert_type(s.nlargest(1), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.nlargest(1, "first"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.nsmallest(1, "last"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.nsmallest(1, "all"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_filter() -> None:
    s = pd.Series(data=[1, 2, 3, 4], index=["cow", "coal", "coalesce", ""])
    check_series(
        assert_type(s.filter(items=["cow"]), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(["cow"]), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(items=s.index), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(regex="co.*"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(like="al"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(lambda values: values > 2), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(cond=s > 2), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    bools = [True, False, True, False]
    check_series(
        assert_type(s.filter(cond=bools), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(cond=np.array(bools)), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(cond=pd.Index(bools)), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    mask = pd.array([True, None, True, False], dtype="boolean")
    check_series(
        assert_type(s.filter(cond=mask, na=True), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.filter(cond=[True, None, True, False]), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    arrow_mask = pd.array([True, None, True, False], dtype="bool[pyarrow]")
    check_series(
        assert_type(s.filter(cond=arrow_mask), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.filter(cond=lambda _: arrow_mask), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.filter(cond=lambda values: values > 2, na="raise"),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        s.filter(pd.col("a") > 1)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s.filter(cond=(True, False, True, False))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s.filter(cond=pd.col("a") > 1)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s.filter("cow")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s.filter(items="cow")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s.filter([["cow"]])  # type: ignore[type-var] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s.filter(items=[["cow"]])  # type: ignore[type-var] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_setting() -> None:
    s = pd.Series([0, 1, 2])
    s[3] = 4
    s[s == 1] = 5
    s[:] = 3


def test_types_drop() -> None:
    s = pd.Series([0, 1, 2])
    check_series(
        assert_type(s.drop(0), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.drop([0, 1]), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.drop(0, axis=0), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    with pytest_warns_inplace_pandas4("Series"):
        assert assert_type(s.drop([0, 1], inplace=True, errors="raise"), None) is None
    with pytest_warns_inplace_pandas4("Series"):
        assert assert_type(s.drop([0, 1], inplace=True, errors="ignore"), None) is None
    # GH 302
    s = pd.Series([0, 1, 2])
    check_series(
        assert_type(s.drop(pd.Index([0, 1])), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.drop(index=pd.Index([0, 1])), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_arguments_drop() -> None:
    # GH 950
    s = pd.Series([0, 1, 2])
    if TYPE_CHECKING_INVALID_USAGE:
        _res1 = s.drop()  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _res2 = s.drop([0], columns=["col1"])  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _res3 = s.drop([0], index=[0])  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    def _never_checker0() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(s.drop(columns=None), Never)

    def _never_checker1() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(s.drop(index=None), Never)

    def _never_checker2() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(s.drop(None), Never)


def test_types_drop_multilevel() -> None:
    index = pd.MultiIndex(
        levels=[["top", "bottom"], ["first", "second", "third"]],
        codes=[[0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2]],
    )
    s = pd.Series(data=[1, 2, 3, 4, 5, 6], index=index)
    check_series(
        assert_type(
            s.drop(labels="first", level=1), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_drop_duplicates() -> None:
    s = pd.Series([1.0, 2.0, 2.0])
    check_series(
        assert_type(s.drop_duplicates(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    with pytest_warns_inplace_pandas4("Series"):
        assert assert_type(s.drop_duplicates(inplace=True), None) is None

    with pytest_warns_inplace_pandas4("Series"):
        assert (
            assert_type(s.drop_duplicates(inplace=True, ignore_index=False), None)
            is None
        )


def test_types_dropna() -> None:
    s = pd.Series([1.0, np.nan, np.nan])
    check_series(
        assert_type(s.dropna(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    with pytest_warns_inplace_pandas4("Series"):
        assert assert_type(s.dropna(axis=0, inplace=True), None) is None

    with pytest_warns_inplace_pandas4("Series"):
        assert (
            assert_type(s.dropna(axis=0, inplace=True, ignore_index=True), None) is None
        )


def test_pop() -> None:
    # Testing pop support for hashable types
    # Due to the bug in https://github.com/pandas-dev/pandas-stubs/issues/627
    class MyEnum(Enum):
        FIRST = "tayyar"
        SECOND = "haydar"

    s = pd.Series([3.2, 4.3], index=[MyEnum.FIRST, MyEnum.SECOND], dtype=float)
    res = s.pop(MyEnum.FIRST)
    check(assert_type(res, float), np.float64)

    s2 = pd.Series([3, 5], index=["alibaba", "zuhuratbaba"], dtype=int)
    check(assert_type(s2.pop("alibaba"), int), np.int_)


def test_types_fillna() -> None:
    s = pd.Series([1.0, np.nan, np.nan, 3.0])
    check_series(
        assert_type(s.fillna(0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.fillna(0, axis="index"), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.fillna(0, axis=0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.fillna(0, inplace=True), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.fillna(0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.fillna(0, limit=1), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.fillna(0, axis=None, limit=None), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    # GH 263
    check_series(
        assert_type(s.fillna(pd.NA), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    timestamps = pd.Series([pd.Timestamp("2020-01-01"), pd.NaT])
    check_series(
        assert_type(timestamps.fillna(pd.NaT), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s.fillna()  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[missing-argument] # ty: ignore[missing-argument]
        s.fillna(s.to_frame())  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_sort_index() -> None:
    s = pd.Series([1, 2, 3], index=[2, 3, 1])
    check_series(
        assert_type(s.sort_index(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.sort_index(ascending=False), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    with pytest_warns_inplace_pandas4("Series"):
        assert assert_type(s.sort_index(ascending=False, inplace=True), None) is None
    check_series(
        assert_type(s.sort_index(kind="mergesort"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


# This was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_sort_index_with_key() -> None:
    s = pd.Series([1, 2, 3], index=["a", "B", "c"])
    check_series(
        assert_type(
            s.sort_index(key=lambda k: k.str.lower()), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_sort_values() -> None:
    s = pd.Series([4, 2, 1, 3])
    check_series(
        assert_type(s.sort_values(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        s.sort_values(0)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check_series(
        assert_type(s.sort_values(axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.sort_values(ascending=False), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    with pytest_warns_inplace_pandas4("Series"):
        assert assert_type(s.sort_values(inplace=True, kind="quicksort"), None) is None
    check_series(
        assert_type(s.sort_values(na_position="last"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.sort_values(ignore_index=True), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


# This was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_sort_values_with_key() -> None:
    s = pd.Series([1, 2, 3], index=[2, 3, 1])
    check_series(
        assert_type(s.sort_values(key=lambda k: -k), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_series_pct_change() -> None:
    s = pd.Series([1, 2, 3], index=pd.date_range("2020", periods=3))
    check_series(
        assert_type(s.pct_change(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.pct_change(periods=-1), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.pct_change(fill_method=None), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_types_rank() -> None:
    s = pd.Series([1, 1, 2, 5, 6, np.nan])
    check_series(
        assert_type(s.rank(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(s.rank(axis=0, na_option="bottom"), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(s.rank(method="min", pct=True), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(
            s.rank(method="dense", ascending=True), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(
            s.rank(method="first", numeric_only=True), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    s2 = pd.Series([1, 1, 2, 5, 6, np.nan])
    check_series(
        assert_type(
            s2.rank(method="first", numeric_only=True), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.float64,
    )


def test_types_mean() -> None:
    s = pd.Series([1, 2, 3, np.nan])
    check_series(
        assert_type(s.groupby(level=0).mean(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )
    check(assert_type(s.mean(skipna=False), float), float)
    check(assert_type(s.mean(numeric_only=False), float), float)


def test_types_median() -> None:
    s = pd.Series([1, 2, 3, np.nan])
    check_series(
        assert_type(s.groupby(level=0).median(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )
    check(assert_type(s.median(skipna=False), float), float)
    check(assert_type(s.median(numeric_only=False), float), float)

    if TYPE_CHECKING_INVALID_USAGE:
        s.median(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_sum() -> None:
    s = pd.Series([1, 2, 3, np.nan])
    s.sum()
    s.groupby(level=0).sum()
    s.sum(skipna=False)
    s.sum(numeric_only=False)
    s.sum(min_count=4)

    # Note:
    # 1. Return types of `series.groupby(...).sum(...)` are NOT tested
    #    (waiting for stubs).
    # 2. Runtime return types of `series.sum(min_count=...)` are NOT
    #    tested (because of potential `nan`s).

    s0 = assert_type(pd.Series([1.0, 2.0, 3.0, np.nan]), "pd.Series[float, DtypeObj]")
    check(assert_type(s0.sum(), float), np.float64)
    check(assert_type(s0.sum(skipna=False), float), np.float64)
    check(assert_type(s0.sum(numeric_only=False), float), np.float64)
    assert_type(s0.sum(min_count=4), float)

    s1 = assert_type(pd.Series([False, True], dtype=bool), "pd.Series[bool, DtypeObj]")
    check(assert_type(s1.sum(), "int"), np.integer)
    check(assert_type(s1.sum(skipna=False), "int"), np.integer)
    check(assert_type(s1.sum(numeric_only=False), "int"), np.integer)
    assert_type(s1.sum(min_count=4), "int")

    s2 = assert_type(pd.Series([0, 1], dtype=int), "pd.Series[int, DtypeObj]")
    check(assert_type(s2.sum(), "int"), np.integer)
    check(assert_type(s2.sum(skipna=False), "int"), np.integer)
    check(assert_type(s2.sum(numeric_only=False), "int"), np.integer)
    assert_type(s2.sum(min_count=4), "int")

    s3 = assert_type(
        pd.Series([1, 2, 3, np.nan], dtype=float), "pd.Series[float, DtypeObj]"
    )
    check(assert_type(s3.sum(), "float"), np.float64)
    check(assert_type(s3.sum(skipna=False), "float"), np.float64)
    check(assert_type(s3.sum(numeric_only=False), "float"), np.float64)
    assert_type(s3.sum(min_count=4), "float")


def test_types_cumsum() -> None:
    s = pd.Series([1, 2, 3, np.nan])
    check_series(
        assert_type(s.cumsum(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.cumsum(axis=0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.cumsum(skipna=False), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_types_min() -> None:
    s = pd.Series([1, 2, 3, np.nan])
    check(assert_type(s.min(), float), np.floating)
    check(assert_type(s.min(axis=0), float), np.floating)
    check_series(
        assert_type(s.groupby(level=0).min(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check(assert_type(s.min(skipna=False), float), np.floating)

    if TYPE_CHECKING_INVALID_USAGE:
        s.min(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]


def test_types_max() -> None:
    s = pd.Series([1, 2, 3, np.nan])
    check(assert_type(s.max(), float), np.floating)
    check(assert_type(s.max(axis=0), float), np.floating)
    check_series(
        assert_type(s.groupby(level=0).max(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check(assert_type(s.max(skipna=False), float), np.floating)

    if TYPE_CHECKING_INVALID_USAGE:
        s.max(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]


def test_types_groupby_level() -> None:
    # GH 836
    index = pd.MultiIndex.from_tuples(
        [(0, 0, 1), (0, 1, 2), (0, 0, 3)], names=["col1", "col2", "col3"]
    )
    s = pd.Series([1, 2, 3], index=index)
    check_series(
        assert_type(
            s.groupby(level=["col1", "col2"]).sum(), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_quantile() -> None:
    i = pd.Series([1, 2, 3, 10])
    check_series(
        assert_type(i.quantile([0.25, 0.5]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(i.quantile([0.25, 0.5], "lower"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(i.quantile(0.75), np.floating), np.floating)
    check(assert_type(i.quantile(0.25, "higher"), np.integer), np.integer)
    check(
        assert_type(i.quantile(0.25, interpolation="nearest"), np.integer), np.integer
    )
    check(assert_type(i.quantile(), np.floating), np.floating)
    check(assert_type(i.quantile(interpolation="nearest"), np.integer), np.integer)

    f = pd.Series([1.0, 2, 3, 10])
    check_series(
        assert_type(f.quantile([0.25, 0.5]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check(assert_type(f.quantile(0.75), np.floating), np.floating)
    check(assert_type(f.quantile(), np.floating), np.floating)
    check(assert_type(f.quantile(interpolation="nearest"), np.floating), np.floating)

    a = pd.DataFrame({0: f})[0]
    check_series(
        assert_type(a.quantile([0.25, 0.5]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check(assert_type(a.quantile(0.75), np.floating), np.floating)
    check(assert_type(a.quantile(), np.floating), np.floating)
    # TODO: remove the ignore astral-sh/ty#4055
    check(
        assert_type(  # ty: ignore[type-assertion-failure]
            a.quantile(interpolation="nearest"), np.floating
        ),
        np.floating,
    )


def test_types_clip() -> None:
    """Test different overloads of Series.clip GH984."""
    s = pd.Series([-10, 2, 3, 10])
    lower = pd.Series([-10, -10, -3, -10])
    upper = pd.Series([50, 52, 53, 51])
    check_series(
        assert_type(
            s.clip(lower=None, upper=None), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=0, upper=5), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=0, upper=None), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=None, upper=5), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=None, upper=None, inplace=True),
            "pd.Series[int, np.dtype[np.int64]]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=0, upper=5, inplace=True), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=0, upper=None, inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=None, upper=None, inplace=True),
            "pd.Series[int, np.dtype[np.int64]]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=None, upper=5, inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=lower, upper=upper), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=lower, upper=upper, axis=0), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=lower, upper=upper, axis="index"), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=lower, upper=upper, inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=lower, upper=upper, axis=0, inplace=True),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=lower, upper=upper, axis="index", inplace=True),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    # without lower
    check_series(
        assert_type(s.clip(upper=None), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(upper=5), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(upper=None, inplace=True), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(upper=5, inplace=True), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(upper=upper), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(upper=upper, axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(upper=upper, axis="index"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(upper=upper, inplace=True), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(upper=upper, axis=0, inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(upper=upper, axis="index", inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    # without upper
    check_series(
        assert_type(s.clip(lower=None), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=None), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=None, inplace=True), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=0, inplace=True), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=None, inplace=True), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=lower), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=lower, axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=lower, axis="index"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.clip(lower=lower, inplace=True), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=lower, axis=0, inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.clip(lower=lower, axis="index", inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s.clip(lower=lower, axis=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.clip(lower=lower, axis="column")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_abs() -> None:
    s = pd.Series([-10, 2, 3, 10])
    check_series(
        assert_type(s.abs(), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_var() -> None:
    s = pd.Series([-10, 2, 3, 10])
    check(assert_type(s.var(), float), np.float64)
    check(assert_type(s.var(axis=0, ddof=1), float), np.float64)
    check(assert_type(s.var(skipna=True, numeric_only=False), float), np.float64)


def test_types_std() -> None:
    s = pd.Series([-10, 2, 3, 10])
    check(assert_type(s.std(axis=0, ddof=1), float), float)
    check(assert_type(s.std(skipna=True, numeric_only=False), float), float)


def test_types_idxmin() -> None:
    s = pd.Series([-10, 2, 3, 10], [(), None, "a", 1])
    check(assert_type(s.idxmin(), Hashable), tuple)
    check(assert_type(s.idxmin(axis=0), Hashable), tuple)
    check(assert_type(s.idxmin(axis="index"), Hashable), tuple)


def test_types_idxmax() -> None:
    s = pd.Series([-10, 2, 3, 10], [(), None, "a", 1])
    check(assert_type(s.idxmax(), Hashable), int)
    check(assert_type(s.idxmax(axis=0), Hashable), int)
    check(assert_type(s.idxmax(axis="index"), Hashable), int)


def test_types_value_counts() -> None:
    s = pd.Series(["a", "b"])
    check_series(
        assert_type(s.value_counts(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.value_counts(normalize=True), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )


def test_types_unique() -> None:
    s = pd.Series([-10, 2, 2, 3, 10, 10])
    check(assert_type(s.unique(), np_1darray), np_1darray)


def test_types_apply() -> None:
    s = pd.Series([-10, 2, 2, 3.4, 10, 10])

    def square(x: float, _extra: int = 0) -> float:
        return x**2

    check_series(
        assert_type(s.apply(square), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.apply(np.exp), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.apply(str), "pd.Series[Any, DtypeObj]"), pd.StringDtype, str
    )

    def makeseries(x: float, _extra: int = 0) -> pd.Series:
        return pd.Series([x, 2 * x])

    check(assert_type(s.apply(makeseries), pd.DataFrame), pd.DataFrame)

    # GH 293

    def retseries(x: float) -> float:
        return x

    check(assert_type(s.apply(retseries).tolist(), list[Any]), list)

    def retlist(x: float, _extra: int = 0) -> list[float]:
        return [x]

    check_series(
        assert_type(s.apply(retlist), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        list,
    )

    def get_depth(url: str) -> int:
        return len(url)

    ss = s.astype(str)
    check_series(
        assert_type(ss.apply(get_depth), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s.apply(lambda _: pd.NA), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        NAType,
    )

    def makeoffset(x: float, extra: int) -> BaseOffset:
        return pd.offsets.Day(int(x) + extra)

    for args in ((1,), [1]):
        check_series(
            assert_type(s.apply(square, args=args), "pd.Series[Any, DtypeObj]"),
            np.dtypes.Float64DType,
            float,
        )
        check_series(
            assert_type(s.apply(retlist, args=args), "pd.Series[Any, DtypeObj]"),
            np.dtypes.ObjectDType,
            list,
        )
        check(assert_type(s.apply(makeseries, args=args), pd.DataFrame), pd.DataFrame)
        check_series(
            assert_type(s.apply(makeoffset, args), "pd.Series[BaseOffset, DtypeObj]"),
            np.dtypes.ObjectDType,
            BaseOffset,
        )

    if TYPE_CHECKING_INVALID_USAGE:
        s.apply(square, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.apply(makeoffset, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.apply(makeseries, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.apply(square, args="abc")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.apply(square, args=b"abc")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_element_wise_arithmetic() -> None:
    s = pd.Series([0, 1, -10])
    s2 = pd.Series([7, -5, 10])

    # TODO: remove the ignore astral-sh/ty#4401
    check_series(
        assert_type(
            s.add(s2, fill_value=0), "pd.Series[int, DtypeObj]"
        ),  # ty: ignore[type-assertion-failure]
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s.sub(s2, fill_value=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # TODO: remove the ignore astral-sh/ty#4401
    check_series(
        assert_type(
            s.mul(s2, fill_value=0), "pd.Series[int, DtypeObj]"
        ),  # ty: ignore[type-assertion-failure]
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s.div(s2, fill_value=0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )

    _res_floordiv2: pd.Series = s.floordiv(s2, fill_value=0)

    _res_mod: pd.Series = s % s2
    _res_mod2: pd.Series = s.mod(s2, fill_value=0)

    _res_pow: pd.Series = s ** s2.abs()
    _res_pow2: pd.Series = s.pow(s2.abs(), fill_value=0)

    check(
        assert_type(
            divmod(s, s2),
            "tuple[pd.Series[int, np.dtype[np.int64]], pd.Series[int, np.dtype[np.int64]]]",
        ),
        tuple,
    )


def test_types_bool_removed() -> None:
    # `bool()` was removed from `NDFrame` in pandas 2.1
    s = pd.Series([1])
    if TYPE_CHECKING_INVALID_USAGE:
        s.bool()  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]


def test_types_scalar_arithmetic() -> None:
    s = pd.Series([0, 1, -10])

    check_series(
        assert_type(s.add(1, fill_value=0), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s.sub(1, fill_value=0), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s.mul(1, fill_value=0), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s.truediv(2, fill_value=0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.div(2, fill_value=0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )

    _res_floordiv2: pd.Series = s.floordiv(2, fill_value=0)

    _res_mod: pd.Series = s % 2
    _res_mod2: pd.Series = s.mod(2, fill_value=0)

    _res_pow: pd.Series = s**2
    _res_pow1: pd.Series = s**0
    _res_pow2: pd.Series = s**0.213
    _res_pow3: pd.Series = s.pow(0.5)


def test_series_frame_ops() -> None:
    """Test that flex methods like add/sub/div/truediv/... don't allow passing a frame as other."""
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    s = pd.Series([0, 1, -10])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s.add(df)  # type: ignore[type-var] # pyright: ignore[reportCallIssue,reportUnknownVariableType,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _1 = s.sub(df)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportUnknownVariableType,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _2 = s.mul(df)  # type: ignore[type-var] # pyright: ignore[reportCallIssue,reportUnknownVariableType,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _3 = s.truediv(df)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportUnknownVariableType,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _4 = s.divmod(df)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_groupby() -> None:
    s = pd.Series([4, 2, 1, 8], index=["a", "b", "a", "b"])
    s.groupby(["a", "b", "a", "b"])
    s.groupby(level=0)
    s.groupby(s > 2)
    # GH 284
    s.groupby([s > 2, s % 2 == 1])
    s.groupby(lambda x: x)
    s.groupby(
        [
            lambda x: x,
            lambda x: x.replace(  # pyright: ignore[reportUnknownMemberType] # pyrefly: ignore[unknown-attribute-access]
                "a", "b"
            ),
        ]
    )
    s.groupby(np.array([1, 0, 1, 0]))
    s.groupby([np.array([1, 0, 0, 0]), np.array([0, 0, 1, 0])])
    s.groupby({"a": 1, "b": 2})
    s.groupby([{"a": 1, "b": 3}, {"a": 1, "b": 1}])
    s.groupby(s.index)
    s.groupby([pd.Index([1, 0, 0, 0]), pd.Index([0, 0, 1, 0])])
    s.groupby(pd.Grouper(level=0))
    s.groupby([pd.Grouper(level=0), pd.Grouper(level=0)])


def test_types_groupby_methods() -> None:
    s = pd.Series([4, 2, 1, 8], index=["a", "b", "a", "b"], dtype=int)
    check_series(
        assert_type(s.groupby(level=0).sum(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )
    check_series(
        assert_type(s.groupby(level=0).prod(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )
    check_series(
        assert_type(s.groupby(level=0).sem(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.groupby(level=0).std(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.groupby(level=0).var(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.groupby(level=0).tail(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )
    check_series(
        assert_type(s.groupby(level=0).unique(), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )
    check_series(
        assert_type(s.groupby(level=0).idxmax(), "pd.Series[Any, DtypeObj]"),
        pd.StringDtype,
    )
    check_series(
        assert_type(s.groupby(level=0).idxmin(), "pd.Series[Any, DtypeObj]"),
        pd.StringDtype,
    )

    s2 = pd.Series(["w", "x", "y", "z"], index=[3, 4, 3, 4], dtype=str)
    check_series(
        assert_type(s2.groupby(level=0).count(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s.sum(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.prod(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]
        s.std(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.var(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.sem(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]
        s.skew(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]
        s.kurt(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]
        s.kurtosis(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]
        s.product(0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]


def test_groupby_result() -> None:
    # GH 142
    # since there are no columns in a Series, groupby name only works
    # with a named index, we use a MultiIndex, so we can group by more
    # than one level and test the non-scalar case
    multi_index = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (1, 0)], names=["a", "b"])
    s = pd.Series([0, 1, 2], index=multi_index, dtype=int)
    iterator = s.groupby(["a", "b"]).__iter__()
    assert_type(
        iterator, "Iterator[tuple[tuple[Hashable, ...], pd.Series[int, DtypeObj]]]"
    )
    index, value = next(iterator)
    assert_type((index, value), "tuple[tuple[Hashable, ...], pd.Series[int, DtypeObj]]")

    check(assert_type(index, tuple[Hashable, ...]), tuple, int)

    check_series(
        assert_type(value, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )

    iterator2 = s.groupby("a").__iter__()
    assert_type(iterator2, "Iterator[tuple[Scalar, pd.Series[int, DtypeObj]]]")
    index2, value2 = next(iterator2)
    assert_type((index2, value2), "tuple[Scalar, pd.Series[int, DtypeObj]]")

    check(assert_type(index2, Scalar), int)
    check_series(
        assert_type(value2, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # GH 674
    # grouping by pd.MultiIndex should always resolve to a tuple as well
    iterator3 = s.groupby(multi_index).__iter__()
    assert_type(
        iterator3, "Iterator[tuple[tuple[Hashable, ...], pd.Series[int, DtypeObj]]]"
    )
    index3, value3 = next(iterator3)
    assert_type(
        (index3, value3), "tuple[tuple[Hashable, ...], pd.Series[int, DtypeObj]]"
    )

    check(assert_type(index3, tuple[Hashable, ...]), tuple, int)
    check_series(
        assert_type(value3, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Explicit by=None
    iterator4 = s.groupby(None, level=0).__iter__()
    assert_type(iterator4, "Iterator[tuple[Scalar, pd.Series[int, DtypeObj]]]")
    index4, value4 = next(iterator4)
    assert_type((index4, value4), "tuple[Scalar, pd.Series[int, DtypeObj]]")

    check(assert_type(index4, Scalar), int)
    check_series(
        assert_type(value4, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Want to make sure these cases are differentiated
    for (_k1, _k2), _g in s.groupby(["a", "b"]):
        pass

    for _kk, _g in s.groupby("a"):
        pass

    for (_k1, _k2), _g in s.groupby(multi_index):
        pass


def test_groupby_result_for_scalar_indexes() -> None:
    # GH 674
    s = pd.Series([0, 1, 2], dtype=int)
    dates = pd.Series(
        [
            pd.Timestamp("2020-01-01"),
            pd.Timestamp("2020-01-15"),
            pd.Timestamp("2020-02-01"),
        ],
        dtype="datetime64[ns]",
    )

    period_index = pd.PeriodIndex(dates, freq="M")
    iterator = s.groupby(period_index).__iter__()
    assert_type(iterator, "Iterator[tuple[pd.Period, pd.Series[int, DtypeObj]]]")
    index, value = next(iterator)
    assert_type((index, value), "tuple[pd.Period, pd.Series[int, DtypeObj]]")

    check(assert_type(index, pd.Period), pd.Period)
    check_series(
        assert_type(value, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )

    dt_index = pd.DatetimeIndex(dates)
    iterator2 = s.groupby(dt_index).__iter__()
    assert_type(iterator2, "Iterator[tuple[pd.Timestamp, pd.Series[int, DtypeObj]]]")
    index2, value2 = next(iterator2)
    assert_type((index2, value2), "tuple[pd.Timestamp, pd.Series[int, DtypeObj]]")

    check(assert_type(index2, pd.Timestamp), pd.Timestamp)
    check_series(
        assert_type(value2, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    tdelta_index = pd.TimedeltaIndex(dates - pd.Timestamp("2020-01-01"))
    iterator3 = s.groupby(tdelta_index).__iter__()
    assert_type(iterator3, "Iterator[tuple[pd.Timedelta, pd.Series[int, DtypeObj]]]")
    index3, value3 = next(iterator3)
    assert_type((index3, value3), "tuple[pd.Timedelta, pd.Series[int, DtypeObj]]")

    check(assert_type(index3, pd.Timedelta), pd.Timedelta)
    check_series(
        assert_type(value3, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    intervals: list[pd.Interval[pd.Timestamp]] = [
        pd.Interval(date, date + pd.DateOffset(days=1), closed="left") for date in dates
    ]
    interval_index = pd.IntervalIndex(intervals)
    assert_type(interval_index, "pd.IntervalIndex[pd.Interval[pd.Timestamp]]")
    iterator4 = s.groupby(interval_index).__iter__()
    assert_type(
        iterator4,
        "Iterator[tuple[pd.Interval[pd.Timestamp], pd.Series[int, DtypeObj]]]",
    )
    index4, value4 = next(iterator4)
    assert_type(
        (index4, value4), "tuple[pd.Interval[pd.Timestamp], pd.Series[int, DtypeObj]]"
    )

    check(assert_type(index4, "pd.Interval[pd.Timestamp]"), pd.Interval)
    check_series(
        assert_type(value4, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    for _p, _g in s.groupby(period_index):
        pass

    for _dt, _g in s.groupby(dt_index):
        pass

    for _tdelta, _g in s.groupby(tdelta_index):
        pass

    for _interval, _g in s.groupby(interval_index):
        pass


def test_groupby_result_for_ambiguous_indexes() -> None:
    # GH 674
    s = pd.Series([0, 1, 2], index=["a", "b", "a"], dtype=int)
    # this will use pd.Index which is ambiguous
    iterator = s.groupby(s.index).__iter__()
    assert_type(iterator, "Iterator[tuple[Any, pd.Series[int, DtypeObj]]]")
    index, value = next(iterator)
    assert_type((index, value), "tuple[Any, pd.Series[int, DtypeObj]]")

    check(assert_type(index, Any), str)
    check_series(
        assert_type(value, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )

    # categorical indexes are also ambiguous
    categorical_index = pd.CategoricalIndex(s.index)
    iterator2 = s.groupby(categorical_index).__iter__()
    assert_type(iterator2, "Iterator[tuple[Any, pd.Series[int, DtypeObj]]]")
    index2, value2 = next(iterator2)
    check(assert_type((index2, value2), "tuple[Any, pd.Series[int, DtypeObj]]"), tuple)

    check(assert_type(index2, Any), str)
    check_series(
        assert_type(value2, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_groupby_agg() -> None:
    s = pd.Series([4, 2, 1, 8], index=["a", "b", "a", "b"])
    check_series(
        assert_type(s.groupby(level=0).agg("sum"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(
        assert_type(s.groupby(level=0).agg(["min", "sum"]), pd.DataFrame), pd.DataFrame
    )

    def sum_sr(s: pd.Series[int]) -> int:
        # type of `sum` not well inferred by mypy
        return s.sum()

    check_series(
        assert_type(s.groupby(level=0).agg(sum_sr), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(s.groupby(level=0).agg([min, sum]), pd.DataFrame), pd.DataFrame)

    gb = s.groupby(level=0)
    check(assert_type(gb.agg(lo="min", hi=max), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.agg(total=sum_sr), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.agg(lo="min", one=lambda _: 1), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.aggregate(None, lo="min"), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.agg(lo="min", engine="cython"), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(gb.agg("quantile", q=0.3), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        gb.agg(lo=("a", "min"))  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        gb.agg(lo=["min", "max"])  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_types_groupby_transform() -> None:
    s: pd.Series[int] = pd.Series([4, 2, 1, 8], index=["a", "b", "a", "b"])

    def transform_func(
        x: pd.Series[int], pos_arg: bool, kw_arg: str
    ) -> pd.Series[float]:
        return x / (2.0 if pos_arg else 1.0)

    check_series(
        assert_type(
            s.groupby(lambda x: x).transform(transform_func, True, kw_arg="foo"),
            "pd.Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(
            s.groupby(lambda x: x).transform(
                transform_func, True, engine="cython", kw_arg="foo"
            ),
            "pd.Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(
            s.groupby(lambda x: x).transform("mean"), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            s.groupby(lambda x: x).transform("first"), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Int64DType,
    )


def test_types_groupby_aggregate() -> None:
    s = pd.Series([4, 2, 1, 8], index=["a", "b", "a", "b"])
    check_series(
        assert_type(s.groupby(level=0).aggregate("sum"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(
        assert_type(s.groupby(level=0).aggregate(["min", "sum"]), pd.DataFrame),
        pd.DataFrame,
    )

    def func(s: pd.Series[int]) -> float:
        return s.astype(float).min()

    s = pd.Series([1, 2, 3, 4])
    check_series(
        assert_type(s.groupby([1, 1, 2, 2]).agg(func), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.groupby(level=0).aggregate(func), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(
            s.groupby(level=0).aggregate(func, engine="cython"),
            "pd.Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        np.floating,
    )

    # test below fails with mypy but pyright correctly sees it as pd.Series[float]
    # check(assert_type(s.groupby([1,1,2,2]).agg(lambda x: x.astype(float).min()), "pd.Series[float]"), pd.Series, float)
    def sum_sr(s: pd.Series[int]) -> int:
        # type of `sum` not well inferred by mypy
        return s.sum()

    check_series(
        assert_type(s.groupby(level=0).aggregate(sum_sr), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(
        assert_type(s.groupby(level=0).aggregate([min, sum]), pd.DataFrame),
        pd.DataFrame,
    )


# This added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_group_by_with_dropna_keyword() -> None:
    s = pd.Series([1, 2, 3, 3], index=["col1", "col2", "col3", np.nan])
    s.groupby(level=0, dropna=True).sum()
    s.groupby(level=0, dropna=False).sum()
    s.groupby(level=0).sum()


def test_types_groupby_iter() -> None:
    s = pd.Series([1, 1, 2], dtype=int)
    series_groupby = pd.Series([True, True, False], dtype=bool)
    first_group = next(iter(s.groupby(series_groupby)))
    check(
        assert_type(first_group[0], bool),
        bool,
    )
    check_series(
        assert_type(first_group[1], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_plot() -> None:
    s = pd.Series([0, 1, 1, 0, -10])
    if TYPE_CHECKING:  # skip pytest
        s.plot.hist()


def test_types_window() -> None:
    s = pd.Series([0, 1, 1, 0, 5, 1, -10])
    check(assert_type(s.expanding(), "Expanding[pd.Series[Any, DtypeObj]]"), Expanding)
    check(
        assert_type(s.rolling(2, center=True), "Rolling[pd.Series[Any, DtypeObj]]"),
        Rolling,
    )

    check(assert_type(s.rolling(2), "Rolling[pd.Series[Any, DtypeObj]]"), Rolling)

    check_series(
        assert_type(s.rolling(2).agg("sum"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(s.rolling(2).agg(["max", "min"]), pd.DataFrame),
        pd.DataFrame,
    )
    check_series(
        assert_type(s.rolling(2).agg(sum), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(s.rolling(2).agg([max, min]), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_cov() -> None:
    s1 = pd.Series([0, 1, 1, 0, 5, 1, -10])
    s2 = pd.Series([0, 2, 12, -4, 7, 9, 2])
    check(assert_type(s1.cov(s2), float), float)
    check(assert_type(s1.cov(s2, min_periods=1), float), float)
    # ddof param was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    check(assert_type(s1.cov(s2, ddof=2), float), float)


def test_update() -> None:
    s1 = pd.Series([0, 1, 1, 0, 5, 1, -10])
    s1.update(pd.Series([0, 2, 12]))
    # Series.update() accepting objects that can be coerced to a Series was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    s1.update([1, 2, -4, 3])
    if TYPE_CHECKING_INVALID_USAGE:
        s1.update([1, "b", "c", "d"])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
    s1.update({1: 9, 3: 4})


def test_to_markdown() -> None:
    pytest.importorskip("tabulate")
    s = pd.Series([0, 1, 1, 0, 5, 1, -10])
    check(assert_type(s.to_markdown(), str), str)
    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing 'buf' as a keyword argument to Series.to_markdown is deprecated",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check(assert_type(s.to_markdown(buf=None, mode="wt"), str), str)
    # index param was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    check(assert_type(s.to_markdown(index=False), str), str)


# compare() method added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_compare() -> None:
    s1 = pd.Series([0, 1, 1, 0, 5, 1, -10])
    s2 = pd.Series([0, 2, 12, -4, 7, 9, 2])
    check(assert_type(s1.compare(s2), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            s2.compare(s1, align_axis="columns", keep_shape=True, keep_equal=True),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_types_between() -> None:
    s1 = pd.Series([1, 2, 3])
    s2 = pd.Series([0, 1, 2])
    s3 = pd.Series([2, 3, 4])
    check_series(
        assert_type(s1.between(0, 2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s1.between([0, 1, 2], [2, 3, 4]), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s1.between(s2, s3), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )


def test_types_agg() -> None:
    s = pd.Series([1, 2, 3], index=["col1", "col2", "col3"])
    check(assert_type(s.agg("min"), int), np.integer)
    check_series(
        assert_type(s.agg(["min", "max"]), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.agg({"a": "min"}), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(s.agg("mean", axis=0), float), np.float64)
    check(assert_type(s.agg(min), int), int)
    check_series(
        assert_type(s.agg([min, max]), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.agg({0: min}), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.agg(x=max, y="min", z=np.mean), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )


def test_types_aggregate() -> None:
    s = pd.Series([1, 2, 3], index=["col1", "col2", "col3"])
    check(assert_type(s.aggregate("min"), int), np.integer)
    check_series(
        assert_type(s.aggregate(["min", "max"]), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.aggregate({"a": "min"}), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(s.aggregate(min), int), int)
    check_series(
        assert_type(s.aggregate([min, max]), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.aggregate({0: min}), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # aggregate resolves a string `func` via getattr, so the set of valid
    # strings is open-ended and not limited to reduction kernels.
    check(assert_type(s.aggregate("argmax"), int), np.integer)


def test_types_transform() -> None:
    s = pd.Series([1, 2, 3], index=["col1", "col2", "col3"])
    check_series(
        assert_type(s.transform("abs"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.transform(abs), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(s.transform(["abs", "sqrt"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.transform([abs, np.sqrt]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(s.transform({"col1": ["abs", "sqrt"]}), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(s.transform({"col1": [abs, np.sqrt]}), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(s.transform({"index": "abs"}), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.transform({"index": abs}), pd.DataFrame), pd.DataFrame)

    # transform resolves a string `func` via getattr, like aggregate, so
    # these are not restricted to a closed set of kernels.
    check_series(
        assert_type(s.transform("round"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.transform("clip"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_describe() -> None:
    s = pd.Series([1, 2, 3, np.datetime64("2000-01-01")])
    check_series(
        assert_type(s.describe(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )

    with pytest_warns_bounded(
        Pandas4Warning,
        match="arguments are deprecated for Series.describe",
        lower="3.1.0",
        upper="4.0.0",
    ):
        s.describe(percentiles=[0.5], include="all")

    with pytest_warns_bounded(
        Pandas4Warning,
        match="arguments are deprecated for Series.describe",
        lower="3.1.0",
        upper="4.0.0",
    ):
        s.describe(exclude=np.number)


def test_at_time() -> None:
    s = pd.Series([1, 2, 3], index=pd.date_range("2020", periods=3, freq="12h"))
    check_series(
        assert_type(s.at_time("12:00"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.at_time(datetime.time(12), axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.at_time("12:00", asof=False, axis=None), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_between_time() -> None:
    s = pd.Series([1, 2, 3], index=pd.date_range("2020", periods=3, freq="12h"))
    check_series(
        assert_type(s.between_time("00:00", "01:00"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.between_time(
                datetime.time(0), datetime.time(1), inclusive="left", axis="index"
            ),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.between_time("00:00", "01:00", axis=None), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_resample() -> None:
    s = pd.Series(range(9), index=pd.date_range("1/1/2000", periods=9, freq="min"))
    check_series(
        assert_type(s.resample("3min").sum(), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    # origin and offset params added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    s.resample("20min", origin="epoch", offset=pd.Timedelta(value=2, unit="minutes"))
    s.resample("20min", origin=datetime.datetime.now(), offset=datetime.timedelta(1))


# set_flags() method added in 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
def test_types_set_flags() -> None:
    check_series(
        assert_type(
            pd.Series([1, 2], index=["a", "b"]).set_flags(
                allows_duplicate_labels=False
            ),
            "pd.Series[int, np.dtype[np.int64]]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            pd.Series([3, 4], index=["a", "a"]).set_flags(allows_duplicate_labels=True),
            "pd.Series[int, np.dtype[np.int64]]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    pd.Series([5, 2], index=["a", "a"])


def test_types_eq() -> None:
    s1 = pd.Series([1, 2, 3])
    check_series(
        assert_type(s1 == 1, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )
    s2 = pd.Series([1, 2, 4])
    check_series(
        assert_type(s1 == s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )


def test_types_rename_axis() -> None:
    s = pd.Series([1, 2, 3])
    s.index.name = "a"

    # Rename index with `mapper`
    check_series(
        assert_type(s.rename_axis("A"), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(s.rename_axis(["A"]), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(s.rename_axis(None), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
    )

    # Rename index with `index`
    check_series(
        assert_type(s.rename_axis(index="A"), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(s.rename_axis(index=["A"]), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            s.rename_axis(index={"a": "A"}), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            s.rename_axis(
                index=lambda name: name.upper()  # pyright: ignore[reportUnknownMemberType] # pyrefly: ignore[unknown-attribute-access]
            ),
            "pd.Series[int, np.dtype[np.int64]]",
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(s.rename_axis(index=None), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s.rename_axis(columns="A")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_values() -> None:
    check(
        assert_type(
            pd.Series([1, 2, 3]).values, np_1darray | ExtensionArray | pd.Categorical
        ),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(
            pd.Series(list("aabc")).values, np_1darray | ExtensionArray | pd.Categorical
        ),
        BaseStringArray,
        str,
    )
    check(
        assert_type(
            pd.Series(list("aabc")).astype("category").values,
            np_1darray | ExtensionArray | pd.Categorical,
        ),
        pd.Categorical,
        str,
    )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="Series.values returning an ndarray that drops timezone",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(
                pd.Series(
                    pd.date_range("20130101", periods=3, tz="America/New_York")
                ).values,
                np_1darray | ExtensionArray | pd.Categorical,
            ),
            np_1darray,
            np.datetime64,
        )


def test_types_rename() -> None:
    # Scalar
    s1 = pd.Series([1, 2, 3]).rename("A")
    check_series(
        assert_type(s1, "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    # Hashable Sequence
    s2 = pd.Series([1, 2, 3]).rename(("A", "B"))
    check_series(
        assert_type(s2, "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Optional
    s3 = pd.Series([1, 2, 3]).rename(None)
    check_series(
        assert_type(s3, "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Functions
    def add1(x: int) -> int:
        return x + 1

    s4 = pd.Series([1, 2, 3]).rename(add1)
    check_series(
        assert_type(s4, "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Dictionary
    s5 = pd.Series([1, 2, 3]).rename({1: 10})
    check_series(
        assert_type(s5, "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    # inplace
    with pytest_warns_inplace_pandas4("Series"):
        check_series(
            assert_type(
                pd.Series([1, 2, 3]).rename("A", inplace=True),
                "pd.Series[int, np.dtype[np.int64]]",
            ),
            np.dtypes.Int64DType,
            np.integer,
        )
    with pytest_warns_inplace_pandas4("Series"):
        check(
            assert_type(pd.Series([1, 2, 3]).rename({1: 4, 2: 5}, inplace=True), None),
            type(None),
        )
    with pytest_warns_inplace_pandas4("Series"):
        check_series(
            assert_type(
                pd.Series([1, 2, 3]).rename(index=None, inplace=True),
                "pd.Series[int, np.dtype[np.int64]]",
            ),
            np.dtypes.Int64DType,
            np.integer,
        )
    with pytest_warns_inplace_pandas4("Series"):
        check(
            assert_type(
                pd.Series([1, 2, 3]).rename(lambda x: x**2, inplace=True), None
            ),
            type(None),
        )

    if TYPE_CHECKING_INVALID_USAGE:
        _s7 = pd.Series([1, 2, 3]).rename({1: [3, 4, 5]})  # type: ignore[dict-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-assignment] # ty: ignore[invalid-argument-type]
        # copy argument is deprecated from 3.0
        _s8 = pd.Series([1, 2, 3]).rename("A", copy=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_ne() -> None:
    s1 = pd.Series([1, 2, 3])
    s2 = pd.Series([1, 2, 4])
    check_series(
        assert_type(s1 != s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool
    )


def test_types_ewm() -> None:
    s1 = pd.Series([1, 2, 3])
    check(
        assert_type(
            s1.ewm(com=0.3, min_periods=0, adjust=False, ignore_na=True),
            "ExponentialMovingWindow[pd.Series[Any, DtypeObj]]",
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            s1.ewm(com=0.3, min_periods=0, adjust=False, ignore_na=True),
            "ExponentialMovingWindow[pd.Series[Any, DtypeObj]]",
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            s1.ewm(alpha=0.4), "ExponentialMovingWindow[pd.Series[Any, DtypeObj]]"
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            s1.ewm(span=1.6), "ExponentialMovingWindow[pd.Series[Any, DtypeObj]]"
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            s1.ewm(halflife=0.7), "ExponentialMovingWindow[pd.Series[Any, DtypeObj]]"
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            s1.ewm(com=0.3, min_periods=0, adjust=False, ignore_na=True),
            "ExponentialMovingWindow[pd.Series[Any, DtypeObj]]",
        ),
        ExponentialMovingWindow,
    )


def test_types_astype() -> None:
    s1 = pd.Series([1, 2, 8, 9])
    check_series(
        assert_type(s1.astype("int32"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.int32,
    )

    df = pd.DataFrame({"A": s1})
    s2 = df["A"]
    check_series(
        assert_type(
            s2.astype("category"), "pd.Series[pd.CategoricalDtype[Any], DtypeObj]"
        ),
        pd.CategoricalDtype,
        np.int64,
    )

    s3 = pd.Series(pd.Series([1, 2, 3, 1, 3]), dtype="category")
    check_series(
        assert_type(s3, "pd.Series[pd.CategoricalDtype[int], DtypeObj]"),
        pd.CategoricalDtype,
        np.int64,
    )

    s4 = pd.Series(pd.Index([1, 2, 3, 1, 3]), dtype="category")
    check_series(
        assert_type(s4, "pd.Series[pd.CategoricalDtype[int], DtypeObj]"),
        pd.CategoricalDtype,
        np.int64,
    )


def test_types_dot() -> None:
    """Test typing of multiplication methods (dot and @) for Series."""
    s1 = pd.Series([0, 1, 2, 3])
    s2 = pd.Series([-1, 2, -3, 4])
    df1 = pd.DataFrame([[0, 1], [-2, 3], [4, -5], [6, 7]])
    n1 = np.array([[0, 1], [1, 2], [-1, -1], [2, 0]])
    check(assert_type(s1.dot(s2), Any), np.int64)
    check_series(
        assert_type(s1.dot(df1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int64,
    )
    check(assert_type(s1.dot(np.ones(4)), Any), np.float64)
    check(assert_type(s1.dot(np.eye(4)), np_1darray), np_1darray)
    check(assert_type(s1.dot(n1), Any), np_1darray_int64)
    check(assert_type(s1 @ s2, Any), np.int64)
    check_series(
        assert_type(s1 @ df1, "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int64,
    )
    check(assert_type(s1 @ np.ones(4), Any), np.float64)
    check(assert_type(s1 @ np.eye(4), np_1darray), np_1darray)
    check(assert_type(s1 @ n1, Any), np_1darray_int64)
    check(assert_type([0, 1, 2, 3] @ s1, Any), np.int64)
    check(assert_type([[0, 1, 2, 3], [4, 5, 6, 7]] @ s1, np_1darray), np_1darray)


def test_series_min_max_sub_axis() -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [5, 4, 3, 2, 1]})
    check_series(
        assert_type(df.min(axis=1), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(df.max(axis=1), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )


def test_reset_index() -> None:
    s = pd.Series(
        [1, 2, 3, 4],
        index=pd.MultiIndex.from_product([["a", "b"], ["c", "d"]], names=["ab", "cd"]),
    )
    r1 = s.reset_index()
    check(assert_type(r1, pd.DataFrame), pd.DataFrame)
    r2 = s.reset_index(["ab"])
    check(assert_type(r2, pd.DataFrame), pd.DataFrame)
    r3 = s.reset_index("ab")
    check(assert_type(r3, pd.DataFrame), pd.DataFrame)
    r4 = s.reset_index(drop=True)
    check_series(
        assert_type(r4, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    r5 = s.reset_index(["ab"], drop=True)
    check_series(
        assert_type(r5, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    r6 = s.reset_index(["ab"], drop=True, allow_duplicates=True)
    check_series(
        assert_type(r6, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    with pytest_warns_inplace_pandas4("Series"):
        assert assert_type(s.reset_index(inplace=True, drop=True), None) is None


def test_series_dtype() -> None:
    s = pd.Series(["abc", "def"], dtype=str)
    check_series(assert_type(s, "pd.Series[str, DtypeObj]"), pd.StringDtype, str)


def test_types_replace() -> None:
    # GH 44
    s = pd.Series([1, 2, 3])
    check_series(
        assert_type(s.replace(1, 2), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.replace(1, 2, inplace=False), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.replace(1, 2, inplace=True), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_series_replace() -> None:
    s = check_series(
        assert_type(
            pd.Series(["a", "ab", "ba"], name="col1"), "pd.Series[str, DtypeObj]"
        ),
        pd.StringDtype,
        str,
    )
    pattern = re.compile(r"^a.*")
    replace_dict = {"a": "b"}
    check_series(
        assert_type(s.replace("a", "x"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(pattern, "x"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace({"a": "z"}), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(replace_dict), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    # pandas-dev/pandas-stubs#1861
    check_series(
        assert_type(s.replace({"": pd.NA}), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    # TODO: https://github.com/facebook/pyrefly/issues/4913
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            s.replace(pd.Series({"a": "z"})), "pd.Series[str, DtypeObj]"
        ),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace({pattern: "z"}, regex=True), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(["a"], ["x"]), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(
            s.replace([pattern], ["x"], regex=True), "pd.Series[str, DtypeObj]"
        ),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(r"^a.*", "x", regex=True), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(value="x", regex=r"^a.*"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(value="x", regex=[r"^a.*"]), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(value="x", regex=pattern), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(value="x", regex=[pattern]), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(regex={"a": "x"}), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(s.replace(regex=pd.Series({"a": "x"})), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    s_i = pd.Series([1])
    check_series(
        assert_type(s_i.replace({1: 2}), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s.replace({"1": "2"}, regex={"1": "2"})  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_cat_accessor() -> None:
    # GH 43
    s: pd.Series[str] = pd.Series(
        pd.Categorical(["a", "b", "a"], categories=["a", "b"])
    )
    check_series(
        assert_type(s.cat.codes, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int8DType,
        np.int8,
    )

    ser = pd.Series([1, 2, 3], name="A").astype("category")
    check_series(
        assert_type(
            ser.cat.set_categories([1, 2, 3]),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
        np.integer,
    )
    check_series(
        assert_type(
            ser.cat.reorder_categories([2, 3, 1], ordered=True),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
        np.integer,
    )
    check_series(
        assert_type(
            ser.cat.rename_categories([1, 2, 3]),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
        np.integer,
    )
    check_series(
        assert_type(
            ser.cat.remove_unused_categories(),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
        np.integer,
    )
    check_series(
        assert_type(
            ser.cat.remove_categories([2]),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
        np.integer,
    )
    check_series(
        assert_type(
            ser.cat.remove_categories(2),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
    )
    check_series(
        assert_type(
            ser.cat.remove_categories(pd.Index([2])),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
    )
    check_series(
        assert_type(
            ser.cat.reorder_categories(pd.Index([3, 2, 1])),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
    )
    check_series(
        assert_type(
            ser.cat.reorder_categories(pd.Series([3, 2, 1])),
            "pd.Series[pd.CategoricalDtype[int], DtypeObj]",
        ),
        pd.CategoricalDtype,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        # the new order and the removals must have the categories' type
        str_index = pd.Index(["a", "b", "c"])
        ser.cat.reorder_categories(str_index)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        ser.cat.remove_categories(str_index)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
    check_series(
        assert_type(
            ser.cat.add_categories([4]), "pd.Series[pd.CategoricalDtype[int], DtypeObj]"
        ),
        pd.CategoricalDtype,
        np.integer,
    )
    check_series(
        assert_type(
            ser.cat.as_ordered(), "pd.Series[pd.CategoricalDtype[int], DtypeObj]"
        ),
        pd.CategoricalDtype,
        np.integer,
    )
    check_series(
        assert_type(
            ser.cat.as_unordered(), "pd.Series[pd.CategoricalDtype[int], DtypeObj]"
        ),
        pd.CategoricalDtype,
        np.integer,
    )


def test_cat_ctor_values() -> None:
    check(
        assert_type(pd.Categorical(["a", "b", "a"]), "pd.Categorical[str]"),
        pd.Categorical,
    )
    # GH 95
    check(
        assert_type(pd.Categorical(pd.Series(["a", "b", "a"])), "pd.Categorical[str]"),
        pd.Categorical,
    )
    s = ["a", "b", "a"]
    check(assert_type(pd.Categorical(s), "pd.Categorical[str]"), pd.Categorical)
    # GH 107
    # TODO: remove the ignore astral-sh/ty#4366
    check(
        assert_type(  # ty: ignore[type-assertion-failure]
            pd.Categorical([1, 2, 3, 1, 1]), "pd.Categorical[int]"
        ),
        pd.Categorical,
    )


def test_take() -> None:
    s = pd.Series(np.arange(10), name="a")
    check_series(
        assert_type(s.take([0, 1]), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(s.take([np.int64(0), np.int64(1)]), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(s.take(np.array([0, 1])), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )


def test_types_iter() -> None:
    s = pd.Series([1, 2, 3], dtype=int)
    _iterable: Iterable[int] = s
    check(assert_type(iter(s), Iterator[int]), Iterator, int)
    check(assert_type(next(iter(s)), int), int)


def test_types_to_list() -> None:
    s = pd.Series(["a", "b", "c"], dtype=str)
    check(assert_type(s.tolist(), list[str]), list, str)
    check(assert_type(s.to_list(), list[str]), list, str)


def test_types_to_dict() -> None:
    s = pd.Series(["a", "b", "c"], dtype=str)
    assert_type(s.to_dict(), dict[Hashable, str])


def test_categorical_codes() -> None:
    # GH-111
    cat = pd.Categorical(["a", "b", "a"])
    check(assert_type(cat.codes, np_1darray[np.signedinteger]), np_1darray[np.int8])

    sr_int = pd.Series([1], dtype="category")
    check_series(
        assert_type(sr_int, "pd.Series[pd.CategoricalDtype[int], DtypeObj]"),
        pd.CategoricalDtype,
        np.integer,
    )

    sr_str = pd.Series(["a", "b"], dtype="category")
    check_series(
        assert_type(sr_str, "pd.Series[pd.CategoricalDtype[str], DtypeObj]"),
        pd.CategoricalDtype,
        str,
    )

    sr_float = pd.Series([1.0, 2.0], dtype="category")
    check_series(
        assert_type(sr_float, "pd.Series[pd.CategoricalDtype[float], DtypeObj]"),
        pd.CategoricalDtype,
        float,
    )


def test_resample() -> None:
    # GH 181
    N = 10
    index = pd.date_range("1/1/2000", periods=N, freq="min")
    x = list(range(N))
    s = pd.Series(x, index=index, dtype=float)
    check_series(
        assert_type(s.resample("2min").std(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").var(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").quantile(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").sum(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").prod(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").min(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").max(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").first(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").last(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").mean(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").sem(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(s.resample("2min").median(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(assert_type(s.resample("2min").ohlc(), pd.DataFrame), pd.DataFrame)


def test_squeeze() -> None:
    s1 = pd.Series([1, 2, 3])
    check_series(
        assert_type(s1.squeeze(), "pd.Series[int, DtypeObj] | Scalar"),
        np.dtypes.Int64DType,
        np.integer,
    )
    s2 = pd.Series([1])
    check(assert_type(s2.squeeze(), "pd.Series[int, DtypeObj] | Scalar"), np.integer)


def test_to_xarray() -> None:
    s = pd.Series([1, 2])
    check(assert_type(s.to_xarray(), xr.DataArray), xr.DataArray)


def test_neg() -> None:
    # GH 253
    sr = pd.Series([1, 2, 3])
    sr_int = pd.Series([1, 2, 3], dtype=int)
    check_series(
        assert_type(-sr, "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(-sr_int, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_getattr() -> None:
    # GH 261
    series = pd.Series([1, 2, 3], index=["a", "b", "c"], dtype=int)
    check(assert_type(series.a, int), np.integer)


def test_dtype_type() -> None:
    # GH 216
    s1 = pd.Series(["foo"], dtype="string")
    check(assert_type(s1.dtype, DtypeObj), ExtensionDtype)
    check(assert_type(s1.dtype.kind, _DTypeKind), str)

    s2 = pd.Series([1], dtype="Int64")
    check(assert_type(s2.dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(s2.dtype.kind, _DTypeKind), str)

    s3 = pd.Series([1, 2, 3])
    check(assert_type(s3.dtype, "np.dtype[np.int64]"), np.dtypes.Int64DType)
    check(assert_type(s3.dtype.kind, _DTypeKind), str)


def test_series_array() -> None:
    s = pd.Series([1, 2, 3])
    check(assert_type(s.__array__(), np_1darray), np_1darray, np.integer)
    check(assert_type(s.__array__("f8"), np_1darray), np_1darray, np.float64)
    check(
        assert_type(s.__array__(np.dtype(np.float64)), np_1darray),
        np_1darray,
        np.float64,
    )
    check(assert_type(s.__array__(copy=True), np_1darray), np_1darray, np.integer)
    check(assert_type(np.asarray(s, "f8"), np_ndarray), np_ndarray, np.float64)


def test_types_to_numpy() -> None:
    s = pd.Series(["a", "b", "c"], dtype=str)
    check(assert_type(s.to_numpy(), np_1darray_object), np_1darray_object)
    check(
        assert_type(s.to_numpy(dtype="str", copy=True), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(assert_type(s.to_numpy(na_value=0), np_1darray_object), np_1darray_object)
    check(
        assert_type(s.to_numpy(na_value=np.int32(4)), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(s.to_numpy(na_value=np.float16(4)), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(s.to_numpy(na_value=np.complex128(4, 7)), np_1darray_object),
        np_1darray_object,
    )

    check(assert_type(pd.Series().to_numpy(), np_1darray), np_1darray)

    check(
        assert_type(
            pd.Series(np.empty(0, np.dtype("f8"))).to_numpy(dtype=np.dtype("f8")),
            np_1darray[np.float64],
        ),
        np_1darray[
            np.float64
        ],  # don't add subclass check after this since it is done here
    )

    s_str = pd.Series(["a", "b", "c"], dtype=str)
    check(assert_type(s_str.to_numpy(), np_1darray_object), np_1darray_object)

    s_bytes = pd.Series(["a", "b", "c"]).astype(bytes)
    check(assert_type(s_bytes.to_numpy(), np_1darray_bytes), np_1darray, np.bytes_)

    s_bool = pd.Series([True, False])
    check(assert_type(s_bool.to_numpy(), np_1darray_bool), np_1darray_bool, np.bool_)

    s_int = pd.Series([2, 3, 4])
    check(assert_type(s_int.to_numpy(), np_1darray_anyint), np_1darray, np.integer)

    s_float = pd.Series([2.0, 3.54, 4.84])
    check(
        assert_type(s_float.to_numpy(), np_1darray_float),
        np_1darray,
        np.floating,
    )

    s_complex = pd.Series([2.0 + 2j, 3.54 + 4j, 4.84])
    check(
        assert_type(s_complex.to_numpy(), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )

    dates = pd.Series(
        [
            pd.Timestamp("2020-01-01"),
            pd.Timestamp("2020-01-15"),
            pd.Timestamp("2020-02-01"),
        ],
        dtype="datetime64[ns]",
    )
    s_period = pd.PeriodIndex(dates, freq="M").to_series()
    check(assert_type(s_period.to_numpy(), np_1darray_object), np_1darray, pd.Period)

    s_interval = pd.Series(
        [
            pd.Interval(date, date + pd.DateOffset(days=1), closed="left")
            for date in dates
        ]
    )
    check(
        assert_type(s_interval.to_numpy(), np_1darray_object), np_1darray, pd.Interval
    )

    s_day = pd.Series([Day(1)])
    check(assert_type(s_day.to_numpy(), np_1darray_object), np_1darray, Day)

    s_date = pd.Series(pd.date_range(start="2017-01-01", end="2017-02-01"))
    check(
        assert_type(s_date.to_numpy(), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )

    s_timedelta = pd.Series(
        [pd.Timestamp.now().date(), pd.Timestamp.now().date()]
    ).diff()
    check(
        assert_type(s_timedelta.to_numpy(), np_1darray_td),
        np_1darray,
        np.timedelta64,
    )

    s_td_small = pd.Series(pd.to_timedelta([0, 1], unit="ns"))

    # --- Boolean ---
    check(
        assert_type(s_bool.to_numpy(dtype=bool), np_1darray_bool),
        np_1darray,
        np.bool_,
    )
    check(
        # TODO: python/mypy#21608
        assert_type(s_td_small.to_numpy(dtype=np.bool), np_1darray_bool),  # type: ignore[assert-type,unused-ignore]
        np_1darray,
        np.bool_,
    )
    check(
        # TODO: python/mypy#21608
        assert_type(s_td_small.to_numpy(dtype=np.bool_), np_1darray_bool),  # type: ignore[assert-type,unused-ignore]
        np_1darray,
        np.bool_,
    )
    check(
        assert_type(s_bool.to_numpy(dtype="bool"), np_1darray_bool),
        np_1darray,
        np.bool_,
    )
    check(
        assert_type(s_period.to_numpy(dtype="bool_"), np_1darray_bool),
        np_1darray,
        np.bool_,
    )
    check(
        assert_type(s_bool.to_numpy(dtype="?"), np_1darray_bool),
        np_1darray,
        np.bool_,
    )
    check(
        assert_type(s_bool.to_numpy(dtype="b1"), np_1darray_bool),
        np_1darray,
        np.bool_,
    )

    # --- Signed integers ---
    check(
        assert_type(s_int.to_numpy(dtype=int), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_date.to_numpy(dtype=np.int8), np_1darray[np.int8]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_date.to_numpy(dtype=np.int16), np_1darray[np.int16]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_date.to_numpy(dtype=np.int32), np_1darray[np.int32]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_date.to_numpy(dtype=np.int64), np_1darray[np.int64]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_date.to_numpy(dtype="int"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="int8"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="i1"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="int16"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="i2"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="int32"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="i4"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="int64"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="i8"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    # Python 3.11 resolves NumPy 2.4, where ty incorrectly infers these
    # np.dtype(...) expressions as np.dtype[np.float64]. NumPy 2.5 fixes this.
    if sys.version_info >= (3, 12):  # NumPy >= 2.5 eliminates the ty errors
        check(
            assert_type(s_date.to_numpy(dtype=np.dtype("i8")), np_1darray[np.int64]),
            np_1darray,
            np.integer,
        )
    else:
        # TODO: reduce the double unused-ignore-comment when astral-sh/ty#2681 is resolved
        check(
            assert_type(
                s_date.to_numpy(dtype=np.dtype("i8")), np_1darray[np.int64]
            ),  # ty: ignore[type-assertion-failure,unused-ignore-comment,unused-ignore-comment]
            np_1darray,
            np.integer,
        )

    # --- Unsigned integers ---
    check(
        assert_type(s_td_small.to_numpy(dtype=np.uint8), np_1darray[np.uint8]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.uint16), np_1darray[np.uint16]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.uint32), np_1darray[np.uint32]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.uint64), np_1darray[np.uint64]),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="uint8"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="u1"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="uint16"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="u2"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="uint32"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="u4"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="uint64"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )
    check(
        assert_type(s_int.to_numpy(dtype="u8"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )

    # --- Floats ---
    check(
        assert_type(s_float.to_numpy(dtype=float), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.float16), np_1darray[np.float16]),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.float32), np_1darray[np.float32]),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_timedelta.to_numpy(dtype=np.float64), np_1darray[np.float64]),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_float.to_numpy(dtype="float"), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_float.to_numpy(dtype="float16"), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_float.to_numpy(dtype="f2"), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_float.to_numpy(dtype="float32"), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_float.to_numpy(dtype="f4"), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_timedelta.to_numpy(dtype="float64"), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_float.to_numpy(dtype="f8"), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(s_timedelta.to_numpy(dtype=np.dtype("f8")), np_1darray[np.float64]),
        np_1darray,
        np.floating,
    )

    # --- Complex ---
    check(
        assert_type(s_complex.to_numpy(dtype=complex), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.complex64), np_1darray[np.complex64]),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.complex128), np_1darray[np.complex128]
        ),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(s_complex.to_numpy(dtype="complex"), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="complex64"), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="c8"), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(s_timedelta.to_numpy(dtype="complex128"), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="c16"), np_1darray_complex),
        np_1darray,
        np.complexfloating,
    )

    # --- String ---
    check(
        assert_type(s_td_small.to_numpy(dtype=str), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.str_), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="str"), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(
        assert_type(s_timedelta.to_numpy(dtype="str_"), np_1darray_str),
        np_1darray,
        np.str_,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="U"), np_1darray_str),
        np_1darray,
        np.str_,
    )

    # --- Bytes ---
    check(
        assert_type(s_td_small.to_numpy(dtype=bytes), np_1darray_bytes),
        np_1darray,
        np.bytes_,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.bytes_), np_1darray_bytes),
        np_1darray,
        np.bytes_,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="bytes"), np_1darray_bytes),
        np_1darray,
        np.bytes_,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="bytes_"), np_1darray_bytes),
        np_1darray,
        np.bytes_,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="S"), np_1darray_bytes),
        np_1darray,
        np.bytes_,
    )

    # --- Object ---
    check(
        assert_type(s_td_small.to_numpy(dtype=object), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype=np.object_), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="object"), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(s_td_small.to_numpy(dtype="object_"), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(s_interval.to_numpy(dtype="O"), np_1darray_object),
        np_1darray_object,
        pd.Interval,
    )
    if sys.version_info >= (3, 12):  # NumPy >= 2.5 eliminates the ty errors
        check(
            assert_type(s_period.to_numpy(dtype=np.dtype("O")), np_1darray_object),
            np_1darray_object,
            pd.Period,
        )
    else:
        # TODO: reduce the double unused-ignore-comment when astral-sh/ty#2681 is resolved
        check(
            assert_type(
                s_period.to_numpy(dtype=np.dtype("O")), np_1darray_object
            ),  # ty: ignore[type-assertion-failure,unused-ignore-comment,unused-ignore-comment]
            np_1darray_object,
            pd.Period,
        )

    # np.dtypes signed int instances
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Int8DType()), np_1darray[np.int8]
        ),
        np_1darray,
        np.int8,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Int16DType()), np_1darray[np.int16]
        ),
        np_1darray,
        np.int16,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Int32DType()), np_1darray[np.int32]
        ),
        np_1darray,
        np.int32,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Int64DType()), np_1darray[np.int64]
        ),
        np_1darray,
        np.int64,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.IntDType()), np_1darray[np.intc]
        ),
        np_1darray,
        np.intc,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.LongDType()), np_1darray[np.long]
        ),
        np_1darray,
        np.long,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.LongLongDType()),
            np_1darray[np.longlong],
        ),
        np_1darray,
        np.longlong,
    )

    # np.dtypes unsigned int instances
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.UInt8DType()), np_1darray[np.uint8]
        ),
        np_1darray,
        np.uint8,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.UInt16DType()), np_1darray[np.uint16]
        ),
        np_1darray,
        np.uint16,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.UInt32DType()), np_1darray[np.uint32]
        ),
        np_1darray,
        np.uint32,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.UInt64DType()), np_1darray[np.uint64]
        ),
        np_1darray,
        np.uint64,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.UIntDType()), np_1darray[np.uintc]
        ),
        np_1darray,
        np.uintc,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.ULongDType()), np_1darray[np.ulong]
        ),
        np_1darray,
        np.ulong,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.ULongLongDType()),
            np_1darray[np.ulonglong],
        ),
        np_1darray,
        np.ulonglong,
    )

    # np.dtypes float instances
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Float16DType()), np_1darray[np.float16]
        ),
        np_1darray,
        np.float16,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Float32DType()), np_1darray[np.float32]
        ),
        np_1darray,
        np.float32,
    )
    check(
        assert_type(
            s_timedelta.to_numpy(dtype=np.dtypes.Float64DType()), np_1darray[np.float64]
        ),
        np_1darray,
        np.float64,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.LongDoubleDType()),
            np_1darray[np.longdouble],
        ),
        np_1darray,
        np.longdouble,
    )

    # np.dtypes complex instances
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Complex64DType()),
            np_1darray[np.complex64],
        ),
        np_1darray,
        np.complex64,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.Complex128DType()),
            np_1darray[np.complex128],
        ),
        np_1darray,
        np.complex128,
    )
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.CLongDoubleDType()),
            np_1darray[np.clongdouble],
        ),
        np_1darray,
        np.clongdouble,
    )

    # np.dtypes.BytesDType(size) — fixed-width bytes
    check(
        assert_type(
            s_td_small.to_numpy(dtype=np.dtypes.BytesDType(4)), np_1darray[np.bytes_]
        ),
        np_1darray,
        np.bytes_,
    )
    # np.dtypes.StrDType(size) — fixed-width unicode
    check(
        assert_type(s_td_small.to_numpy(dtype=np.dtypes.StrDType(4)), np_1darray_str),
        np_1darray,
        np.str_,
    )
    # DateTime64DType — parametric
    if sys.version_info >= (3, 12):  # NumPy >= 2.5 eliminates the ty errors
        check(
            assert_type(
                s_date.to_numpy(dtype=np.dtype("datetime64[ns]")), np_1darray_dt
            ),
            np_1darray,
            np.datetime64,
        )
    else:
        # TODO: reduce the double unused-ignore-comment when astral-sh/ty#2681 is resolved
        check(
            assert_type(
                s_date.to_numpy(dtype=np.dtype("datetime64[ns]")), np_1darray_dt
            ),  # ty: ignore[type-assertion-failure,unused-ignore-comment,unused-ignore-comment]
            np_1darray,
            np.datetime64,
        )
    check(
        assert_type(s_date.to_numpy(dtype="datetime64[ns]"), np_1darray_dt),
        np_1darray,
        np.datetime64,
    )
    # TimeDelta64DType — parametric
    if sys.version_info >= (3, 12):  # NumPy >= 2.5 eliminates the ty errors
        check(
            assert_type(
                s_td_small.to_numpy(dtype=np.dtype("timedelta64[ns]")), np_1darray_td
            ),
            np_1darray,
            np.timedelta64,
        )
    else:
        # TODO: reduce the double unused-ignore-comment when astral-sh/ty#2681 is resolved
        check(
            assert_type(
                s_td_small.to_numpy(dtype=np.dtype("timedelta64[ns]")), np_1darray_td
            ),  # ty: ignore[type-assertion-failure,unused-ignore-comment,unused-ignore-comment]
            np_1darray,
            np.timedelta64,
        )
    check(
        assert_type(s_td_small.to_numpy(dtype="timedelta64[ns]"), np_1darray_td),
        np_1darray,
        np.timedelta64,
    )

    # VoidDType — parametric, use np.dtype(...)
    if sys.version_info >= (3, 12):  # NumPy >= 2.5 eliminates the ty errors
        check(
            assert_type(
                s_td_small.to_numpy(dtype=np.dtype([("x", np.float64)])),
                np_1darray[np.void],
            ),
            np_1darray,
            np.void,
        )
    else:
        # TODO: reduce the double unused-ignore-comment when astral-sh/ty#2681 is resolved
        check(
            assert_type(
                s_td_small.to_numpy(dtype=np.dtype([("x", np.float64)])),
                np_1darray[np.void],
            ),  # ty: ignore[type-assertion-failure,unused-ignore-comment,unused-ignore-comment]
            np_1darray,
            np.void,
        )

    check(
        assert_type(pd.Series([1]).to_numpy(dtype="float64"), np_1darray_float),
        np_1darray,
        np.float64,
    )
    check(
        assert_type(
            pd.Series([1]).to_numpy(dtype=np.dtype("float64")), np_1darray[np.float64]
        ),
        np_1darray[np.float64],
    )
    check(
        assert_type(pd.Series([1.0]).to_numpy(dtype="int64"), np_1darray_anyint),
        np_1darray,
        np.int64,
    )
    check(
        assert_type(pd.Series([True]).to_numpy(dtype="int64"), np_1darray_anyint),
        np_1darray,
        np.int64,
    )
    check(
        assert_type(s_complex.to_numpy(dtype=object), np_1darray_object),
        np_1darray_object,
    )
    check(
        assert_type(s_bytes.to_numpy(dtype=object), np_1darray_object),
        np_1darray_object,
    )


def test_where() -> None:
    sr = pd.Series([1, 2, 3], dtype=int)

    def cond1(x: int) -> bool:
        return x % 2 == 0

    check_series(
        assert_type(sr.where(cond1, other=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )

    def cond2(x: pd.Series[int]) -> pd.Series[bool]:
        return x > 1

    check_series(
        assert_type(sr.where(cond2, other=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )

    cond3 = pd.Series([False, True, True])
    check_series(
        assert_type(sr.where(cond3, other=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )

    sr = pd.Series([1, 2, 3])
    check_series(
        assert_type(sr.where(sr > 1, 0.5), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )

    sr_n = pd.Series([1.0, 2.3, 3.5])
    check_series(
        assert_type(sr_n.where(sr > 1, 0), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_where_with_none() -> None:
    # https://github.com/vega/altair/issues/3961
    s = pd.Series([1.5, 2.6])
    check_series(
        assert_type(s.where(s > 1, None), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )


def test_bitwise_operators() -> None:
    s = pd.Series([1, 2, 3, 4], dtype=int)
    s2 = pd.Series([9, 10, 11, 12], dtype=int)
    # for issue #348 (bitwise operators on Series should support int)
    # The bitwise integers return platform-dependent numpy integers in the Series
    check_series(
        assert_type(s & 3, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(3 & s, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )

    check_series(
        assert_type(s | 3, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(3 | s, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )

    check_series(
        assert_type(s ^ 3, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(3 ^ s, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )

    check_series(
        assert_type(s & s2, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s2 & s, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s | s2, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s2 | s, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    check_series(
        assert_type(s ^ s2, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s2 ^ s, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s & [1, 2, 3, 4]  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = [1, 2, 3, 4] & s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _2 = s | [1, 2, 3, 4]  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _3 = [1, 2, 3, 4] | s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]

        _4 = s ^ [1, 2, 3, 4]  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _5 = [1, 2, 3, 4] ^ s  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_logical_operators() -> None:
    # GH 380
    df = pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4]})

    check_series(
        assert_type((df["a"] >= 2) & (df["b"] >= 2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type((df["a"] >= 2) | (df["b"] >= 2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type((df["a"] >= 2) ^ (df["b"] >= 2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type((df["a"] >= 2) & True, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type((df["a"] >= 2) | True, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type((df["a"] >= 2) ^ True, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(True & (df["a"] >= 2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(True | (df["a"] >= 2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(True ^ (df["a"] >= 2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = (df["a"] >= 2) & [True, False, True]  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = [True, False, True] & (df["a"] >= 2)  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = (df["a"] >= 2) | [True, False, True]  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _3 = [True, False, True] | (df["a"] >= 2)  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _4 = (df["a"] >= 2) ^ [True, False, True]  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _5 = [True, False, True] ^ (df["a"] >= 2)  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_AnyArrayLike_and_clip() -> None:
    ser = pd.Series([1, 2, 3])
    s1 = ser.clip(lower=ser)
    s2 = ser.clip(upper=ser)
    check_series(
        assert_type(s1, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(s2, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )


def test_pandera_generic() -> None:
    # GH 471

    class MySeries(pd.Series, Generic[T]):
        def __new__(cls, *args: Any, **kwargs: Any) -> MySeries[T]:
            return cast(MySeries[T], super().__new__(cls))

    def func() -> MySeries[float]:
        return MySeries[float]([1, 2, 3])

    result = func()
    assert result.iloc[1] == 2


def test_series_iloc_series_bool() -> None:
    """Check that Series.__getitem__ supports a Series of boolean."""
    sr = pd.Series([0, 1, 2])
    check_series(
        assert_type(
            sr.iloc[pd.Series([True, False, False])], "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_loc_str() -> None:
    """Test Series.loc for str and np.str_ types."""
    sr = pd.Series([1, 2, 3, 4], index=["a", "b", "c", "d"])

    check(assert_type(sr.loc["b"], int), np.integer)
    check_series(
        assert_type(sr.loc[["b"]], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(sr.loc[np.str_("a")], int), np.integer)
    check_series(
        assert_type(sr.loc[[np.str_("b")]], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_change_to_dict_return_type() -> None:
    id_ = [1, 2, 3]
    value = ["a", "b", "c"]
    df = pd.DataFrame(zip(id_, value), columns=["id", "value"])
    fd = df.set_index("id")["value"].to_dict()
    check(assert_type(fd, dict[Hashable, Any]), dict)


def test_astype_other() -> None:
    s = pd.Series([3, 4, 5])

    # Test incorrect Literal
    if TYPE_CHECKING_INVALID_USAGE:
        s.astype("foobar")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    # Test self-consistent with s.dtype (#747)
    # NOTE: https://github.com/python/typing/issues/801#issuecomment-1646171898
    check_series(
        assert_type(s.astype(s.dtype), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # test DecimalDtype
    orseries = pd.Series([Decimal(x) for x in [1, 2, 3]])
    newtype = DecimalDtype()
    decseries = orseries.astype(newtype)
    check_series(
        assert_type(decseries, "pd.Series[Any, DtypeObj]"),
        DecimalDtype,
        Decimal,
    )

    # Test non-literal string
    # NOTE: currently unsupported! Enable in future.
    # string: str = "int"  # not Literal!
    # check(assert_type(s.astype(string), pd.Series), pd.Series, np.integer)


def test_all_astype_args_tested() -> None:
    """Check that all relevant numpy type aliases are tested."""
    NUMPY_ALIASES: set[str] = set(np.sctypeDict)
    EXCLUDED_ALIASES = {
        "datetime64",
        "m",
        "m8",
        "timedelta64",
        "M",
        "M8",
        "object_",
        "object0",
        "a",  # deprecated in numpy 2.0
    }
    NON_NUMPY20_ALIASES = {
        "complex_",
        "unicode_",
        "uint0",
        "longfloat",
        "string_",
        "cfloat",
        "int0",
        "void0",
        "bytes0",
        "singlecomplex",
        "longcomplex",
        "bool8",
        "clongfloat",
        "str0",
        "float_",
        # Next 4 are excluded because results are incompatible between numpy 1.x
        # and 2.0, and it's not possible to do numpy version specific typing
        "long",
        "l",
        "ulong",
        "L",
    }
    TESTED_ASTYPE_ARGS = (
        ASTYPE_BOOL_ARGS
        | ASTYPE_INT_ARGS
        | ASTYPE_UINT_ARGS
        | ASTYPE_FLOAT_ARGS
        | ASTYPE_COMPLEX_ARGS
        | ASTYPE_TIMEDELTA_ARGS
        | ASTYPE_TIMESTAMP_ARGS
        | ASTYPE_BYTES_ARGS
        | ASTYPE_STRING_ARGS
        | ASTYPE_CATEGORICAL_ARGS
        | ASTYPE_OBJECT_ARGS
        | ASTYPE_VOID_ARGS
    )

    TESTED_ALIASES: set[str] = {
        arg for arg in TESTED_ASTYPE_ARGS if isinstance(arg, str)
    }
    UNTESTED_ALIASES = (
        NUMPY_ALIASES - TESTED_ALIASES - NON_NUMPY20_ALIASES
    ) - EXCLUDED_ALIASES
    assert not UNTESTED_ALIASES, f"{UNTESTED_ALIASES}"

    NUMPY_TYPES: set[type] = set(np.sctypeDict.values())
    EXCLUDED_TYPES: set[type] = {np.str_, np.object_, np.timedelta64, np.datetime64}
    TESTED_TYPES = set(TESTED_ASTYPE_ARGS.values())
    UNTESTED_TYPES = (NUMPY_TYPES - TESTED_TYPES) - EXCLUDED_TYPES
    assert not UNTESTED_TYPES, f"{UNTESTED_TYPES}"


def test_check_xs() -> None:
    s4 = pd.Series([1, 4])
    s4.xs(0, axis=0)
    check_series(
        assert_type(s4, "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s4.xs([0])  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s4.xs(0, axis=1)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_apply_set() -> None:
    series_of_lists: pd.Series = pd.Series(
        {"list1": [1, 2, 3], "list2": ["a", "b", "c"], "list3": [True, False, True]}
    )
    check_series(
        assert_type(series_of_lists.apply(set), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        set,
    )


def test_prefix_summix_axis() -> None:
    s = pd.Series([1, 2, 3, 4])
    check_series(
        assert_type(s.add_suffix("_item", axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.add_suffix("_item", axis="index"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.add_prefix("_item", axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.add_prefix("_item", axis="index"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        s.add_prefix("_item", axis=1)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        s.add_suffix("_item", axis="columns")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_convert_dtypes_convert_floating() -> None:
    df = pd.Series([1, 2, 3, 4])

    with pytest_warns_bounded(
        Pandas4Warning,
        match="convert_floating keyword in Series.convert_dtypes is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        dfn = df.convert_dtypes(convert_floating=False)
    check_series(
        assert_type(dfn, "pd.Series[int, np.dtype[np.int64]]"),
        pd.Int64Dtype,
        np.integer,
    )


def test_convert_dtypes_dtype_backend() -> None:
    s = pd.Series([1, 2, 3, 4])
    s1 = s.convert_dtypes(dtype_backend="numpy_nullable")
    check_series(
        assert_type(s1, "pd.Series[int, np.dtype[np.int64]]"), pd.Int64Dtype, np.integer
    )
    s2 = s.convert_dtypes(dtype_backend="pyarrow")
    check_series(
        assert_type(s2, "pd.Series[int, np.dtype[np.int64]]"), pd.ArrowDtype, int
    )


def test_apply_returns_none() -> None:
    # GH 557
    s = pd.Series([1, 2, 3])
    check_series(
        assert_type(s.apply(lambda _: None), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )


def test_to_json_mode() -> None:
    s = pd.Series([1, 2, 3, 4])
    result = s.to_json(orient="records", lines=True, mode="a")
    result1 = s.to_json(orient="split", mode="w")
    result2 = s.to_json(orient="table", mode="w")
    result4 = s.to_json(orient="records", mode="w")
    check(assert_type(result, str), str)
    check(assert_type(result1, str), str)
    check(assert_type(result2, str), str)
    check(assert_type(result4, str), str)
    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s.to_json(orient="records", lines=False, mode="a")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _1 = s.to_json(date_format="epoch")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_to_json_storage_options(tmp_path: Path) -> None:
    s = pd.Series([1, 2, 3, 4])
    path = tmp_path / "series.json"
    check(assert_type(s.to_json(path, storage_options={}), None), type(None))
    check(assert_type(s.to_json(storage_options=None), str), str)


def test_to_json_index_none(tmp_path: Path) -> None:
    s = pd.Series([1, 2], index=["a", "b"], name="x")
    path = tmp_path / "series.json"
    check(assert_type(s.to_json(index=None), str), str)
    check(assert_type(s.to_json(orient="split", index=None), str), str)
    check(assert_type(s.to_json(path, index=None), None), type(None))
    check(assert_type(s.to_json(orient="records", lines=True, index=None), str), str)


def test_interpolate() -> None:
    s = pd.Series(range(3))
    check_series(
        assert_type(s.interpolate(method="linear"), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.interpolate(method="linear", inplace=False), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.interpolate(method="linear", inplace=True), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_groupby_diff() -> None:
    # GH 658
    s = pd.Series([1.0, 2.0, 3.0, np.nan])
    check_series(
        assert_type(s.groupby(level=0).diff(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )


def test_to_string() -> None:
    # GH 720
    s = pd.Series([1])
    check(
        assert_type(
            s.to_string(
                index=False, header=False, length=False, dtype=False, name=False
            ),
            str,
        ),
        str,
    )


def test_series_to_string_float_fmt() -> None:
    """Test the different argument types for float_format."""
    sr = pd.Series(
        [2.304, 1.1, 3487392, 13.4732894237, 14.3, 18.0, 17.434, 19.3], name="values"
    )
    check(assert_type(sr.to_string(), str), str)

    def _formatter(x: float) -> str:
        return f"{x:.2f}"

    check(assert_type(sr.to_string(float_format=_formatter), str), str)
    check(
        assert_type(
            sr.to_string(float_format=EngFormatter(accuracy=2, use_eng_prefix=False)),
            str,
        ),
        str,
    )
    check(assert_type(sr.to_string(float_format="%.2f"), str), str)


def test_types_mask() -> None:
    s = pd.Series([1, 2, 3, 4, 5])

    # Test case with a boolean condition and a scalar value
    check_series(
        assert_type(s.mask(s > 3, 10), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    def cond(x: int) -> bool:
        return x % 2 == 0

    # Test case with a callable condition and a scalar value
    check_series(
        assert_type(s.mask(cond, 10), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Test case with a boolean condition and a callable
    def double(x: int) -> int:
        return x * 2

    check_series(
        assert_type(s.mask(s > 3, double), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Test cases with None and pd.NA as other
    check_series(
        assert_type(s.mask(s > 3, None), "pd.Series[int, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(s.mask(s > 3, pd.NA), "pd.Series[int, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )

    # check with a type for other that is wider than the series content
    check_series(
        assert_type(s.mask(s > 3, 3.5), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )


def test_rank() -> None:
    check_series(
        assert_type(pd.Series([1, 2]).rank(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )


def test_round() -> None:
    # GH 791
    check(assert_type(round(pd.DataFrame([])), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(round(pd.Series([1], dtype=int)), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
    )


def test_repeat() -> None:
    s = pd.Series([1, 2])
    check_series(
        assert_type(s.repeat(2), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.repeat([1, 2], axis=None), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        # pandas raises ValueError for any axis other than None
        s.repeat(2, axis=0)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(("c", "b"), [("a", True)])  # workaround astral-sh/ty#4363
def test_get(c: str, b: bool) -> None:
    s_int = pd.Series([1, 2, 3], index=[1, 2, 3])

    check(assert_type(s_int.get(1), int | None), np.int64)
    check(assert_type(s_int.get(99), int | None), type(None))
    check(assert_type(s_int.get(1, default=None), int | None), np.int64)
    check(assert_type(s_int.get(99, default=None), int | None), type(None))
    check(assert_type(s_int.get(1, default=2), int), np.int64)
    check(assert_type(s_int.get(99, default=c), int | str), str)

    s_str = pd.Series(list("abc"), index=list("abc"))

    check(assert_type(s_str.get("a"), str | None), str)
    check(assert_type(s_str.get("z"), str | None), type(None))
    check(assert_type(s_str.get("a", default=None), str | None), str)
    check(assert_type(s_str.get("z", default=None), str | None), type(None))
    check(assert_type(s_str.get("a", default="b"), str), str)
    check(assert_type(s_str.get("z", default=b), str | bool), bool)


def test_series_new_empty() -> None:
    # GH 826
    check_series(
        assert_type(pd.Series(), "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )


def test_series_mapping() -> None:
    # GH 831
    # TODO: https://github.com/facebook/pyrefly/issues/4913
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            pd.Series(
                {
                    pd.Timestamp(2023, 1, 2): "b",
                }
            ),
            "pd.Series[str, DtypeObj]",
        ),
        pd.StringDtype,
        str,
    )

    # TODO: https://github.com/facebook/pyrefly/issues/4913
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            pd.Series(
                {
                    ("a", "b"): "c",
                }
            ),
            "pd.Series[str, DtypeObj]",
        ),
        pd.StringDtype,
        str,
    )


def test_timestamp_series() -> None:
    series = pd.Series([pd.Timestamp(2024, 4, 4)])
    check_series(
        assert_type(series + YearEnd(0), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(series - YearEnd(0), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )


def test_pipe() -> None:
    ser = pd.Series(range(10))

    def first_arg_series(
        ser: pd.Series,
        positional_only: int,
        /,
        argument_1: list[float],
        argument_2: str,
        *,
        keyword_only: tuple[int, int],
    ) -> pd.Series:
        return ser

    check_series(
        assert_type(
            ser.pipe(
                first_arg_series, 1, [1.0, 2.0], argument_2="hi", keyword_only=(1, 2)
            ),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        ser.pipe(  # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            first_arg_series,
            "a",  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue]
            [1.0, 2.0],
            argument_2="hi",
            keyword_only=(1, 2),
        )
        ser.pipe(  # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            first_arg_series,
            1,
            [1.0, "b"],  # type: ignore[list-item] # pyright: ignore[reportArgumentType,reportCallIssue]
            argument_2="hi",
            keyword_only=(1, 2),
        )
        ser.pipe(  # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            first_arg_series,
            1,
            [1.0, 2.0],
            argument_2=11,  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue]
            keyword_only=(1, 2),
        )
        ser.pipe(  # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            first_arg_series,
            1,
            [1.0, 2.0],
            argument_2="hi",
            keyword_only=(1,),  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue]
        )
        ser.pipe(  # type: ignore[call-arg] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            first_arg_series,
            1,
            [1.0, 2.0],
            argument_3="hi",  # pyright: ignore[reportCallIssue]
            keyword_only=(1, 2),
        )
        ser.pipe(  # type: ignore[call-overload] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            first_arg_series,
            1,
            [1.0, 2.0],
            11,
            (1, 2),  # pyright: ignore[reportCallIssue]
        )
        ser.pipe(  # type: ignore[call-overload] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            first_arg_series,
            positional_only=1,  # pyright: ignore[reportCallIssue]
            argument_1=[1.0, 2.0],
            argument_2=11,
            keyword_only=(1, 2),
        )

    def first_arg_not_series(argument_1: int, ser: pd.Series) -> pd.Series:
        return ser

    check_series(
        assert_type(
            ser.pipe((first_arg_not_series, "ser"), 1), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Int64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        ser.pipe(  # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            (
                first_arg_not_series,  # type: ignore[arg-type]
                1,  # pyright: ignore[reportArgumentType,reportCallIssue]
            ),
            1,
        )
        ser.pipe(  # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            (
                1,  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue]
                "df",
            ),
            1,
        )


def test_series_apply() -> None:
    s = pd.Series(["A", "B", "AB"])
    check_series(
        assert_type(s.apply(tuple), "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )
    check_series(
        assert_type(s.apply(list), "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )
    check_series(
        assert_type(s.apply(set), "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )
    check_series(
        assert_type(s.apply(frozenset), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )


def test_diff() -> None:
    s = pd.Series([1, 1, 2, 3, 5, 8])
    # int -> float
    check_series(
        assert_type(s.diff(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    nullable_int = s.astype("Int64").diff()
    check(assert_type(nullable_int.dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(nullable_int.iloc[-1], int), np.int64)
    # unint -> float
    check_series(
        assert_type(s.astype(np.uint32).diff(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    # float -> float
    check_series(
        assert_type(s.astype(float).diff(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    # datetime.date -> timeDelta
    check_series(
        assert_type(
            pd.Series(
                [datetime.datetime.now().date(), datetime.datetime.now().date()]
            ).diff(),
            "pd.Series[pd.Timedelta, DtypeObj]",
        ),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # timestamp -> timedelta
    times = pd.Series([pd.Timestamp(0), pd.Timestamp(1)])
    check_series(
        assert_type(times.diff(), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # timedelta -> timedelta64
    check_series(
        assert_type(
            pd.Series([pd.Timedelta(0), pd.Timedelta(1)]).diff(),
            "pd.Series[pd.Timedelta, DtypeObj]",
        ),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # period -> object
    check_series(
        assert_type(
            pd.Series(
                pd.period_range(start="2017-01-01", end="2017-02-01", freq="D")
            ).diff(),
            "pd.Series[BaseOffset, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
        BaseOffset,
        index_to_check_for_type=-1,
    )
    # bool -> Any
    check_series(
        assert_type(
            pd.Series([True, True, False, False, True]).diff(),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
        bool,
        index_to_check_for_type=-1,
    )
    # nullable bool -> nullable bool
    nullable_bool = pd.Series([True, True, False, False, True], dtype="boolean").diff()
    check(assert_type(nullable_bool.dtype, pd.BooleanDtype), pd.BooleanDtype)
    check(assert_type(nullable_bool.iloc[-1], bool), np.bool_)
    # Any -> Any
    s_o = s.astype(object)
    assert_type(s_o, "pd.Series[Any, DtypeObj]")
    # TODO: remove the ignore astral-sh/ty#4055
    check_series(
        assert_type(  # ty: ignore[type-assertion-failure]
            s_o.diff(),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
        float,
    )
    df = pd.DataFrame({"a": range(4), "b": pd.date_range("2026-01-30", "2026-02-02")})
    # TODO: remove the ignore astral-sh/ty#4055
    check_series(
        assert_type(  # ty: ignore[type-assertion-failure]
            df["a"].diff(),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        float,
    )
    # TODO: remove the ignore astral-sh/ty#4055
    check_series(
        assert_type(  # ty: ignore[type-assertion-failure]
            df["b"].diff(),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
        index_to_check_for_type=-1,
    )
    # complex -> complex
    check_series(
        assert_type(s.astype(complex).diff(), "pd.Series[complex, DtypeObj]"),
        np.dtypes.Complex128DType,
        complex,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # bytes -> numpy.core._exceptions._UFuncNoLoopError: ufunc 'subtract' did not contain a loop with signature matching types (dtype('S21'), dtype('S21')) -> None
        pd.Series([1, 1, 2, 3, 5, 8]).astype(bytes).diff()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        # dtype -> TypeError: unsupported operand type(s) for -: 'type' and 'type'
        pd.Series([str, int, bool]).diff()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        # str -> TypeError: unsupported operand type(s) for -: 'str' and 'str'
        pd.Series(["a", "b"]).diff()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        def _diff_invalid0() -> None:  # pyright: ignore[reportUnusedFunction]
            # interval -> TypeError: IntervalArray has no 'diff' method. Convert to a suitable dtype prior to calling 'diff'.
            assert_type(pd.Series([pd.Interval(0, 2), pd.Interval(1, 4)]).diff(), Never)


def test_operator_constistency() -> None:
    # created for #748
    s = pd.Series([1, 2, 3])
    check_series(
        assert_type(s * np.timedelta64(1, "s"), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(np.timedelta64(1, "s") * s, "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(s.mul(np.timedelta64(1, "s")), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(
            s.rmul(np.timedelta64(1, "s")), "pd.Series[pd.Timedelta, DtypeObj]"
        ),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_map() -> None:
    s = pd.Series([1, 2, 3])

    mapping = {1: "a", 2: "b", 3: "c"}
    check_series(
        assert_type(s.map(mapping, na_action="ignore"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    def to_str(x: int) -> str:
        return str(x)

    check_series(
        assert_type(s.map(to_str, na_action="ignore"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    series = pd.Series(["a", "b", "c"])
    check_series(
        assert_type(s.map(series, na_action="ignore"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    unknown_series = pd.Series([1, 0, None])
    check_series(
        # pyrefly now infers Series[bool | None] here (mypy/pyright still infer
        # Series[Any], matching pd.Series below)
        assert_type(  # pyrefly: ignore[assert-type]
            unknown_series.map({1: True, 0: False, None: None}),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
    )


def test_map_na() -> None:
    s = pd.Series([1, pd.NA, 3])

    mapping = {1: "a", 2: "b", 3: "c"}
    check_series(
        assert_type(s.map(mapping, na_action=None), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    user_dict = UserDict({1: "a", 2: "b", 3: "c"})
    check_series(
        assert_type(s.map(user_dict, na_action=None), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    def to_str_na(x: int | NAType) -> str | NAType:
        if isinstance(x, int):
            return str(x)
        return x

    check_series(
        assert_type(s.map(to_str_na, na_action=None), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    series = pd.Series(["a", "b", "c"])
    check_series(
        assert_type(s.map(series, na_action=None), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    sr = pd.Series([2, 4, 5])

    def func(x: int, y: int) -> int:
        return x + y

    check_series(
        assert_type(sr.map(func, na_action="ignore", y=2), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_map_engine() -> None:
    s: pd.Series[int] = pd.Series([1, 2, 3])

    def to_str(x: int) -> str:
        return str(x)

    # engine=None with na_action="ignore": func takes S1, returns S2
    check_series(
        assert_type(
            s.map(to_str, na_action="ignore", engine=None), "pd.Series[str, DtypeObj]"
        ),
        pd.StringDtype,
        str,
    )

    # engine=None with na_action=None: func must handle NAType
    def nullable_to_str(x: int | NAType) -> str | NAType:
        return str(x) if isinstance(x, int) else x

    check_series(
        assert_type(
            s.map(nullable_to_str, na_action=None, engine=None),
            "pd.Series[str, DtypeObj]",
        ),
        pd.StringDtype,
        str,
    )

    # Mapping/Series: engine must be None (omitted or explicit)
    mapping = {1: "a", 2: "b", 3: "c"}
    check_series(
        assert_type(s.map(mapping, engine=None), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    if TYPE_CHECKING:
        # engine accepts any callable (e.g. a JIT decorator like numba.jit).
        # Cannot be tested at runtime: pandas validates __pandas_udf__ on the engine.
        def jit_decorator(f: Callable[..., Any]) -> Callable[..., Any]:
            return f

        assert_type(
            s.map(to_str, na_action="ignore", engine=jit_decorator),
            "pd.Series[str, DtypeObj]",
        )


def test_case_when() -> None:
    c = pd.Series([6, 7, 8, 9], name="c")
    a = pd.Series([0, 0, 1, 2])
    b = pd.Series([0, 3, 4, 5])

    c0 = [(a.gt(0), a), (b.gt(0), b)]
    check_series(
        assert_type(c.case_when(c0), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )

    def foo_factory(
        thresh: int,
    ) -> Callable[[pd.Series], pd.Series[bool] | np_1darray_bool]:
        def foo(s: pd.Series) -> pd.Series[bool] | np_1darray_bool:
            return s >= thresh

        return foo

    c1 = [(foo_factory(2), a), (foo_factory(0), b)]
    check_series(
        assert_type(c.case_when(c1), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )


def test_series_unique_timestamp() -> None:
    """Test type return of Series.unique on Series[datetime64[ns]]."""
    sr = pd.Series(pd.bdate_range("2023-10-10", "2023-10-15"))
    check(assert_type(sr.unique(), DatetimeArray), DatetimeArray)


def test_series_unique_timedelta() -> None:
    """Test type return of Series.unique on Series[timedeta64[ns]]."""
    sr = pd.Series([pd.Timedelta("1 days"), pd.Timedelta("3 days")])
    check(assert_type(sr.unique(), TimedeltaArray), TimedeltaArray)


def test_apply_dateoffset() -> None:
    # GH 454
    months = [1, 2, 3]
    s = pd.Series(months)
    check_series(
        assert_type(
            s.apply(lambda x: pd.DateOffset(months=x)),
            "pd.Series[BaseOffset, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
        pd.DateOffset,
    )


def test_series_typed_dict() -> None:
    """Test that no error is raised when constructing a series from a typed dict."""

    class MyDict(TypedDict):
        a: str
        b: str

    my_dict = MyDict(a="", b="")
    sr = pd.Series(my_dict)
    check_series(assert_type(sr, "pd.Series[Any, DtypeObj]"), pd.StringDtype)


def test_series_empty_dtype() -> None:
    """Test for the creation of a Series from an empty list GH571 to map to a Series."""
    new_tab = []  # type: ignore[var-annotated]
    check_series(
        assert_type(pd.Series(new_tab), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )
    check_series(
        assert_type(pd.Series([]), "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )
    # ensure that an empty string does not get matched to Sequence[Never]
    check_series(assert_type(pd.Series(""), "pd.Series[str, DtypeObj]"), pd.StringDtype)
    check_series(
        assert_type(pd.Series("", dtype=str), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
    )
    check_series(
        assert_type(pd.Series("", dtype="string"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
    )
    check_series(
        assert_type(
            pd.Series("", dtype="category"),
            "pd.Series[pd.CategoricalDtype[str], DtypeObj]",
        ),
        pd.CategoricalDtype,
    )


def test_series_bool_fails() -> None:
    # GH 663
    s = pd.Series([1, 2, 3])

    try:
        # We want the type checker to tell us the next line is invalid
        # mypy doesn't seem to figure that out, but pyright does
        if s == "foo":  # pyright: ignore[reportGeneralTypeIssues]
            # Next line is unreachable.
            _a = s[0]
            raise AssertionError
    except ValueError:
        pass


def test_series_from_dict_views() -> None:
    # GH 812
    d = {"a": 1, "b": 2}
    check_series(
        assert_type(pd.Series(d.keys()), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(pd.Series(d.values()), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_series_keys_type() -> None:
    # GH 1101
    s = pd.Series([1, 2, 3])
    check(assert_type(s.keys(), pd.Index), pd.Index)


def test_series_int_float() -> None:
    # pyright infers mixtures of int and float in a list as list[int | float]
    check_series(
        assert_type(pd.Series([1, 2, 3]), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(pd.Series([1.0, 2.0, 3.0]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(pd.Series([1, 2.0, 3]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.float64,
    )


def test_series_reindex() -> None:
    """Test Series.reindex without any arguments and with tolerance."""
    s = pd.Series([1, 2, 3], index=[0, 1, 2])
    check_series(
        assert_type(s.reindex([2, 1, 0]), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            s.reindex([2, 1, 0], method="backfill", tolerance=1),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    sr = pd.Series([1, 2], pd.to_datetime(["2023-01-01", "2023-01-02"]))
    check_series(
        assert_type(
            sr.reindex(
                index=pd.to_datetime(["2023-01-02", "2023-01-03"]),
                method="ffill",
                tolerance=pd.Timedelta("1D"),
            ),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        _0 = s.reindex([2, 1, 0], copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # only index can be passed positionally
        _1 = s.reindex([2, 1, 0], "ffill")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]


def test_series_reindex_like() -> None:
    s = pd.Series([1, 2, 3], index=[0, 1, 2])
    other = pd.Series([1, 2], index=[1, 0])
    check_series(
        assert_type(
            s.reindex_like(other),
            "pd.Series[int, np.dtype[np.int64]]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        _0 = s.reindex_like(other, copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        _1 = s.reindex_like(other, method="nearest", tolerance=[0.5, 0.2])  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_info() -> None:
    s = pd.Series()
    check(assert_type(s.info(verbose=True), None), type(None))
    check(assert_type(s.info(verbose=False), None), type(None))
    check(assert_type(s.info(verbose=None), None), type(None))
    check(assert_type(s.info(buf=io.StringIO()), None), type(None))
    check(assert_type(s.info(max_cols=None), None), type(None))
    check(
        assert_type(s.info(True, io.StringIO(), None, "deep", False), None), type(None)
    )
    check(assert_type(s.info(memory_usage=True), None), type(None))
    check(assert_type(s.info(memory_usage=False), None), type(None))
    check(assert_type(s.info(memory_usage="deep"), None), type(None))
    check(assert_type(s.info(memory_usage=None), None), type(None))
    check(assert_type(s.info(show_counts=True), None), type(None))
    check(assert_type(s.info(show_counts=False), None), type(None))
    check(assert_type(s.info(show_counts=None), None), type(None))

    if TYPE_CHECKING_INVALID_USAGE:
        s.info(max_cols=1)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_align() -> None:
    s0 = pd.Series(data={0: 1, 3: 3, 5: 5})
    s1 = pd.Series(data={0: 1, 2: 2})
    aligned_s0, aligned_s1 = s0.align(s1)
    check_series(
        assert_type(aligned_s0, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(aligned_s1, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )

    aligned_s0, aligned_s1 = s0.align(s1, fill_value=0, axis=0, level=0)
    check_series(
        assert_type(aligned_s0, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(aligned_s1, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s0.align(s1, fill_value=0, axis=0, level=0, copy=False)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_unknown() -> None:
    s = pd.Series(pd.NA)

    def foo(sf: pd.Series) -> None:
        pass

    foo(s)
    check_series(
        assert_type(s + pd.Series([1]), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )


def test_series_items() -> None:
    s = pd.Series(data=[1, 2, 3, 4], index=["cow", "coal", "coalesce", ""])
    check(assert_type(next(s.items()), tuple[Hashable, int]), tuple)
    check(assert_type(s.items(), Iterator[tuple[Hashable, int]]), Iterator)


def test_cumsum_timedelta() -> None:
    s = pd.Series(pd.to_timedelta([1, 2, 3], "h"))
    check_series(
        assert_type(s.cumsum(), "pd.Series[pd.Timedelta, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(pd.Timestamp(0) + s.cumsum(), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )


def test_series_unstack() -> None:
    df = pd.DataFrame([[1, 3, 5], [2, 4, 6]])
    s = df.transpose().stack([*range(df.index.nlevels)])
    check_series(
        assert_type(s, "pd.Series[Any, DtypeObj] | pd.DataFrame"), np.dtypes.Int64DType
    )
    check(
        assert_type(
            s.unstack([*range(s.index.nlevels // 2)]),
            "pd.Series[Any, DtypeObj] | pd.DataFrame",
        ),
        pd.DataFrame,
    )


def test_series_index_type() -> None:
    index = {"a": 3, "c": 4}
    lst = [1, 2]

    check_series(
        assert_type(pd.Series(lst, index=index), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            pd.Series([1, 2], index=index.keys()), "pd.Series[int, np.dtype[np.int64]]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        _t = pd.Series([1, 2], index="ab")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_timedelta_index_cumprod() -> None:
    dates = pd.Series(
        [
            pd.Timestamp("2020-01-01"),
            pd.Timestamp("2020-01-15"),
            pd.Timestamp("2020-02-01"),
        ],
        dtype="datetime64[ns]",
    )
    as_period_series = pd.Series(pd.PeriodIndex(dates, freq="M"))

    offset_series = as_period_series - as_period_series

    if TYPE_CHECKING_INVALID_USAGE:
        offset_series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        pd.Series([pd.Timedelta(0), pd.Timedelta(1)]).cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        pd.Series([pd.Timestamp("2024-04-29"), pd.Timestamp("2034-08-28")]).cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        as_period_series.cumprod()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_series_str_methods() -> None:
    """Test the returns of StringMethods match the type of the input series GH1149."""
    s_str = pd.Series(["a", "b"])
    check_series(assert_type(s_str, "pd.Series[str, DtypeObj]"), pd.StringDtype, str)
    check_series(
        assert_type(s_str.str.upper(), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check_series(
        assert_type(s_str.str.lower(), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )


def test_series_str_methods_iter() -> None:
    """Test that StringMethods are not iterable."""
    s_str = pd.Series(["a", "b"])
    if TYPE_CHECKING_INVALID_USAGE:

        def _sr_iter() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(s_str.str.__iter__(), Never)

        # TODO: improve the test when python/mypy#21027 is resolve
        def _sr_iterator() -> None:  # pyright: ignore[reportUnusedFunction]
            for (
                _  # pyright: ignore[reportUnknownVariableType]
            ) in s_str.str:  # pyright: ignore[reportGeneralTypeIssues]
                pass


def test_series_explode() -> None:
    """Test Series.explode method."""
    s = pd.Series([[1, 2, 3], "foo", [], [3, 4]])

    check_series(
        assert_type(s.explode(), "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )
    check_series(
        assert_type(s.explode(ignore_index=True), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )

    s_str = pd.Series(["a,b,c"])
    check_series(
        assert_type(s_str.str.split(",").explode(), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )


def test_series_index_setter() -> None:
    """Test Series.index setter property GH1366."""
    sr = pd.Series(["a", "b"])

    check(assert_type(sr.index, pd.Index), pd.Index)
    sr.index = [2, 3]
    check(assert_type(sr.index, pd.Index), pd.Index)


def test_series_delitem() -> None:
    """Test deleting elements in a series with __delitem__."""
    sr = pd.Series([1, 2, 3])

    check(assert_type(sr.__delitem__(0), None), type(None))
    del sr[1]


def test_series_copy_deprecated() -> None:
    """Test that copy argument is deprecated from 3.0 for various Series methods."""
    s = pd.Series([1, 2, 3])

    if TYPE_CHECKING_INVALID_USAGE:
        # truncate
        _0 = s.truncate(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # tz_convert
        _1 = s.tz_convert("UTC", copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # tz_localize
        _2 = s.tz_localize("UTC", copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # infer_objects
        _3 = s.infer_objects(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # set_axis
        _4 = s.set_axis([1, 2, 3], copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # to_period
        _5 = s.to_period(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # to_timestamp
        _6 = s.to_timestamp(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # astype
        _7 = s.astype(int, copy=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        # swaplevel
        _8 = s.swaplevel(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue,reportUnknownVariableType] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_series_primitive_conversions() -> None:
    s_int = pd.Series([1, 2, 3])
    check(assert_type(str(s_int), str), str)
    check(assert_type(bytes(s_int), bytes), bytes)
    check(assert_type(bytearray(s_int), bytearray), bytearray)
    if TYPE_CHECKING_INVALID_USAGE:
        int(s_int)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        float(s_int)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        complex(s_int)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        math.trunc(s_int)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        math.ceil(s_int)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        math.floor(s_int)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        memoryview(s_int)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]

    s_any: pd.Series[Any] = pd.Series([1, 2, 3])
    check(assert_type(str(s_any), str), str)
    check(assert_type(bytes(s_any), bytes), bytes)
    check(assert_type(bytearray(s_any), bytearray), bytearray)
    if TYPE_CHECKING_INVALID_USAGE:
        int(s_any)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        float(s_any)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        complex(s_any)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        math.trunc(s_any)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        math.ceil(s_any)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        math.floor(s_any)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        memoryview(s_any)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]

    s_float = pd.Series([1.5, 2.5, 3.5])
    check(assert_type(str(s_float), str), str)
    if TYPE_CHECKING_INVALID_USAGE:
        bytes(s_float)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        bytearray(s_float)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_relops_any() -> None:
    df = pd.DataFrame({"x": [1, 2, 3]})
    left = df["x"]

    check_series(
        assert_type(left < 2, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left <= 2, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left > 2, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left >= 2, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(2 < left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(2 <= left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(2 > left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(2 >= left, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )

    check_series(
        assert_type(left.lt(2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.le(2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.gt(2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(left.ge(2), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )


def test_to_period() -> None:
    idx = pd.date_range("2024-01-01", periods=3, freq="h")
    s = pd.Series([1, 2, 3], index=idx)
    check_series(
        assert_type(s.to_period(), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.to_period("h"), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.to_period(freq="D"), "pd.Series[int, np.dtype[np.int64]]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.to_period().to_timestamp(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
