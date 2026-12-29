from __future__ import annotations

from typing import (
    Any,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)


def test_types_select() -> None:
    # TODO: https://github.com/facebook/pyrefly/issues/4913
    s = pd.Series(data={"row1": 1, "row2": 2})
    check_series(
        assert_type(s[1:], "pd.Series[int, DtypeObj]"),  # pyrefly: ignore[assert-type]
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_iloc_iat() -> None:
    s = pd.Series([1, 2], index=["row1", "row2"])
    s2 = pd.Series(data=[1, 2])
    s.loc["row1"]
    check(assert_type(s.iat[0], int), np.integer)
    s.iat[0] = 999
    s2.loc[0]
    s2.iat[0]
    s2.iat[0] = None

    period_series = pd.Series([pd.Period("2020-01")])
    check(assert_type(period_series.iat[0], pd.Period), pd.Period)
    period_series.iat[0] = period_series.iat[0]
    interval_series = pd.Series([pd.Interval(0, 1)])
    check(assert_type(interval_series.iat[0], "pd.Interval[int]"), pd.Interval)
    interval_series.iat[0] = interval_series.iat[0]
    bool_series = pd.Series([True])
    bool_series.iat[0] = np.bool_(False)
    missing_series = pd.Series([None], dtype=object)
    check(assert_type(missing_series.iloc[0], Any), type(None))
    check(assert_type(missing_series.iat[0], Any), type(None))

    if TYPE_CHECKING_INVALID_USAGE:
        s.iat[0] = [1, 2]  # type: ignore[assignment] # pyright: ignore[reportArgumentType] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]
        s.iat[0, 0]  # type: ignore[index] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        st = {"a"}
        dc = {"a": 1}
        _4 = s2.iloc[st]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        _5 = s2.iloc[dc]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        s2.iloc[st] = 1  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]
        s2.iloc[dc] = 1  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]


def test_types_loc_at() -> None:
    s = pd.Series([1, 2], index=["row1", "row2"])
    s2 = pd.Series(data=[1, 2])
    s.loc["row1"]
    s.at["row1"]
    s.at["row1"] = 9
    s2.loc[1]
    s2.at[1]
    s2.at[1] = 99

    check(assert_type(s.at["row1"], int), np.integer)

    period_series = pd.Series([pd.Period("2020-01")])
    check(assert_type(period_series.at[0], pd.Period), pd.Period)
    period_series.at[0] = period_series.at[0]
    interval_series = pd.Series([pd.Interval(0, 1)])
    check(assert_type(interval_series.at[0], "pd.Interval[int]"), pd.Interval)
    interval_series.at[0] = interval_series.at[0]
    bool_series = pd.Series([True])
    bool_series.at[0] = np.bool_(False)
    missing_series = pd.Series([None], dtype=object)
    check(assert_type(missing_series.at[0], Any), type(None))

    if TYPE_CHECKING_INVALID_USAGE:
        st = {"a"}
        dc = {"a": 1}
        _2 = s2.loc[st]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        _3 = s2.loc[dc]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        s2.loc[st] = 1  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]
        s2.loc[dc] = 1  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]


def test_scalar_indexers_preserve_series_type() -> None:
    # GH 2080
    strings = pd.Series(["value"], index=["row"])
    check(assert_type(strings.at["row"], str), str)
    check(assert_type(strings.iat[0], str), str)

    timestamps = pd.Series([pd.Timestamp("2026-01-01")])
    check(assert_type(timestamps.at[0], pd.Timestamp), pd.Timestamp)
    check(assert_type(timestamps.iat[0], pd.Timestamp), pd.Timestamp)

    multiindex = pd.MultiIndex.from_tuples([("row", 1)])
    indexed = pd.Series(["value"], index=multiindex)
    check(assert_type(indexed.at["row", 1], str), str)


def test_types_getitem() -> None:
    s = pd.Series({"key": [0, 1, 2, 3]})
    check(assert_type(s["key"], Any), list)
    s2 = pd.Series([0, 1, 2, 3])
    check(assert_type(s2[0], int), np.integer)
    check_series(assert_type(s[:2], "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType)

    if TYPE_CHECKING_INVALID_USAGE:
        st = {"a"}
        dc = {"a": 1}
        _0 = s2[st]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        _1 = s2[dc]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue, reportUnknownVariableType] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]
        s2[st] = 1  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]
        s2[dc] = 1  # type: ignore[call-overload] # pyright: ignore[reportArgumentType, reportCallIssue] # pyrefly: ignore[unsupported-operation] # ty: ignore[invalid-assignment]


def test_types_getitem_by_timestamp() -> None:
    index = pd.date_range("2018-01-01", periods=2, freq="D")
    series = pd.Series(range(2), index=index)
    check(assert_type(series[index[-1]], int), np.integer)


def test_multiindex_loc() -> None:
    s = pd.Series(
        [1, 2, 3, 4], index=pd.MultiIndex.from_product([[1, 2], ["a", "b"]]), dtype=int
    )
    check_series(
        assert_type(s.loc[1, :], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )
    check_series(
        assert_type(s.loc[pd.Index([1]), :], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )
    check(assert_type(s.loc[1, "a"], int), np.int_)


def test_multiindex_loc_str_tuple() -> None:
    s = pd.Series(
        [1, 2, 3, 4, 5, 6],
        index=pd.MultiIndex.from_product([["A", "B"], ["c", "d", "e"]]),
        dtype=int,
    )
    check(assert_type(s.loc[("A", "c")], int), np.int_)
    check_series(
        assert_type(s.loc[[("A", "c"), ("B", "d")]], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int_,
    )


def test_types_boolean_indexing() -> None:
    s = pd.Series([0, 1, 2])
    s[s > 1]
    s[s]


def test_series_loc_setitem() -> None:
    s = pd.Series([1, 2, 3, 4, 5])
    v = s.loc[[0, 2, 4]].values
    s.loc[[0, 2, 4]] = v

    # GH 1669
    s = pd.Series([1, 2, 3, 4, 5], index=["a", "b", "c", "d", "e"])
    idx = pd.Index(["a", "c", "e"])
    v = s.loc[idx].values
    s.loc[idx] = v


def test_series_isin() -> None:
    s = pd.Series([1, 2, 3, 4, 5])
    check_series(
        assert_type(s.isin([3, 4]), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s.isin({3, 4}), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s.isin(pd.Series([3, 4])), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s.isin(pd.Index([3, 4])), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s.isin(iter([3, "4"])), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )


def test_series_index_isin() -> None:
    s = pd.Series([1, 2, 3, 4, 5], index=[1, 2, 2, 3, 3])
    t1 = s.loc[s.index.isin([1, 3])]
    t2 = s.loc[~s.index.isin([1, 3])]
    t3 = s[s.index.isin([1, 3])]
    t4 = s[~s.index.isin([1, 3])]
    check_series(
        assert_type(t1, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(t2, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(t3, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(t4, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )


def test_series_invert() -> None:
    s1 = pd.Series([True, False, True])
    s2 = ~s1
    check_series(
        assert_type(s2, "pd.Series[bool, DtypeObj]"), np.dtypes.BoolDType, np.bool_
    )
    s3 = pd.Series([1, 2, 3])
    check_series(
        assert_type(s3[s2], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s3.loc[s2], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_series_multiindex_getitem() -> None:
    s = pd.Series(
        [1, 2, 3, 4], index=pd.MultiIndex.from_product([["a", "b"], ["x", "y"]])
    )
    _s1: pd.Series = s["a", :]


def test_iloc_getitem_list() -> None:
    # GH 1971
    indices = [0, 1, 2, 3]

    values_s = pd.Series(np.arange(10), name="a")

    check_series(
        assert_type(values_s.iloc[indices], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )


def test_iloc_setitem_list() -> None:
    # GH 1971
    indices = [0, 1, 2, 3]

    values_s = pd.Series(np.arange(10), name="a")

    values_s.iloc[indices] = -1


def test_iloc_getitem_ndarray() -> None:
    # GH 85
    # GH 86
    indices_i8 = np.array([0, 1, 2, 3], dtype=np.int8)
    indices_i16 = np.array([0, 1, 2, 3], dtype=np.int16)
    indices_i32 = np.array([0, 1, 2, 3], dtype=np.int_)
    indices_i64 = np.array([0, 1, 2, 3], dtype=np.int64)

    indices_u8 = np.array([0, 1, 2, 3], dtype=np.uint8)
    indices_u16 = np.array([0, 1, 2, 3], dtype=np.uint16)
    indices_u32 = np.array([0, 1, 2, 3], dtype=np.uint32)
    indices_u64 = np.array([0, 1, 2, 3], dtype=np.uint64)

    values_s = pd.Series(np.arange(10), name="a")

    check_series(
        assert_type(values_s.iloc[indices_i8], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(values_s.iloc[indices_i16], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(values_s.iloc[indices_i32], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(values_s.iloc[indices_i64], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )

    check_series(
        assert_type(values_s.iloc[indices_u8], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(values_s.iloc[indices_u16], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(values_s.iloc[indices_u32], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(values_s.iloc[indices_u64], "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )


def test_iloc_setitem_ndarray() -> None:
    # GH 85
    # GH 86
    indices_i8 = np.array([0, 1, 2, 3], dtype=np.int8)
    indices_i16 = np.array([0, 1, 2, 3], dtype=np.int16)
    indices_i32 = np.array([0, 1, 2, 3], dtype=np.int_)
    indices_i64 = np.array([0, 1, 2, 3], dtype=np.int64)

    indices_u8 = np.array([0, 1, 2, 3], dtype=np.uint8)
    indices_u16 = np.array([0, 1, 2, 3], dtype=np.uint16)
    indices_u32 = np.array([0, 1, 2, 3], dtype=np.uint32)
    indices_u64 = np.array([0, 1, 2, 3], dtype=np.uint64)

    values_s = pd.Series(np.arange(10), name="a")

    values_s.iloc[indices_i8] = -1
    values_s.iloc[indices_i16] = -1
    values_s.iloc[indices_i32] = -1
    values_s.iloc[indices_i64] = -1

    values_s.iloc[indices_u8] = -1
    values_s.iloc[indices_u16] = -1
    values_s.iloc[indices_u32] = -1
    values_s.iloc[indices_u64] = -1


def test_loc_callable() -> None:
    # GH 586
    s = pd.Series([1, 2])
    check_series(
        assert_type(s.loc[lambda x: x > 1], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_series_setitem_multiindex() -> None:
    # GH 767
    df = (
        pd.DataFrame({"x": [1, 2, 3, 4]})
        .assign(y=lambda df: df["x"] * 10, z=lambda df: df["x"] * 100)
        .set_index(["x", "y"])
    )
    ind = pd.Index([2, 3])
    s = df["z"]

    s.loc[pd.IndexSlice[ind, :]] = 30


def test_series_setitem_na() -> None:
    # GH 743
    df = pd.DataFrame(
        {"x": [1, 2, 3], "y": pd.date_range("3/1/2023", "3/3/2023")},
        index=pd.Index(["a", "b", "c"]),
    ).convert_dtypes()

    ind = pd.Index(["a", "c"])
    s = df["x"].copy()

    s.loc[ind] = pd.NA
    s.iloc[[0, 2]] = pd.NA

    s2 = df["y"].copy()
    s2.loc[ind] = pd.NaT
    s2.iloc[[0, 2]] = pd.NaT

    sb = pd.Series([1, 2, 3], dtype=int)
    sb.loc["y"] = None
    sb.iloc[0] = None


def test_slice_timestamp() -> None:
    dti = pd.date_range("1/1/2025", "2/28/2025")

    s = pd.Series(list(range(len(dti))), index=dti)

    # For `s1`, see discussion in GH 397.  Needs mypy fix.
    # s1 = s.loc["2025-01-15":"2025-01-20"]

    # GH 397
    check_series(
        assert_type(
            s.loc[pd.Timestamp("2025-01-15") : pd.Timestamp("2025-01-20")],
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_series_single_slice() -> None:
    # GH 572
    s = pd.Series([1, 2, 3])
    check_series(
        assert_type(s.loc[:], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    s.loc[:] = 1 + s


def test_series_index_timestamp() -> None:
    # GH 620
    dt1 = pd.to_datetime("2023-05-01")
    dt2 = pd.to_datetime("2023-05-02")
    s = pd.Series([1, 2], index=[dt1, dt2])
    check(assert_type(s[dt1], int), np.integer)
    check_series(
        assert_type(s.loc[[dt1]], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
