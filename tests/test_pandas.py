# ty: ignore[assert-type-unspellable-subtype]
# assert-type-unspellable-subtype is ty-specific astral-sh/ty#4005
# TODO: pandas-dev/pandas#55023
from __future__ import annotations

from contextlib import AbstractContextManager
import datetime as dt
import random
from typing import (
    TYPE_CHECKING,
    Any,
    Never,
    assert_type,
    cast,
)

import numpy as np
import pandas as pd
from pandas import Grouper
from pandas.api.extensions import ExtensionArray
from pandas.api.typing import (
    NaTType,
    NAType,
)
from pandas.api.typing.aliases import Scalar
from pandas.core.arrays.integer import IntegerArray
from pandas.core.generic import NDFrame
import pandas.util as pdutil
import pytest

from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    pytest_warns_bounded,
)
from tests._typing import (
    np_1darray,
    np_1darray_anyint,
    np_1darray_bool,
    np_1darray_float,
    np_1darray_int64,
    np_1darray_intp,
    np_2darray,
    np_ndarray,
    np_ndarray_bool,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "A": ["foo", "foo", "foo", "bar", "bar", "bar"],
            "B": ["one", "one", "two", "two", "one", "one"],
            "C": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "D": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )


def test_types_to_datetime() -> None:
    df = pd.DataFrame({"year": [2015, 2016], "month": [2, 3], "day": [4, 5]})
    check(
        assert_type(pd.to_datetime(df), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )

    check(
        assert_type(
            pd.to_datetime(df, unit="s", origin="unix"), "pd.Series[pd.Timestamp]"
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            pd.to_datetime(
                df, unit="ns", dayfirst=True, utc=False, format="%M:%D", exact=False
            ),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            pd.to_datetime([1, 2], unit="D", origin=pd.Timestamp("01/01/2000")),
            pd.DatetimeIndex,
        ),
        pd.DatetimeIndex,
    )
    check(
        assert_type(pd.to_datetime([1, 2], unit="D", origin=3), pd.DatetimeIndex),
        pd.DatetimeIndex,
    )
    check(
        assert_type(pd.to_datetime(["2022-01-03", "2022-02-22"]), pd.DatetimeIndex),
        pd.DatetimeIndex,
    )
    check(
        assert_type(
            pd.to_datetime(pd.Index(["2022-01-03", "2022-02-22"])), pd.DatetimeIndex
        ),
        pd.DatetimeIndex,
    )
    check(
        assert_type(
            pd.to_datetime({"year": [2015, 2016], "month": [2, 3], "day": [4, 5]}),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )


def pytest_warns_concat_none() -> AbstractContextManager[Any]:
    return pytest_warns_bounded(
        Pandas4Warning,
        "Passing None in the objects to concat is deprecated",
        lower="3.2.0",
        upper="4.0.0",
    )


def test_types_concat_none() -> None:
    """Test concatenation with None values."""
    series = pd.Series([7, -5, 10])
    df = pd.DataFrame({"a": [7, -5, 10]})

    with pytest_warns_concat_none():
        check(
            assert_type(pd.concat([None, series]), "pd.Series[int]"),
            pd.Series,
            np.integer,
        )
    with pytest_warns_concat_none():
        check(assert_type(pd.concat([None, df]), pd.DataFrame), pd.DataFrame)
    with pytest_warns_concat_none():
        check(
            assert_type(pd.concat([None, series, df], axis=1), pd.DataFrame),
            pd.DataFrame,
        )
    with pytest_warns_concat_none():
        check(assert_type(pd.concat([None, series, df]), pd.DataFrame), pd.DataFrame)

    with pytest_warns_concat_none():
        check(
            assert_type(pd.concat({"a": None, "b": series}), "pd.Series[int]"),
            pd.Series,
            np.integer,
        )
    with pytest_warns_concat_none():
        check(assert_type(pd.concat({"a": None, "b": df}), pd.DataFrame), pd.DataFrame)
    with pytest_warns_concat_none():
        check(
            assert_type(
                pd.concat({"a": None, "b": series, "c": df}, axis=1), pd.DataFrame
            ),
            pd.DataFrame,
        )
    with pytest_warns_concat_none():
        check(
            assert_type(pd.concat({"a": None, "b": series, "c": df}), pd.DataFrame),
            pd.DataFrame,
        )

    def _0() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(pd.concat({"a": None}), Never)

    def _1() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(pd.concat([None]), Never)


def test_types_concat() -> None:
    s = pd.Series([0, 1, -10])
    s2 = pd.Series([7, -5, 10])

    check(assert_type(pd.concat([s, s2]), "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(pd.concat([s, s2], axis=1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            pd.concat([s, s2], keys=["first", "second"], sort=True), "pd.Series[int]"
        ),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(
            pd.concat([s, s2], keys=["first", "second"], names=["source", "row"]),
            "pd.Series[int]",
        ),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(
            pd.concat([s, s2], keys=["first", "second"], names=None),
            "pd.Series[int]",
        ),
        pd.Series,
        np.integer,
    )

    # Depends on the axis
    check(
        assert_type(pd.concat({"a": s, "b": s2}), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(assert_type(pd.concat({"a": s, "b": s2}, axis=1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.concat({1: s, 2: s2}), "pd.Series[int]"), pd.Series, np.integer
    )
    check(assert_type(pd.concat({1: s, 2: s2}, axis=1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.concat({1: s, None: s2}), "pd.Series[int]"),
        pd.Series,
        np.integer,
    )

    # https://github.com/microsoft/python-type-stubs/issues/69
    s1 = pd.Series([1, 2, 3])
    s2 = pd.Series([4, 5, 6])
    df = pd.concat([s1, s2], axis=1)
    ts1 = pd.concat([s1, s2], axis=0)
    ts2 = pd.concat([s1, s2])

    check(assert_type(ts1, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts2, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(pd.concat({1: s, None: s2}, axis=1), pd.DataFrame), pd.DataFrame)

    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    df2 = pd.DataFrame(data={"col1": [10, 20], "col2": [30, 40]})

    check(assert_type(pd.concat([df, df2]), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat([df, df2], axis=1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            pd.concat([df, df2], keys=["first", "second"], sort=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.concat([df, df2], keys=["first", "second"], names=["source", "row"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.concat([df, df2], keys=["first", "second"], names=None),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.concat(
                {"a": pd.DataFrame([1, 2, 3]), "b": pd.DataFrame([4, 5, 6])}, axis=1
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.concat({"a": pd.Series([1, 2, 3]), "b": pd.Series([4, 5, 6])}, axis=1),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(assert_type(pd.concat({"a": df, "b": df2}), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat({1: df, 2: df2}), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat({1: df, None: df2}), pd.DataFrame), pd.DataFrame)

    check(
        assert_type(
            pd.concat(map(lambda _: s2, ["some_value", 3]), axis=1),  # noqa: C417
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    adict = {"a": df, 2: df2}
    check(assert_type(pd.concat(adict), pd.DataFrame), pd.DataFrame)

    data: pd.DataFrame | pd.Series = pd.Series()
    check(assert_type(pd.concat([pd.DataFrame(), data]), pd.DataFrame), pd.DataFrame)


def test_concat_series_mixed_numeric() -> None:
    """Test concatenation of Series with mixed numeric types.

    Derived from test_types_concat."""
    s = pd.Series([0, 1, -10])
    s2 = pd.Series([7.0, -5, 10])

    check(assert_type(pd.concat([s, s2]), pd.Series), pd.Series, np.floating)
    check(
        assert_type(pd.concat([s, s2], keys=["first", "second"], sort=True), pd.Series),
        pd.Series,
        np.floating,
    )
    check(
        assert_type(
            pd.concat([s, s2], keys=["first", "second"], names=["source", "row"]),
            pd.Series,
        ),
        pd.Series,
        np.floating,
    )
    check(
        assert_type(
            pd.concat([s, s2], keys=["first", "second"], names=None), pd.Series
        ),
        pd.Series,
        np.floating,
    )


def test_concat_args() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    df2 = pd.DataFrame(data={"col1": [10, 20], "col2": [30, 40]}, index=[2, 3])

    check(
        assert_type(pd.concat([df, df2], keys=["df1", "df2"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.concat([df, df2], union_categories=True), pd.DataFrame),
        pd.DataFrame,
    )
    cat = pd.Series(["a", "b"], dtype="category")
    check(
        assert_type(
            pd.concat([cat, cat], union_categories=True),
            "pd.Series[pd.CategoricalDtype[str]]",
        ),
        pd.Series,
    )
    check(
        assert_type(
            pd.concat([df, df2], keys=["df1", "df2"], names=["one"]), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.concat([df, df2], keys=["df1", "df2"], names=None), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.concat([df, df2], keys=["df1", "df2"], names=[pd.Timedelta(1, "D")]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.concat(
                [df, df2], keys=[("df1", "ff"), (pd.Timestamp(2000, 1, 1), "gg")]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    df_dict = {"df1": df, "df2": df2}
    check(
        assert_type(pd.concat(df_dict.values(), keys=df_dict.keys()), pd.DataFrame),
        pd.DataFrame,
    )

    check(
        assert_type(pd.concat([df, df2], ignore_index=True), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(pd.concat([df, df2], verify_integrity=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(pd.concat([df, df2], sort=True), pd.DataFrame), pd.DataFrame)
    if TYPE_CHECKING_INVALID_USAGE:
        pd.concat([df, df2], copy=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    check(assert_type(pd.concat([df, df2], join="inner"), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat([df, df2], join="outer"), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat([df, df2], axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat([df, df2], axis=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat([df, df2], axis="index"), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.concat([df, df2], axis="columns"), pd.DataFrame), pd.DataFrame)

    df = pd.DataFrame(np.random.randn(1, 3))
    df2 = pd.DataFrame(np.random.randn(1, 4))

    levels = [["foo", "baz"], ["one", "two"]]
    names = ["first", "second"]
    check(
        assert_type(
            pd.concat(
                [df, df2, df, df2],
                keys=[("foo", "one"), ("foo", "two"), ("baz", "one"), ("baz", "two")],
                levels=levels,
                names=names,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.concat(
                [df, df2, df, df2],
                keys=[("foo", "one"), ("foo", "two"), ("baz", "one"), ("baz", "two")],
                levels=levels,
                names=None,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.concat(
                [df, df2, df, df2],
                keys=[("foo", "one"), ("foo", "two"), ("baz", "one"), ("baz", "two")],
                levels=levels,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:

        def _cannot_pass_ignore_index_eq_true_and_keys() -> (  # pyright: ignore[reportUnusedFunction]
            None
        ):
            assert_type(
                pd.concat([df, df2], ignore_index=True, keys=["df1", "df2"]), Never
            )


def test_frame_subclass_concat() -> None:
    """Test concatenate subclass of DataFrame GH1396."""

    class ChildDataFrame(pd.DataFrame):
        @property
        def _constructor(self) -> type[ChildDataFrame]:
            return ChildDataFrame

    cdf1 = ChildDataFrame(data={"a": [0]})
    cdf2 = ChildDataFrame(data={"a": [1]})

    cdf = pd.concat([cdf1, cdf2], ignore_index=True)
    check(assert_type(cdf, ChildDataFrame), ChildDataFrame)


def test_types_json_normalize() -> None:
    data1: list[dict[str, Any]] = [
        {"id": 1, "name": {"first": "Coleen", "last": "Volk"}},
        {"name": {"given": "Mose", "family": "Regner"}},
        {"id": 2, "name": "Faye Raker"},
    ]
    check(assert_type(pd.json_normalize(data=data1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.json_normalize(data=data1, max_level=0, sep=";"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.json_normalize(
                data=data1, meta_prefix="id", record_prefix="name", errors="raise"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.json_normalize(data=data1, record_path=None, meta="id"), pd.DataFrame
        ),
        pd.DataFrame,
    )

    # iterable case
    check(
        assert_type(pd.json_normalize(data=(dic for dic in data1)), pd.DataFrame),
        pd.DataFrame,
    )

    data2: dict[str, Any] = {"name": {"given": "Mose", "family": "Regner"}}
    check(
        assert_type(data2, dict[str, Any]),
        dict,
    )
    check(assert_type(pd.json_normalize(data=data2), pd.DataFrame), pd.DataFrame)

    # series case
    data = [
        {
            "id": 1,
            "name": "Cole Volk",
            "fitness": {"height": 130, "weight": 60},
        },
        {"name": "Mark Reg", "fitness": {"height": 130, "weight": 60}},
        {
            "id": 2,
            "name": "Faye Raker",
            "fitness": {"height": 130, "weight": 60},
        },
    ]
    series = pd.Series(data, index=pd.Index(["a", "b", "c"]))
    check(assert_type(pd.json_normalize(series), pd.DataFrame), pd.DataFrame)


def test_isna() -> None:
    # https://github.com/pandas-dev/pandas-stubs/issues/264
    s = pd.Series([1, np.nan, 3.2])
    check(assert_type(pd.isna(s), "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(pd.notna(s), "pd.Series[bool]"), pd.Series, np.bool_)

    df = pd.DataFrame({"a": [1, 2, 1, 2], "b": [1, 1, 2, np.nan]})
    check(assert_type(pd.isna(df), "pd.DataFrame"), pd.DataFrame)
    check(assert_type(pd.notna(df), "pd.DataFrame"), pd.DataFrame)

    idx = pd.Index([1, 2, np.nan, float("nan")])
    check(assert_type(pd.isna(idx), np_1darray_bool), np_1darray_bool)
    check(assert_type(pd.notna(idx), np_1darray_bool), np_1darray_bool)

    # ExtensionArray
    ext_arr = idx.array
    check(assert_type(pd.isna(ext_arr), np_1darray_bool), np_1darray_bool)
    check(assert_type(pd.notna(ext_arr), np_1darray_bool), np_1darray_bool)

    # 1-D numpy array
    arr_1d = idx.to_numpy()
    check(assert_type(pd.isna(arr_1d), np_1darray_bool), np_1darray_bool)
    check(assert_type(pd.notna(arr_1d), np_1darray_bool), np_1darray_bool)

    # 2-D numpy array
    arr_2d = idx.to_numpy().reshape(2, 2)
    check(assert_type(pd.isna(arr_2d), np_2darray[np.bool]), np_2darray[np.bool])
    check(assert_type(pd.notna(arr_2d), np_2darray[np.bool]), np_2darray[np.bool])

    # N-D numpy array
    arr_nd = idx.to_numpy().reshape([2, 2])
    check(assert_type(pd.isna(arr_nd), np_ndarray_bool), np_ndarray_bool)
    check(assert_type(pd.notna(arr_nd), np_ndarray_bool), np_ndarray_bool)

    # List of scalars
    l_sca = [1, 2.5, float("nan")]
    check(assert_type(pd.isna(l_sca), np_1darray_bool), np_1darray_bool)
    check(assert_type(pd.notna(l_sca), np_1darray_bool), np_1darray_bool)

    # List of unknown members
    l_any: list[object] = [arr_1d, ext_arr]
    check(assert_type(pd.isna(l_any), np_ndarray_bool), np_ndarray_bool)
    check(assert_type(pd.notna(l_any), np_ndarray_bool), np_ndarray_bool)

    # Tuple: one bool for the whole tuple, even with a missing member
    tup = (1, None)
    assert not check(assert_type(pd.isna(tup), bool), bool)
    assert check(assert_type(pd.notna(tup), bool), bool)

    assert check(assert_type(pd.isna(pd.NA), bool), bool)
    assert not check(assert_type(pd.notna(pd.NA), bool), bool)

    assert check(assert_type(pd.isna(pd.NaT), bool), bool)
    assert not check(assert_type(pd.notna(pd.NaT), bool), bool)

    assert check(assert_type(pd.isna(None), bool), bool)
    assert not check(assert_type(pd.notna(None), bool), bool)

    assert not check(assert_type(pd.isna(2.5), bool), bool)
    assert check(assert_type(pd.notna(2.5), bool), bool)

    # Checks for datetime, timedelta, np.datetime64 and np.timedelta64
    py_dt = dt.datetime.now()
    assert check(assert_type(pd.notna(py_dt), bool), bool)
    assert not check(assert_type(pd.isna(py_dt), bool), bool)

    py_td = dt.datetime.now() - py_dt
    assert check(assert_type(pd.notna(py_td), bool), bool)
    assert not check(assert_type(pd.isna(py_td), bool), bool)

    np_dt = np.datetime64(py_dt)
    assert check(assert_type(pd.notna(np_dt), bool), bool)
    assert not check(assert_type(pd.isna(np_dt), bool), bool)

    np_td = np.timedelta64(py_td, "us")
    assert check(assert_type(pd.notna(np_td), bool), bool)
    assert not check(assert_type(pd.isna(np_td), bool), bool)

    np_nat = np.timedelta64("NaT", "Y")
    assert check(assert_type(pd.isna(np_nat), bool), bool)
    assert not check(assert_type(pd.notna(np_nat), bool), bool)

    # Check TypeIs type narrowing functionality
    nullable1: str | NAType | NaTType | None = random.choice(
        ["value", None, pd.NA, pd.NaT]
    )
    if pd.notna(nullable1):
        check(assert_type(nullable1, str), str)
    if not pd.isna(nullable1):
        check(assert_type(nullable1, str), str)
    if pd.isna(nullable1):
        assert_type(nullable1, NaTType | NAType | None)
    if not pd.notna(nullable1):
        assert_type(nullable1, NaTType | NAType | None)

    nullable2 = random.choice([2, None])
    if pd.notna(nullable2):
        check(assert_type(nullable2, int), int)
    if not pd.isna(nullable2):
        check(assert_type(nullable2, int), int)
    if pd.isna(nullable2):
        check(assert_type(nullable2, None), type(None))
    if not pd.notna(nullable2):
        check(assert_type(nullable2, None), type(None))

    nullable3: bool | NAType | None = random.choice([True, None, pd.NA])
    if pd.notna(nullable3):
        check(assert_type(nullable3, bool), bool)
    if not pd.isna(nullable3):
        check(assert_type(nullable3, bool), bool)
    if pd.isna(nullable3):
        assert_type(nullable3, NAType | None)
    if not pd.notna(nullable3):
        assert_type(nullable3, NAType | None)

    scalar = pd.Series([pd.Period("2026-01", freq="M")]).iat[0]
    check(assert_type(pd.isna(scalar), bool), bool)
    check(assert_type(pd.notna(scalar), bool), bool)
    check(assert_type(pd.isnull(scalar), bool), bool)
    check(assert_type(pd.notnull(scalar), bool), bool)

    for nullable_period in (pd.Period("2026-01", freq="M"), None):
        if pd.notna(nullable_period):
            check(assert_type(nullable_period, pd.Period), pd.Period)
        if not pd.isna(nullable_period):
            check(assert_type(nullable_period, pd.Period), pd.Period)
        if pd.isna(nullable_period):
            check(assert_type(nullable_period, None), type(None))
        if not pd.notna(nullable_period):
            check(assert_type(nullable_period, None), type(None))

    for nullable_interval in (pd.Interval(0, 1), None):
        if pd.notna(nullable_interval):
            check(assert_type(nullable_interval, "pd.Interval[int]"), pd.Interval)
        if not pd.isna(nullable_interval):
            check(assert_type(nullable_interval, "pd.Interval[int]"), pd.Interval)
        if pd.isna(nullable_interval):
            check(assert_type(nullable_interval, None), type(None))
        if not pd.notna(nullable_interval):
            check(assert_type(nullable_interval, None), type(None))

    bools: list[np.bool_ | None] = [np.False_, None]
    for nullable_bool in bools:
        if pd.notna(nullable_bool):
            check(assert_type(nullable_bool, np.bool_), np.bool_)
        if not pd.isna(nullable_bool):
            check(assert_type(nullable_bool, np.bool_), np.bool_)
        if pd.isna(nullable_bool):
            check(assert_type(nullable_bool, None), type(None))
        if not pd.notna(nullable_bool):
            check(assert_type(nullable_bool, None), type(None))


def test_isna_object() -> None:
    check(
        assert_type(
            pd.isna(object()),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )
    check(
        assert_type(
            pd.isnull(object()),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )

    check(
        assert_type(
            pd.isna(cast(object, None)),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )
    check(
        assert_type(
            pd.isnull(cast(object, None)),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )

    check(
        assert_type(
            pd.isna(cast(object, np.nan)),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )
    check(
        assert_type(
            pd.isnull(cast(object, np.nan)),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )

    check(
        assert_type(
            pd.isna(cast(object, pd.DataFrame({"a": [1.0, np.nan]}))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.isnull(cast(object, pd.DataFrame({"a": [1.0, np.nan]}))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.isna(cast(object, pd.Series([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        pd.Series,
    )
    check(
        assert_type(
            pd.isnull(cast(object, pd.Series([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        pd.Series,
    )

    check(
        assert_type(
            pd.isna(cast(object, pd.Index([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.isnull(cast(object, pd.Index([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )

    check(
        assert_type(
            pd.isna(cast(object, pd.array([1, None], dtype="Int64"))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.isnull(cast(object, pd.array([1, None], dtype="Int64"))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )

    check(
        assert_type(
            pd.isna(cast(object, np.array([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.isnull(cast(object, np.array([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )

    check(
        assert_type(
            pd.isna(cast(object, np.array([[1.0, np.nan]]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.isnull(cast(object, np.array([[1.0, np.nan]]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )


def test_notna_object() -> None:
    class PlainObject:
        pass

    check(
        assert_type(
            pd.notna(PlainObject),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )
    check(
        assert_type(
            pd.notnull(PlainObject()),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        bool,
    )
    check(
        assert_type(
            pd.notna(cast(object, pd.Series([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        pd.Series,
    )
    check(
        assert_type(
            pd.notnull(cast(object, pd.DataFrame({"a": [1.0, np.nan]}))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        pd.DataFrame,
    )


def test_missing_array_protocol() -> None:
    class ArrayObject:
        def __init__(self, values: np_ndarray) -> None:
            super().__init__()
            self.values = values

        def __array__(
            self, dtype: np.dtype[Any] | None = None, copy: bool | None = None
        ) -> np_ndarray:
            return np.array(self.values, dtype=dtype, copy=copy)

    check(
        assert_type(
            pd.isna(ArrayObject(np.array([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.isnull(ArrayObject(np.array([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )

    check(
        assert_type(
            pd.isna(ArrayObject(np.array(1.0))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np.bool_,
    )
    check(
        assert_type(
            pd.isnull(ArrayObject(np.array(1.0))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np.bool_,
    )

    check(
        assert_type(
            pd.isna(ArrayObject(np.array(None, dtype=object))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.isnull(ArrayObject(np.array(None, dtype=object))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.notna(ArrayObject(np.array([1.0, np.nan]))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np_ndarray_bool,
    )
    check(
        assert_type(
            pd.notnull(ArrayObject(np.array(None, dtype=object))),
            "bool | np.bool_ | np_ndarray_bool | pd.Series[bool] | pd.DataFrame",
        ),
        np.bool_,
    )


def test_isnull_narrowing() -> None:
    values: list[str | NAType | NaTType | None] = ["value", None, pd.NA, pd.NaT]
    value = values[0]
    if pd.isnull(value):
        check(assert_type(value, NAType | NaTType | None), object)
    else:
        check(assert_type(value, str), str)


def test_notnull_narrowing() -> None:
    values: list[str | NAType | NaTType | None] = ["value", None, pd.NA, pd.NaT]
    value = values[0]
    if pd.notnull(value):
        check(assert_type(value, str), str)
    else:
        check(assert_type(value, NAType | NaTType | None), object)


# GH 55
def test_read_xml() -> None:
    if TYPE_CHECKING:  # Skip running pytest
        check(
            assert_type(
                pd.read_xml(
                    "path/to/file", xpath=".//row", stylesheet="path/to/stylesheet"
                ),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )


def test_unique() -> None:
    # Taken from the docs
    ints = [2, 1, 3, 3]
    check(
        assert_type(pd.unique(pd.Series(ints)), np_1darray | ExtensionArray),
        np_1darray_int64,
    )
    check(
        assert_type(
            pd.unique(pd.Series(ints, dtype="Int64")), np_1darray | ExtensionArray
        ),
        IntegerArray,
        np.integer,
    )

    check(
        assert_type(pd.unique(pd.Series([2] + [1] * 5)), np_1darray | ExtensionArray),
        np_1darray_int64,
    )

    unzoned_timestamps = [pd.Timestamp("20160101"), pd.Timestamp("20160101")]
    check(
        assert_type(
            pd.unique(pd.Series(unzoned_timestamps)), np_1darray | ExtensionArray
        ),
        np_1darray,
        np.datetime64,
    )

    zoned_timestamps = [ts.tz_localize("America/New_York") for ts in unzoned_timestamps]
    check(
        assert_type(
            pd.unique(pd.Series(zoned_timestamps)), np_1darray | ExtensionArray
        ),
        pd.arrays.DatetimeArray,
        pd.Timestamp,
    )

    check(assert_type(pd.unique(np.array(list("baabc"))), np_1darray), np_1darray)

    check(
        assert_type(
            pd.unique(pd.Series(pd.Categorical(list("baabc")))),
            np_1darray | ExtensionArray,
        ),
        pd.Categorical,
    )
    check(
        assert_type(
            pd.unique(pd.Series(pd.Categorical(list("baabc"), categories=list("abc")))),
            np_1darray | ExtensionArray,
        ),
        pd.Categorical,
    )
    check(
        assert_type(
            pd.unique(
                pd.Series(
                    pd.Categorical(list("baabc"), categories=list("abc"), ordered=True)
                )
            ),
            np_1darray | ExtensionArray,
        ),
        pd.Categorical,
    )


# GH 200
def test_crosstab() -> None:
    df = pd.DataFrame({"a": [1, 2, 1, 2], "b": [1, 1, 2, 2]})
    check(
        assert_type(
            pd.crosstab(
                index=df["a"],
                columns=df["b"],
                margins=True,
                dropna=False,
                normalize="columns",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_arrow_dtype() -> None:
    pytest.importorskip("pyarrow")

    import pyarrow as pa

    check(
        assert_type(
            pd.ArrowDtype(pa.timestamp("s", tz="America/New_York")), pd.ArrowDtype
        ),
        pd.ArrowDtype,
    )


def test_hashing() -> None:
    a = np.array([1, 2, 3])
    check(
        assert_type(pdutil.hash_array(a), np_1darray[np.uint64]), np_1darray[np.uint64]
    )
    check(
        assert_type(
            pdutil.hash_array(a, encoding="latin1", hash_key="1", categorize=True),
            np_1darray[np.uint64],
        ),
        np_1darray[np.uint64],
    )

    b = pd.Series(a)
    c = pd.DataFrame({"a": a, "b": a})
    d = pd.Index(b)
    check(
        assert_type(pdutil.hash_pandas_object(b), "pd.Series[int]"),
        pd.Series,
        np.uint64,
    )
    check(
        assert_type(pdutil.hash_pandas_object(c), "pd.Series[int]"),
        pd.Series,
        np.uint64,
    )
    check(
        assert_type(pdutil.hash_pandas_object(d), "pd.Series[int]"),
        pd.Series,
        np.uint64,
    )
    check(
        assert_type(
            pdutil.hash_pandas_object(
                d, index=True, encoding="latin1", hash_key="apple", categorize=True
            ),
            "pd.Series[int]",
        ),
        pd.Series,
        np.uint64,
    )


def test_eval() -> None:
    df = pd.DataFrame({"animal": ["dog", "pig"], "age": [10, 20]})
    check(
        assert_type(
            pd.eval("double_age = df.age * 2", target=df),
            Scalar | np_ndarray | pd.DataFrame | pd.Series | None,
        ),
        pd.DataFrame,
    )


def test_to_numeric_scalar() -> None:
    check(assert_type(pd.to_numeric(1), float), int)
    check(assert_type(pd.to_numeric("1.2"), float), float)
    check(assert_type(pd.to_numeric("blerg", errors="coerce"), float), float)
    check(assert_type(pd.to_numeric(1, downcast="signed"), float), int)
    check(assert_type(pd.to_numeric(1, downcast="unsigned"), float), int)
    check(assert_type(pd.to_numeric(1, downcast="float"), float), int)
    check(assert_type(pd.to_numeric(1, downcast="integer"), float), int)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = pd.to_numeric(pd.Period("2020-01"))  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        _1 = pd.to_numeric(pd.Interval(0, 1))  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_to_numeric_array_like() -> None:
    check(
        assert_type(pd.to_numeric([1, 2, 3]), np_1darray_anyint), np_1darray, np.integer
    )
    check(
        assert_type(pd.to_numeric([1.0, 2.0, 3.0]), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(pd.to_numeric([1.0, 2.0, "3.0"]), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(
            pd.to_numeric(np.array([1.0, 2.0, "3.0"], dtype=object)),
            np_1darray_float,
        ),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(
            pd.to_numeric([1.0, 2.0, "blerg"], errors="coerce"), np_1darray_float
        ),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(pd.to_numeric((1.0, 2.0, 3.0)), np_1darray_float),
        np_1darray,
        np.floating,
    )
    check(
        assert_type(pd.to_numeric([1, 2, 3], downcast="unsigned"), np_1darray_anyint),
        np_1darray,
        np.integer,
    )


def test_to_numeric_array_series() -> None:
    check(assert_type(pd.to_numeric(pd.Series([1, 2, 3])), pd.Series), pd.Series)
    check(
        assert_type(
            pd.to_numeric(pd.Series([1, 2, "blerg"]), errors="coerce"),
            pd.Series,
        ),
        pd.Series,
    )
    check(
        assert_type(pd.to_numeric(pd.Series([1, 2, 3]), downcast="signed"), pd.Series),
        pd.Series,
    )
    check(
        assert_type(
            pd.to_numeric(pd.Series([1, 2, 3]), downcast="unsigned"), pd.Series
        ),
        pd.Series,
    )
    check(
        assert_type(pd.to_numeric(pd.Series([1, 2, 3]), downcast="integer"), pd.Series),
        pd.Series,
    )
    check(
        assert_type(pd.to_numeric(pd.Series([1, 2, 3]), downcast="float"), pd.Series),
        pd.Series,
    )


def test_wide_to_long() -> None:
    df = pd.DataFrame(
        {
            "A1970": {0: "a", 1: "b", 2: "c"},
            "A1980": {0: "d", 1: "e", 2: "f"},
            "B1970": {0: 2.5, 1: 1.2, 2: 0.7},
            "B1980": {0: 3.2, 1: 1.3, 2: 0.1},
            "X": dict(zip(range(3), np.random.randn(3))),
        }
    )
    df["id"] = df.index
    df["id2"] = df.index + 1
    check(
        assert_type(pd.wide_to_long(df, ["A", "B"], i="id", j="year"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.wide_to_long(df, ["A", "B"], i=["id", "id2"], j="year"), pd.DataFrame
        ),
        pd.DataFrame,
    )


def test_melt() -> None:
    df = pd.DataFrame(
        {
            "A": {0: "a", 1: "b", 2: "c"},
            "B": {0: 1, 1: 3, 2: 5},
            "C": {0: 2, 1: 4, 2: 6},
            "D": {0: 3, 1: 6, 2: 9},
            "E": {0: 3, 1: 6, 2: 9},
        }
    )
    check(
        assert_type(
            pd.melt(df, id_vars=["A"], value_vars=["B"], ignore_index=False),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.melt(df, id_vars=["A"], value_vars=["B"], value_name=("F",)),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    df.columns = pd.MultiIndex.from_arrays([list("ABCDE"), list("FGHIJ")])
    check(
        assert_type(
            pd.melt(
                df, id_vars=["A"], value_vars=["B"], ignore_index=False, col_level=0
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_lreshape() -> None:
    data = pd.DataFrame(
        {
            "hr1": [514, 573],
            "hr2": [545, 526],
            "team": ["Red Sox", "Yankees"],
            "year1": [2007, 2007],
            "year2": [2008, 2008],
        }
    )
    check(
        assert_type(
            pd.lreshape(
                data, {"year": ["year1", "year2"], "hr": ["hr1", "hr2"]}, dropna=True
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    data2 = pd.DataFrame(
        {
            "hr1": [514, 573],
            ("hr2",): [545, 526],
            "team": ["Red Sox", "Yankees"],
            ("year1",): [2007, 2007],
            "year2": [2008, 2008],
        }
    )
    from collections.abc import Hashable

    groups: dict[Hashable, list[Hashable]] = {
        ("year",): [("year1",), "year2"],
        ("hr",): ["hr1", ("hr2",)],
    }
    check(
        assert_type(
            pd.lreshape(data2, groups=groups),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_factorize() -> None:
    codes, uniques = pd.factorize(np.array(["b", "b", "a", "c", "b"]))
    check(assert_type(codes, np_1darray_int64), np_1darray_int64)
    check(assert_type(uniques, np_1darray), np_1darray)

    codes, uniques = pd.factorize(np.recarray((1,), dtype=[("x", int)]))
    check(assert_type(codes, np_1darray_int64), np_1darray_int64)
    check(assert_type(uniques, np_1darray), np_1darray)

    codes, cat_uniques = pd.factorize(pd.Categorical(["b", "b", "a", "c", "b"]))
    check(assert_type(codes, np_1darray_int64), np_1darray_int64)
    check(assert_type(cat_uniques, "pd.Categorical[str]"), pd.Categorical)

    codes, idx_uniques = pd.factorize(pd.Index(["b", "b", "a", "c", "b"]))
    check(assert_type(codes, np_1darray_int64), np_1darray_int64)
    check(assert_type(idx_uniques, pd.Index), pd.Index)

    codes, idx_uniques = pd.factorize(pd.Series(["b", "b", "a", "c", "b"]))
    check(assert_type(codes, np_1darray_int64), np_1darray_int64)
    check(assert_type(idx_uniques, pd.Index), pd.Index)

    codes, uniques = pd.factorize(np.array(list("bbacb")))
    check(assert_type(codes, np_1darray_int64), np_1darray_int64)
    check(assert_type(uniques, np_1darray), np_1darray)

    codes, uniques = pd.factorize(
        np.array(["b", "b", "a", "c", "b"]), use_na_sentinel=True, size_hint=10
    )
    check(assert_type(codes, np_1darray_int64), np_1darray_int64)
    check(assert_type(uniques, np_1darray), np_1darray)


def test_index_unqiue() -> None:
    ci = pd.CategoricalIndex(["a", "b", "a", "c"])
    dti = pd.DatetimeIndex([pd.Timestamp(2000, 1, 1)])
    dti_zoned = pd.Index([dt.tz_localize("Europe/Prague") for dt in dti])

    i = pd.Index(["a", "b", "c", "a"])
    ii_pd = pd.Index([1, 2, 3, 3], dtype="Int64")

    pi = pd.period_range("2000Q1", periods=2, freq="Q")
    ri = pd.RangeIndex(0, 10)

    tdi = pd.timedelta_range("1 day", "10 days", periods=10)
    mi = pd.MultiIndex.from_product([["a", "b"], ["apple", "banana"]])
    interval_i = pd.interval_range(1, 10, periods=10)

    check(assert_type(pd.unique(ci), pd.CategoricalIndex), pd.CategoricalIndex)
    check(assert_type(pd.unique(dti), pd.DatetimeIndex), pd.DatetimeIndex)
    check(assert_type(pd.unique(dti_zoned), pd.DatetimeIndex), pd.DatetimeIndex)
    check(assert_type(pd.unique(i), pd.Index), pd.Index)
    check(assert_type(pd.unique(ii_pd), pd.Index), pd.Index)
    check(assert_type(pd.unique(pi), pd.PeriodIndex), pd.PeriodIndex)
    check(assert_type(pd.unique(ri), "pd.Index[int]"), pd.Index, int)
    check(assert_type(pd.unique(tdi), pd.TimedeltaIndex), pd.TimedeltaIndex)
    check(assert_type(pd.unique(mi), pd.MultiIndex), pd.MultiIndex)
    check(
        assert_type(pd.unique(interval_i), "pd.IntervalIndex[pd.Interval[int]]"),
        pd.IntervalIndex,
        pd.Interval,
    )


def test_cut() -> None:
    intval_idx = pd.interval_range(0, 10, 4)
    a = pd.cut([1, 2, 3, 4, 5, 6, 7, 8], 4, precision=1, duplicates="drop")
    b = pd.cut([1, 2, 3, 4, 5, 6, 7, 8], 4, labels=False, duplicates="raise")
    c = pd.cut([1, 2, 3, 4, 5, 6, 7, 8], 4, labels=["1", "2", "3", "4"])
    check(assert_type(a, pd.Categorical), pd.Categorical)
    check(assert_type(b, np_1darray_intp), np_1darray_intp)
    check(assert_type(c, pd.Categorical), pd.Categorical)

    d0, d1 = pd.cut([1, 2, 3, 4, 5, 6, 7, 8], 4, retbins=True)
    e0, e1 = pd.cut([1, 2, 3, 4, 5, 6, 7, 8], 4, labels=False, retbins=True)
    f0, f1 = pd.cut(
        [1, 2, 3, 4, 5, 6, 7, 8], 4, labels=["1", "2", "3", "4"], retbins=True
    )
    check(assert_type(d0, pd.Categorical), pd.Categorical)
    check(assert_type(d1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(e0, np_1darray_intp), np_1darray_intp)
    check(assert_type(e1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(f0, pd.Categorical), pd.Categorical)
    check(assert_type(f1, np_1darray_float), np_1darray, np.floating)

    g = pd.cut(pd.Series([1, 2, 3, 4, 5, 6, 7, 8]), 4, precision=1, duplicates="drop")
    h = pd.cut(pd.Series([1, 2, 3, 4, 5, 6, 7, 8]), 4, labels=False, duplicates="raise")
    i = pd.cut(pd.Series([1, 2, 3, 4, 5, 6, 7, 8]), 4, labels=["1", "2", "3", "4"])
    check(assert_type(g, pd.Series), pd.Series)
    check(assert_type(h, pd.Series), pd.Series)
    check(assert_type(i, pd.Series), pd.Series)

    j0, j1 = pd.cut(
        pd.Series([1, 2, 3, 4, 5, 6, 7, 8]),
        4,
        precision=1,
        duplicates="drop",
        retbins=True,
    )
    k0, k1 = pd.cut(
        pd.Series([1, 2, 3, 4, 5, 6, 7, 8]),
        4,
        labels=False,
        duplicates="raise",
        retbins=True,
    )
    l0, l1 = pd.cut(
        pd.Series([1, 2, 3, 4, 5, 6, 7, 8]),
        4,
        labels=["1", "2", "3", "4"],
        retbins=True,
    )
    m0, m1 = pd.cut(pd.Series([1, 2, 3, 4, 5, 6, 7, 8]), intval_idx, retbins=True)
    check(assert_type(j0, pd.Series), pd.Series)
    check(assert_type(j1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(k0, pd.Series), pd.Series)
    check(assert_type(k1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(l0, pd.Series), pd.Series)
    check(assert_type(l1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(m0, pd.Series), pd.Series)
    check(assert_type(m1, pd.IntervalIndex), pd.IntervalIndex, pd.Interval)

    n0, n1 = pd.cut([1, 2, 3, 4, 5, 6, 7, 8], intval_idx, retbins=True)
    check(assert_type(n0, pd.Categorical), pd.Categorical)
    check(assert_type(n1, "pd.IntervalIndex[pd.Interval[int]]"), pd.IntervalIndex)

    s1 = pd.Series(data=pd.date_range("1/1/2020", periods=300))
    check(
        assert_type(
            pd.cut(s1, bins=[np.datetime64("2020-01-03"), np.datetime64("2020-09-01")]),
            "pd.Series[pd.CategoricalDtype]",
        ),
        pd.Series,
    )
    check(
        assert_type(
            pd.cut(s1, bins=10),
            "pd.Series[pd.CategoricalDtype]",
        ),
        pd.Series,
        pd.Interval,
    )
    s0r, s1r = pd.cut(s1, bins=10, retbins=True)
    check(assert_type(s0r, pd.Series), pd.Series, pd.Interval)
    check(assert_type(s1r, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    s0rlf, s1rlf = pd.cut(s1, bins=10, labels=False, retbins=True)
    check(assert_type(s0rlf, pd.Series), pd.Series, np.integer)
    check(assert_type(s1rlf, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    s0rls, s1rls = pd.cut(s1, bins=4, labels=["1", "2", "3", "4"], retbins=True)
    check(assert_type(s0rls, pd.Series), pd.Series, str)
    check(assert_type(s1rls, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)

    arr_1d_int = np.arange(4)
    arr_1d_float = np.arange(4, dtype=np.float64)
    check(
        assert_type(pd.cut(np.array([True, False]), 2), pd.Categorical), pd.Categorical
    )
    check(assert_type(pd.cut(arr_1d_int, 2), pd.Categorical), pd.Categorical)
    check(assert_type(pd.cut(arr_1d_float, 2), pd.Categorical), pd.Categorical)
    if TYPE_CHECKING_INVALID_USAGE:

        def _invalid_cut(  # pyright: ignore[reportUnusedFunction]
            arr_2d_int: np_2darray[np.integer],
            arr_2d_float: np_2darray[np.floating],
        ) -> None:
            pd.cut(arr_2d_int, 2)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.cut(arr_2d_float, 2)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.cut(arr_2d_float, 2, labels=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.cut(arr_2d_float, 2, retbins=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_qcut() -> None:
    val_list = [random.random() for _ in range(20)]
    val_arr = np.array(val_list)
    val_series = pd.Series(val_list)
    val_idx = pd.Index(val_list)

    check(
        assert_type(
            pd.qcut(val_list, 4, precision=2, duplicates="raise"), pd.Categorical
        ),
        pd.Categorical,
    )
    check(
        assert_type(
            pd.qcut(val_arr, 4, precision=2, duplicates="drop"), pd.Categorical
        ),
        pd.Categorical,
    )
    check(
        assert_type(
            pd.qcut(val_idx, 4, precision=2, duplicates="drop"), pd.Categorical
        ),
        pd.Categorical,
    )
    check(
        assert_type(pd.qcut(val_series, 4, precision=2, duplicates="raise"), pd.Series),
        pd.Series,
    )

    a0, a1 = pd.qcut(val_list, 4, retbins=True)
    b0, b1 = pd.qcut(val_arr, 4, retbins=True)
    c0, c1 = pd.qcut(val_idx, 4, retbins=True)
    d0, d1 = pd.qcut(val_series, 4, retbins=True)
    check(assert_type(a0, pd.Categorical), pd.Categorical)
    check(assert_type(b0, pd.Categorical), pd.Categorical)
    check(assert_type(c0, pd.Categorical), pd.Categorical)
    check(assert_type(d0, pd.Series), pd.Series)

    check(assert_type(a1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(b1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(c1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(d1, np_1darray_float), np_1darray, np.floating)

    e0, e1 = pd.qcut(val_list, [0.25, 0.5, 0.75], retbins=True)
    f0, f1 = pd.qcut(val_arr, np.array([0.25, 0.5, 0.75]), retbins=True)
    g0, g1 = pd.qcut(val_idx, 4, retbins=True, labels=False)
    h0, h1 = pd.qcut(val_series, 4, retbins=True, labels=False)
    i0, i1 = pd.qcut(val_list, [0.25, 0.5, 0.75], retbins=True, labels=False)
    j0, j1 = pd.qcut(val_arr, np.array([0.25, 0.5, 0.75]), retbins=True, labels=False)

    check(assert_type(e0, pd.Categorical), pd.Categorical)
    check(assert_type(f0, pd.Categorical), pd.Categorical)
    check(assert_type(g0, np_1darray_intp | np_1darray_float), np_1darray_intp)
    check(assert_type(h0, pd.Series), pd.Series)
    # because of nans
    check(assert_type(i0, np_1darray_intp | np_1darray_float), np_1darray, np.floating)
    check(assert_type(j0, np_1darray_intp | np_1darray_float), np_1darray, np.floating)

    check(assert_type(e1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(f1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(g1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(h1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(i1, np_1darray_float), np_1darray, np.floating)
    check(assert_type(j1, np_1darray_float), np_1darray, np.floating)

    arr_1d_int = np.arange(4)
    arr_1d_float = np.arange(4, dtype=np.float64)
    q_1d = np.linspace(0, 1, 3)
    check(
        assert_type(pd.qcut(arr_1d_int, np.array([0, 1])), pd.Categorical),
        pd.Categorical,
    )
    check(assert_type(pd.qcut(arr_1d_int, 2), pd.Categorical), pd.Categorical)
    check(assert_type(pd.qcut(arr_1d_float, q_1d), pd.Categorical), pd.Categorical)
    if TYPE_CHECKING_INVALID_USAGE:

        def _invalid_qcut(  # pyright: ignore[reportUnusedFunction]
            arr_2d_int: np_2darray[np.integer],
            arr_2d_float: np_2darray[np.floating],
        ) -> None:
            pd.qcut(arr_2d_int, 2)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.qcut(arr_2d_float, 2)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.qcut(arr_2d_float, 2, labels=False)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.qcut(arr_2d_float, 2, retbins=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.qcut(arr_1d_float, arr_2d_float)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            pd.qcut(pd.Series(arr_1d_float), arr_2d_float)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_merge() -> None:
    ls = pd.Series([1, 2, 3, 4], index=[1, 2, 3, 4], name="left")
    rs = pd.Series([3, 4, 5, 6], index=[3, 4, 5, 6], name="right")
    lf = pd.DataFrame(pd.Series([1, 2, 3, 4], index=[1, 2, 3, 4], name="left"))
    rf = pd.DataFrame(pd.Series([3, 4, 5, 6], index=[3, 4, 5, 6], name="right"))

    check(
        assert_type(pd.merge(ls, rs, left_on="left", right_on="right"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(ls, rs, how="left", left_on="left", right_on="right"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(ls, rs, how="right", left_on="left", right_on="right"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(ls, rs, how="outer", left_on="left", right_on="right"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(ls, rs, how="inner", left_on="left", right_on="right"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(assert_type(pd.merge(ls, rs, how="cross"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            pd.merge(ls, rs, how="inner", left_index=True, right_index=True),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(
                ls,
                rs,
                how="inner",
                left_index=True,
                right_index=True,
                sort=True,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(
                ls,
                rs,
                how="inner",
                left_index=True,
                right_index=True,
                suffixes=["_1", "_2"],
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(
                ls,
                rs,
                how="inner",
                left_index=True,
                right_index=True,
                suffixes=["_1", None],
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(
                ls,
                rs,
                how="inner",
                left_index=True,
                right_index=True,
                suffixes=("_1", None),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(
                ls,
                rs,
                how="inner",
                left_index=True,
                right_index=True,
                suffixes=(None, "_2"),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(
                ls,
                rs,
                how="inner",
                left_index=True,
                right_index=True,
                suffixes=("_1", "_2"),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(
                ls, rs, how="inner", left_index=True, right_index=True, indicator=True
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge(lf, rs, left_on="left", right_on="right"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge(ls, rf, left_on="left", right_on="right"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge(lf, rf, left_on="left", right_on="right"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge(lf, rf, left_on=["left"], right_on=["right"]), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge(lf, rf, left_index=True, right_index=True), pd.DataFrame),
        pd.DataFrame,
    )


def test_merge_ordered() -> None:
    ls = pd.Series([1, 2, 3, 4], index=[1, 2, 3, 4], name="left")
    rs = pd.Series([3, 4, 5, 6], index=[3, 4, 5, 6], name="right")
    lf = pd.DataFrame(
        [[1, 2, 3], [3, 4, 5], [5, 6, 7], [7, 8, 9]],
        index=[1, 2, 3, 4],
        columns=["a", "b", "c"],
    )
    rf = pd.DataFrame(pd.Series([3, 4, 5, 6], index=[3, 4, 5, 6], name="b"))

    check(
        assert_type(
            pd.merge_ordered(ls, rs, left_on="left", right_on="right"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(ls, rf, left_on="left", right_on="b"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rs, left_on="a", right_on="right"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(assert_type(pd.merge_ordered(lf, rf, on="b"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.merge_ordered(lf, rf, left_on="a", right_on="b"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, left_on="b", right_on="b", how="outer"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, left_on=["b"], right_on=["b"], how="outer"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, left_on="b", right_on="b", how="inner"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, left_on="b", right_on="b", how="left"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, left_on="b", right_on="b", how="right"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge_ordered(lf, rf, left_by="a"), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, left_by=["a", "c"], fill_method="ffill"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, on="b", suffixes=["_1", None]), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, on="b", suffixes=("_1", None)), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, on="b", suffixes=(None, "_2")), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_ordered(lf, rf, on="b", suffixes=("_1", "_2")), pd.DataFrame
        ),
        pd.DataFrame,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        pd.merge_ordered(  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            ls,
            rs,
            left_on="left",
            right_on="right",
            left_by="left",  # pyright: ignore[reportArgumentType]
            right_by="right",  # pyright: ignore[reportArgumentType]
        )
        pd.merge_ordered(  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            ls,
            rf,
            left_on="left",
            right_on="b",
            left_by="left",  # pyright: ignore[reportArgumentType]
            right_by="b",  # pyright: ignore[reportArgumentType]
        )
        pd.merge_ordered(  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            lf,
            rs,
            left_on="a",
            right_on="right",
            left_by="a",  # pyright: ignore[reportArgumentType]
            right_by="right",  # pyright: ignore[reportArgumentType]
        )


def test_merge_asof() -> None:
    ls = pd.Series([1, 2, 3, 4], index=[1, 2, 3, 4], name="left")
    rs = pd.Series([3, 4, 5, 6], index=[3, 4, 5, 6], name="right")
    lf = pd.DataFrame(
        [[1, 2, 3], [3, 4, 5], [5, 6, 7], [7, 8, 9]],
        index=[1, 2, 3, 4],
        columns=["a", "b", "c"],
    )
    rf = pd.DataFrame(
        [[1, 2, 3], [3, 4, 5], [5, 6, 7], [7, 8, 9]],
        index=[1, 2, 3, 4],
        columns=["a", "b", "d"],
    )

    check(
        assert_type(
            pd.merge_asof(ls, rs, left_on="left", right_on="right"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(ls, rs, left_index=True, right_index=True), pd.DataFrame
        ),
        pd.DataFrame,
    )

    check(assert_type(pd.merge_asof(lf, rf, on="a"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.merge_asof(lf, rf, left_on="a", right_on="b"), pd.DataFrame),
        pd.DataFrame,
    )

    check(
        assert_type(pd.merge_asof(lf, rf, on="a", by="b"), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(
            pd.merge_asof(lf, rf, left_on="c", right_on="d", by=["a", "b"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(lf, rf, on="a", left_by=["c"], right_by=["d"]), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(lf, rf, on="a", left_by=["b", "c"], right_by=["b", "d"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge_asof(lf, rf, on="a", suffixes=["_1", None]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge_asof(lf, rf, on="a", suffixes=("_1", None)), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge_asof(lf, rf, on="a", suffixes=("_1", "_2")), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.merge_asof(lf, rf, on="a", suffixes=(None, "_2")), pd.DataFrame),
        pd.DataFrame,
    )

    quotes = pd.DataFrame(
        {
            "time": [
                pd.Timestamp("2016-05-25 13:30:00.023"),
                pd.Timestamp("2016-05-25 13:30:00.023"),
                pd.Timestamp("2016-05-25 13:30:00.030"),
                pd.Timestamp("2016-05-25 13:30:00.041"),
                pd.Timestamp("2016-05-25 13:30:00.048"),
                pd.Timestamp("2016-05-25 13:30:00.049"),
                pd.Timestamp("2016-05-25 13:30:00.072"),
                pd.Timestamp("2016-05-25 13:30:00.075"),
            ],
            "ticker": ["GOOG", "MSFT", "MSFT", "MSFT", "GOOG", "AAPL", "GOOG", "MSFT"],
            "bid": [720.50, 51.95, 51.97, 51.99, 720.50, 97.99, 720.50, 52.01],
            "ask": [720.93, 51.96, 51.98, 52.00, 720.93, 98.01, 720.88, 52.03],
        }
    )
    trades = pd.DataFrame(
        {
            "time": [
                pd.Timestamp("2016-05-25 13:30:00.023"),
                pd.Timestamp("2016-05-25 13:30:00.038"),
                pd.Timestamp("2016-05-25 13:30:00.048"),
                pd.Timestamp("2016-05-25 13:30:00.048"),
                pd.Timestamp("2016-05-25 13:30:00.048"),
            ],
            "ticker": ["MSFT", "MSFT", "GOOG", "GOOG", "AAPL"],
            "price": [51.95, 51.95, 720.77, 720.92, 98.0],
            "quantity": [75, 155, 100, 100, 100],
        }
    )

    check(
        assert_type(
            pd.merge_asof(
                trades, quotes, on="time", by="ticker", tolerance=pd.Timedelta("10ms")
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(
                trades, quotes, on="time", by="ticker", tolerance=dt.timedelta(1)
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(
                trades,
                quotes,
                on="time",
                by="ticker",
                tolerance=pd.Timedelta("10ms"),
                allow_exact_matches=False,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(
                trades,
                quotes,
                on="time",
                by="ticker",
                tolerance=pd.Timedelta("10ms"),
                direction="backward",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(
                trades,
                quotes,
                on="time",
                by="ticker",
                tolerance=pd.Timedelta("10ms"),
                direction="forward",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.merge_asof(
                trades,
                quotes,
                on="time",
                by="ticker",
                tolerance=pd.Timedelta("10ms"),
                direction="nearest",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_crosstab_args() -> None:
    a = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
    b: list[Any] = [4, 5, 6, 3, 4, 3, 5, 6, 5, 5]
    c = [1, 3, 2, 3, 1, 2, 3, 1, 3, 2]
    check(assert_type(pd.crosstab(a, b), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.crosstab(a, [b, c]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.crosstab(np.array(a), np.array(b)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(pd.crosstab(np.array(a), [np.array(b), np.array(c)]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.crosstab(pd.Series(a), pd.Series(b)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(pd.crosstab(pd.Index(a), pd.Index(b)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(pd.crosstab(pd.Categorical(a), pd.Categorical(b)), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.crosstab(pd.Series(a), [pd.Series(b), pd.Series(c)]), pd.DataFrame
        ),
        pd.DataFrame,
    )
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    check(
        assert_type(pd.crosstab(a, b, values=values, aggfunc="sum"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.crosstab(a, b, values=np.array(values), aggfunc="var"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.crosstab(a, b, values=values, aggfunc=np.sum), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.crosstab(a, b, values=pd.Index(values), aggfunc=np.sum), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.crosstab(a, b, values=pd.Series(values), aggfunc=np.sum),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.crosstab(a, b, values=values, aggfunc=np.mean), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.crosstab(a, b, values=values, aggfunc="mean"), pd.DataFrame),
        pd.DataFrame,
    )

    def m(x: pd.Series) -> float:
        # TODO: remove ty ignore astral-sh/ty#4360 astral-sh/ty#4135
        return x.sum() / len(x)  # ty: ignore[unsound-return]

    check(
        assert_type(pd.crosstab(a, b, values=values, aggfunc=m), pd.DataFrame),
        pd.DataFrame,
    )

    def m2(x: pd.Series) -> int:
        return int(x.sum())

    check(
        assert_type(pd.crosstab(a, b, values=values, aggfunc=m2), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.crosstab(a, b, margins=True, margins_name="something"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.crosstab(a, b, margins=True, dropna=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.crosstab(a, b, colnames=["a"], rownames=["b"]), pd.DataFrame),
        pd.DataFrame,
    )
    rownames: list[tuple[str, int]] = [("b", 1)]
    colnames: list[tuple[str]] = [("a",)]
    check(
        assert_type(
            pd.crosstab(a, b, colnames=colnames, rownames=rownames), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(assert_type(pd.crosstab(a, b, normalize=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.crosstab(a, b, normalize=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.crosstab(a, b, normalize="all"), pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.crosstab(a, b, normalize="index"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.crosstab(a, b, normalize="columns"), pd.DataFrame), pd.DataFrame
    )


def test_pivot_extended() -> None:
    df = pd.DataFrame(
        data={
            "col1": ["first", "second", "third", "fourth"],
            "col2": [50, 70, 56, 111],
            "col3": ["A", "B", "B", "A"],
            "col4": [100, 102, 500, 600],
            ("col5",): ["E", "F", "G", "H"],
            ("col6", 6): ["apple", "banana", "cherry", "date"],
            ("col7", "other"): ["apple", "banana", "cherry", "date"],
            dt.date(2000, 1, 1): ["E", "F", "G", "H"],
            dt.datetime(2001, 1, 1, 12): ["E", "F", "G", "H"],
            dt.timedelta(7): ["E", "F", "G", "H"],
            True: ["E", "F", "G", "H"],
            9: ["E", "F", "G", "H"],
            10.0: ["E", "F", "G", "H"],
            (11.0 + 1j): ["E", "F", "G", "H"],
            pd.Timestamp(2002, 1, 1): ["E", "F", "G", "H"],
            pd.Timedelta(1, "D"): ["E", "F", "G", "H"],
        }
    )
    check(
        assert_type(
            pd.pivot(df, index="col1", columns="col3", values="col2"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=[("col5",)], columns=[("col6", 6)], values="col2"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(
                df, index=[("col5",)], columns=[("col6", 6)], values=[("col7", "other")]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=dt.date(2000, 1, 1), columns="col3", values="col2"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(
                df, index=dt.datetime(2001, 1, 1, 12), columns="col3", values="col2"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=dt.timedelta(7), columns="col3", values="col2"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=True, columns="col3", values="col2"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.pivot(df, index=9, columns="col3", values="col2"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=10.0, columns="col3", values="col2"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=(11.0 + 1j), columns="col3", values="col2"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=pd.Timestamp(2002, 1, 1), columns="col3", values="col2"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot(df, index=pd.Timedelta(1, "D"), columns="col3", values="col2"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table() -> None:
    df = pd.DataFrame(
        {
            "A": ["foo", "foo", "foo", "foo", "foo", "bar", "bar", "bar", "bar"],
            "B": ["one", "one", "one", "two", "two", "one", "one", "two", "two"],
            "C": [
                "small",
                "large",
                "large",
                "small",
                "small",
                "large",
                "small",
                "small",
                "large",
            ],
            "D": [1, 2, 2, 3, 3, 4, 5, 6, 7],
            "E": [2, 4, 5, 5, 6, 6, 8, 9, 9],
            ("col5",): ["foo", "foo", "foo", "foo", "foo", "bar", "bar", "bar", "bar"],
            ("col6", 6): [
                "one",
                "one",
                "one",
                "two",
                "two",
                "one",
                "one",
                "two",
                "two",
            ],
            (7, "seven"): [
                "small",
                "large",
                "large",
                "small",
                "small",
                "large",
                "small",
                "small",
                "large",
            ],
        }
    )
    check(
        assert_type(
            pd.pivot_table(
                df, values="D", index=["A", "B"], columns=["C"], aggfunc=np.sum
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=pd.Series(["A", "B"]),
                columns=["C"],
                aggfunc="sum",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=pd.Series(["A", "B"]),
                columns=["C"],
                aggfunc="nunique",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=pd.Series(["A", "B"]),
                columns=["C"],
                aggfunc="ohlc",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=pd.Series(["A", "B"]),
                columns=["C"],
                aggfunc="quantile",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=pd.Series(["A", "B"]),
                columns=["C"],
                aggfunc="rank",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.pivot_table(
                df, values="D", index=["A", "B"], columns="C", aggfunc="mean"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=[(7, "seven")],
                aggfunc=np.sum,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=[("col5",), ("col6", 6)],
                columns=[(7, "seven")],
                aggfunc=np.sum,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df, values="D", index=["A", "B"], columns=["C"], aggfunc="sum"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    def f(x: pd.Series) -> float:
        # TODO: remove ty ignore astral-sh/ty#4360 astral-sh/ty#4135
        return x.sum()  # ty: ignore[unsound-return]

    check(
        assert_type(
            pd.pivot_table(df, values="D", index=["A", "B"], columns=["C"], aggfunc=f),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    def g(x: pd.Series) -> int:
        return int(np.round(x.sum()))

    check(
        assert_type(
            pd.pivot_table(
                df,
                values=["D", "E"],
                index=["A", "B"],
                columns=["C"],
                aggfunc={"D": f, "E": g},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=["C"],
                aggfunc={"D": np.sum},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df, values="D", index=["A", "B"], columns=["C"], aggfunc={"D": "sum"}
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=["C"],
                aggfunc=[f, np.sum, "sum"],
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=["C"],
                aggfunc=np.sum,
                margins=True,
                margins_name="Total",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=["C"],
                aggfunc=np.sum,
                dropna=True,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=["C"],
                aggfunc=np.sum,
                dropna=True,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=["C"],
                aggfunc=np.sum,
                observed=True,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                df,
                values="D",
                index=["A", "B"],
                columns=["C"],
                aggfunc=np.sum,
                sort=False,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    idx = pd.DatetimeIndex(
        ["2011-01-01", "2011-02-01", "2011-01-02", "2011-01-01", "2011-01-02"]
    )
    df = pd.DataFrame(
        {
            "A": [1, 2, 3, 4, 5],
            "dt": pd.date_range("2011-01-01", freq="D", periods=5),
        },
        index=idx,
    )

    df = pd.DataFrame(
        {
            "A": ["good", "bad", "good", "bad", "good"],
            "B": ["one", "two", "one", "three", "two"],
            "X": [2, 5, 4, 20, 10],
        }
    )

    check(
        assert_type(
            pd.pivot_table(
                df, index="A", columns="B", values="X", aggfunc="std", ddof=2
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_string_reduction(sample_df: pd.DataFrame) -> None:
    """Test string aggfunc with reduction functions from ReductionKernelType."""
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="sum"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="mean"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="count"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="min"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="max"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="median"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="std"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="var"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="prod"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="first"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="last"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="sem"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="nunique"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    idx = pd.DatetimeIndex(
        ["2011-01-01", "2011-02-01", "2011-01-02", "2011-01-01", "2011-01-02"]
    )
    df = pd.DataFrame(
        {
            "A": [1, 2, 3, 4, 5],
            "dt": pd.date_range("2011-01-01", freq="D", periods=5),
        },
        index=idx,
    )
    check(
        assert_type(
            pd.pivot_table(
                df, index=Grouper(freq="YE"), columns=Grouper(key="dt", freq="ME")
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_string_transformation(sample_df: pd.DataFrame) -> None:
    """Test string aggfunc with transformation functions from TransformationKernelType."""
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="bfill"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="cummax"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="cummin"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="cumprod"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="cumsum"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="diff"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="ffill"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="pct_change"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="rank"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc="shift"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_numpy_ufunc(sample_df: pd.DataFrame) -> None:
    """Test with df.pivot_table using np.ufunc."""
    # Test with pd.pivot_table using np.ufunc
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.sum
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.mean
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.min
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.max
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.std
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.var
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.prod
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=np.median
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_list(sample_df: pd.DataFrame) -> None:
    """Test with df.pivot_table using list of strings."""
    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=["sum", "mean"]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df,
                values="C",
                index="A",
                columns="B",
                aggfunc=["min", "max", "count"],
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.pivot_table(
                sample_df,
                values="C",
                index="A",
                columns="B",
                aggfunc=[np.sum, np.mean],
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.pivot_table(
                sample_df, values="C", index="A", columns="B", aggfunc=["sum", np.mean]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_dict(sample_df: pd.DataFrame) -> None:
    """Test dict of aggfuncs mapping columns to functions."""
    check(
        assert_type(
            pd.pivot_table(
                sample_df,
                values=["C", "D"],
                index="A",
                columns="B",
                aggfunc={"C": "sum", "D": "mean"},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.pivot_table(
                sample_df,
                values=["C", "D"],
                index="A",
                columns="B",
                aggfunc={"C": "min", "D": "max"},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.pivot_table(
                sample_df,
                values=["C", "D"],
                index="A",
                columns="B",
                aggfunc={"C": np.sum, "D": np.mean},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            pd.pivot_table(
                sample_df,
                values=["C", "D"],
                index="A",
                columns="B",
                aggfunc={"C": "sum", "D": np.mean},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_argmin_and_argmax_return() -> None:
    df = pd.DataFrame({"a": [-1, 0, 1], "b": [1, 2, 3]})
    i = df.a.abs().argmin()
    i1 = df.a.abs().argmax()
    check(assert_type(i, np.int64), np.int64)
    check(assert_type(i1, np.int64), np.int64)


def _ndframe_len(obj: NDFrame) -> None:
    check(assert_type(len(obj), int), int)


def test_ndframe_len() -> None:
    """`len()` works on `NDFrame`, the base of `Series` and `DataFrame` (#1986)."""
    s = pd.Series([1, 2, 3])
    df = pd.DataFrame({"a": [1, 2, 3]})
    check(assert_type(len(s), int), int)
    check(assert_type(len(df), int), int)
    _ndframe_len(s)
    _ndframe_len(df)
