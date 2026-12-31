from __future__ import annotations

from collections import (
    OrderedDict,
    defaultdict,
)
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
)
import csv
from dataclasses import dataclass
import datetime
import io
import itertools
from pathlib import Path
import re
import string
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Never,
    TypeAlias,
    TypeVar,
    assert_never,
    assert_type,
)
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.api.typing import NAType
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.api.typing.aliases import Scalar
from pandas.core.resample import (
    DatetimeIndexResampler,
    Resampler,
)
from pandas.core.window.expanding import Expanding
from pandas.core.window.rolling import Rolling
import pytest
from typing_extensions import TypedDict
import xarray as xr

from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
    check_series_elements,
    pytest_warns_bounded,
    pytest_warns_complex_pandas4,
    pytest_warns_excel_pandas4,
    pytest_warns_inplace_pandas4,
    pytest_warns_listlike_pandas4,
)
from tests._typing import (
    ExtScalarOrNA,
    np_1darray,
    np_2darray,
    np_ndarray,
)

from pandas.io.formats.format import EngFormatter
from pandas.io.formats.style import Styler
from pandas.io.parsers import TextFileReader
from pandas.tseries.offsets import (
    BDay,
    BQuarterEnd,
    MonthEnd,
    Week,
    YearEnd,
)

if TYPE_CHECKING:
    from pandas.core.frame import PandasNamedTuple
else:
    PandasNamedTuple: TypeAlias = tuple


def getCols(k: int) -> str:
    return string.ascii_uppercase[:k]


def makeStringIndex(k: int = 10) -> pd.Index:
    return pd.Index(rands_array(nchars=10, size=k), name=None)  # type: ignore[no-any-return]


def rands_array(nchars: int, size: int) -> np_ndarray:
    chars = np.array(list(string.ascii_letters + string.digits), dtype=(np.str_, 1))
    retval = (
        # TODO: remove the double unused-ignore-comment astral-sh/ty#2681
        np.random.default_rng(  # ty: ignore[no-matching-overload,unused-ignore-comment,unused-ignore-comment]
            2
        )
        .choice(chars, size=nchars * np.prod(size), replace=True)
        .view((np.str_, nchars))
        .reshape(size)
    )
    return retval.astype("O")


def getSeriesData() -> dict[str, pd.Series]:
    _N = 30
    _K = 4

    index = makeStringIndex(_N)
    return {
        c: pd.Series(np.random.default_rng(i).standard_normal(_N), index=index)
        for i, c in enumerate(getCols(_K))
    }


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


def test_types_init() -> None:
    check(
        assert_type(pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]}, index=[2, 1]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.DataFrame(data=[[1, 2, 3], [4, 5, 6]]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.DataFrame(data=itertools.repeat([1, 2, 3], 3)), pd.DataFrame),
        pd.DataFrame,
    )
    with pytest_warns_bounded(
        Pandas4Warning,
        r"Constructing a DataFrame from a list of sequences with mismatched",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(pd.DataFrame(data=(range(i) for i in range(5))), pd.DataFrame),
            pd.DataFrame,
        )
    check(
        assert_type(pd.DataFrame(data=[1, 2, 3, 4], dtype=np.int8), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame(
                np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                columns=["a", "b", "c"],
                dtype=np.int8,
                copy=True,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.DataFrame(0, index=[0, 1], columns=[0, 1]), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_all() -> None:
    df = pd.DataFrame([[False, True], [False, False]], columns=["col1", "col2"])
    check_series(
        assert_type(df.all(), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check(assert_type(df.all(axis=None), np.bool_), np.bool_)


def test_types_any() -> None:
    df = pd.DataFrame([[False, True], [False, False]], columns=["col1", "col2"])
    check_series(
        assert_type(df.any(), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check(assert_type(df.any(axis=None), np.bool_), np.bool_)


def test_types_append() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    df2 = pd.DataFrame({"col1": [10, 20], "col2": [30, 40]})
    if TYPE_CHECKING_INVALID_USAGE:
        df.append(df2)  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]
        df.append([1, 2, 3])  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]
        df.append([[1, 2, 3]])  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]
        df.append({("a", 1): [1, 2, 3], "b": df2}, ignore_index=True)  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]
        df.append({1: [1, 2, 3]}, ignore_index=True)  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]
        df.append({1: [1, 2, 3], "col2": [1, 2, 3]}, ignore_index=True)  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]
        df.append(pd.Series([5, 6]), ignore_index=True)  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]
        df.append(pd.Series([5, 6], index=["col1", "col2"]), ignore_index=True)  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]


def test_types_to_csv(tmp_path: Path) -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.to_csv(), str), str)

    path_str = str(tmp_path / f"{uuid.uuid4()}test0.csv")
    df.to_csv(path_str)
    check(assert_type(pd.read_csv(path_str), pd.DataFrame), pd.DataFrame)

    path = tmp_path / f"{uuid.uuid4()}test1.csv"
    df.to_csv(path)
    check(assert_type(pd.read_csv(path), pd.DataFrame), pd.DataFrame)

    # This keyword was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    path_str = str(tmp_path / f"{uuid.uuid4()}test2.csv")
    with pytest_warns_bounded(
        Pandas4Warning,
        "The 'errors' keyword in DataFrame.to_csv is deprecated",
        lower="3.2.0",
        upper="4.0.0",
    ):
        df.to_csv(path_str, errors="replace")
    check(assert_type(pd.read_csv(path_str), pd.DataFrame), pd.DataFrame)

    # Testing support for binary file handles, added in 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
    df.to_csv(io.BytesIO(), encoding="utf-8", compression="gzip")

    # Testing support for binary file handles, added in 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
    df.to_csv(io.BytesIO(), quoting=csv.QUOTE_ALL, encoding="utf-8", compression="gzip")

    if sys.version_info >= (3, 12):
        path_str = str(tmp_path / f"{uuid.uuid4()}test5.csv")
        df.to_csv(path_str, quoting=csv.QUOTE_STRINGS)

        path_str = str(tmp_path / f"{uuid.uuid4()}test6.csv")
        df.to_csv(path_str, quoting=csv.QUOTE_NOTNULL)


def test_types_to_csv_when_path_passed(tmp_path: Path) -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    path = tmp_path / f"{uuid.uuid4()}test.csv"
    df.to_csv(path)
    check(assert_type(pd.read_csv(path), pd.DataFrame), pd.DataFrame)


def test_types_copy() -> None:
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    check(assert_type(df.copy(), pd.DataFrame), pd.DataFrame)


def test_types_df_to_df_comparison() -> None:
    df = pd.DataFrame(data={"col1": [1, 2]})
    df2 = pd.DataFrame(data={"col1": [3, 2]})
    check(assert_type(df > df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df >= df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df < df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df <= df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df == df2, pd.DataFrame), pd.DataFrame)


def test_types_df_scalar_comparison() -> None:
    df_str = pd.DataFrame({"col": ["bar", "foo"]})
    check(assert_type(df_str.eq("foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str.ne("foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str.lt("foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str.le("foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str.gt("foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str.ge("foo"), pd.DataFrame), pd.DataFrame)

    df_bytes = pd.DataFrame({"col": [b"bar", b"foo"]})
    check(assert_type(df_bytes.eq(b"foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes.ne(b"foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes.lt(b"foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes.le(b"foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes.gt(b"foo"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes.ge(b"foo"), pd.DataFrame), pd.DataFrame)

    df_bool = pd.DataFrame({"col": [False, True]})
    check(assert_type(df_bool.eq(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.ne(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.lt(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.le(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.gt(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.ge(True), pd.DataFrame), pd.DataFrame)

    df_int = pd.DataFrame({"col": [1, 2]})
    check(assert_type(df_int.eq(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.ne(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.lt(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.le(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.gt(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.ge(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.eq(np.int64(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.ne(np.int64(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.lt(np.int64(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.le(np.int64(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.gt(np.int64(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int.ge(np.int64(2)), pd.DataFrame), pd.DataFrame)

    df_float = pd.DataFrame({"col": [1.0, 2.0]})
    check(assert_type(df_float.eq(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.ne(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.lt(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.le(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.gt(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.ge(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.eq(np.float64(2.0)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.ne(np.float64(2.0)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.lt(np.float64(2.0)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.le(np.float64(2.0)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.gt(np.float64(2.0)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float.ge(np.float64(2.0)), pd.DataFrame), pd.DataFrame)

    df_ts = pd.DataFrame({"col": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    check(assert_type(df_ts.eq(pd.Timestamp("2026-01-02")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.ne(pd.Timestamp("2026-01-02")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.lt(pd.Timestamp("2026-01-02")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.le(pd.Timestamp("2026-01-02")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.gt(pd.Timestamp("2026-01-02")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.ge(pd.Timestamp("2026-01-02")), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df_ts.eq(datetime.datetime(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.ne(datetime.datetime(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.lt(datetime.datetime(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.le(datetime.datetime(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.gt(datetime.datetime(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.ge(datetime.datetime(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.eq(np.datetime64("2026-01-02")), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.ne(np.datetime64("2026-01-02")), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.lt(np.datetime64("2026-01-02")), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.le(np.datetime64("2026-01-02")), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.gt(np.datetime64("2026-01-02")), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts.ge(np.datetime64("2026-01-02")), pd.DataFrame), pd.DataFrame
    )

    df_date = pd.DataFrame(
        {"col": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)]}
    )
    check(
        assert_type(df_date.eq(datetime.date(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_date.ne(datetime.date(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_date.lt(datetime.date(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_date.le(datetime.date(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_date.gt(datetime.date(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_date.ge(datetime.date(2026, 1, 2)), pd.DataFrame), pd.DataFrame
    )

    df_td = pd.DataFrame({"col": pd.to_timedelta([1, 2], unit="D")})
    check(assert_type(df_td.eq(pd.Timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.ne(pd.Timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.lt(pd.Timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.le(pd.Timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.gt(pd.Timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.ge(pd.Timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.eq(datetime.timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.ne(datetime.timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.lt(datetime.timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.le(datetime.timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.gt(datetime.timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.ge(datetime.timedelta(days=2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.eq(np.timedelta64(2, "D")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.ne(np.timedelta64(2, "D")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.lt(np.timedelta64(2, "D")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.le(np.timedelta64(2, "D")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.gt(np.timedelta64(2, "D")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td.ge(np.timedelta64(2, "D")), pd.DataFrame), pd.DataFrame)


def test_types_df_extended_scalar_comparison() -> None:
    df = pd.DataFrame({"col": [1.0, None]})
    check(assert_type(df.eq(None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.ne(None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.lt(None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.le(None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.gt(None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.ge(None), pd.DataFrame), pd.DataFrame)

    df_period = pd.DataFrame({"col": pd.period_range("2026-01", periods=2, freq="M")})
    check(
        assert_type(df_period.eq(pd.Period("2026-02", freq="M")), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period.ne(pd.Period("2026-02", freq="M")), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period.lt(pd.Period("2026-02", freq="M")), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period.le(pd.Period("2026-02", freq="M")), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period.gt(pd.Period("2026-02", freq="M")), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period.ge(pd.Period("2026-02", freq="M")), pd.DataFrame),
        pd.DataFrame,
    )

    df_interval = pd.DataFrame({"col": [pd.Interval(0, 1), pd.Interval(1, 2)]})
    check(assert_type(df_interval.eq(pd.Interval(0, 1)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval.ne(pd.Interval(0, 1)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval.lt(pd.Interval(0, 1)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval.le(pd.Interval(0, 1)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval.gt(pd.Interval(0, 1)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval.ge(pd.Interval(0, 1)), pd.DataFrame), pd.DataFrame)

    df_ts = pd.DataFrame({"col": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    check(assert_type(df_ts.eq(pd.NaT), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.ne(pd.NaT), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.lt(pd.NaT), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.le(pd.NaT), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.gt(pd.NaT), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts.ge(pd.NaT), pd.DataFrame), pd.DataFrame)

    df_nullable = pd.DataFrame({"col": pd.array([1, 2], dtype="Int64")})
    check(assert_type(df_nullable.eq(pd.NA), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable.ne(pd.NA), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable.lt(pd.NA), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable.le(pd.NA), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable.gt(pd.NA), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable.ge(pd.NA), pd.DataFrame), pd.DataFrame)

    df_bool = pd.DataFrame({"col": [False, True]})
    check(assert_type(df_bool.eq(np.bool_(True)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.ne(np.bool_(True)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.lt(np.bool_(True)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.le(np.bool_(True)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.gt(np.bool_(True)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool.ge(np.bool_(True)), pd.DataFrame), pd.DataFrame)


def test_types_df_complex_scalar_comparison() -> None:
    df = pd.DataFrame({"col": [1j, 2j]})
    check(assert_type(df.eq(1j), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.ne(1j), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.eq(np.complex128(1j)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.ne(np.complex128(1j)), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        df.lt(1j)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.le(1j)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.gt(1j)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.ge(1j)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.lt(np.complex128(1j))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.le(np.complex128(1j))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.gt(np.complex128(1j))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.ge(np.complex128(1j))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_df_ordering_scalar() -> None:
    df_str = pd.DataFrame({"col": ["bar", "foo"]})
    check(assert_type(df_str < "foo", pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str <= "foo", pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str > "foo", pd.DataFrame), pd.DataFrame)
    check(assert_type(df_str >= "foo", pd.DataFrame), pd.DataFrame)

    df_bytes = pd.DataFrame({"col": [b"bar", b"foo"]})
    check(assert_type(df_bytes < b"foo", pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes <= b"foo", pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes > b"foo", pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bytes >= b"foo", pd.DataFrame), pd.DataFrame)

    df_bool = pd.DataFrame({"col": [False, True]})
    check(assert_type(df_bool < True, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool <= True, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool > True, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool >= True, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool < np.bool_(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool <= np.bool_(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool > np.bool_(True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_bool >= np.bool_(True), pd.DataFrame), pd.DataFrame)

    df_int = pd.DataFrame({"col": [1, 2]})
    check(assert_type(df_int < 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int <= 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int > 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int >= 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int < np.int64(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int <= np.int64(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int > np.int64(2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_int >= np.int64(2), pd.DataFrame), pd.DataFrame)

    df_float = pd.DataFrame({"col": [1.0, 2.0]})
    check(assert_type(df_float < 2.0, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float <= 2.0, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float > 2.0, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float >= 2.0, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float < np.float64(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float <= np.float64(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float > np.float64(2.0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_float >= np.float64(2.0), pd.DataFrame), pd.DataFrame)

    df_ts = pd.DataFrame({"col": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    check(assert_type(df_ts < pd.Timestamp("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts <= pd.Timestamp("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts > pd.Timestamp("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts >= pd.Timestamp("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df_ts < datetime.datetime(2026, 1, 2), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts <= datetime.datetime(2026, 1, 2), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts > datetime.datetime(2026, 1, 2), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df_ts >= datetime.datetime(2026, 1, 2), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(df_ts < np.datetime64("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts <= np.datetime64("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts > np.datetime64("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts >= np.datetime64("2026-01-02"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts < pd.NaT, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts <= pd.NaT, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts > pd.NaT, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_ts >= pd.NaT, pd.DataFrame), pd.DataFrame)

    df_date = pd.DataFrame(
        {"col": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)]}
    )
    check(assert_type(df_date < datetime.date(2026, 1, 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_date <= datetime.date(2026, 1, 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_date > datetime.date(2026, 1, 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_date >= datetime.date(2026, 1, 2), pd.DataFrame), pd.DataFrame)

    df_td = pd.DataFrame({"col": pd.to_timedelta([1, 2], unit="D")})
    check(assert_type(df_td < pd.Timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td <= pd.Timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td > pd.Timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td >= pd.Timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td < datetime.timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td <= datetime.timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td > datetime.timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td >= datetime.timedelta(days=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td < np.timedelta64(2, "D"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td <= np.timedelta64(2, "D"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td > np.timedelta64(2, "D"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_td >= np.timedelta64(2, "D"), pd.DataFrame), pd.DataFrame)

    df_period = pd.DataFrame({"col": pd.period_range("2026-01", periods=2, freq="M")})
    check(
        assert_type(df_period < pd.Period("2026-02", freq="M"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period <= pd.Period("2026-02", freq="M"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period > pd.Period("2026-02", freq="M"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df_period >= pd.Period("2026-02", freq="M"), pd.DataFrame),
        pd.DataFrame,
    )

    df_interval = pd.DataFrame({"col": [pd.Interval(0, 1), pd.Interval(1, 2)]})
    check(assert_type(df_interval < pd.Interval(1, 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval <= pd.Interval(1, 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval > pd.Interval(1, 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df_interval >= pd.Interval(1, 2), pd.DataFrame), pd.DataFrame)

    df_nullable = pd.DataFrame({"col": pd.array([1, 2], dtype="Int64")})
    check(assert_type(df_nullable < pd.NA, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable <= pd.NA, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable > pd.NA, pd.DataFrame), pd.DataFrame)
    check(assert_type(df_nullable >= pd.NA, pd.DataFrame), pd.DataFrame)


def test_types_df_ordering_listlike() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    check(assert_type(df < [2, 3], pd.DataFrame), pd.DataFrame)
    check(assert_type(df <= [2, 3], pd.DataFrame), pd.DataFrame)
    check(assert_type(df > [2, 3], pd.DataFrame), pd.DataFrame)
    check(assert_type(df >= [2, 3], pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type(df < (2, 3), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type(df <= (2, 3), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type(df > (2, 3), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type(df >= (2, 3), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(df < range(2, 4), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(df <= range(2, 4), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(df > range(2, 4), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(df >= range(2, 4), pd.DataFrame), pd.DataFrame)
    check(assert_type(df < np.array([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df <= np.array([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df > np.array([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df >= np.array([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df < pd.Index([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df <= pd.Index([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df > pd.Index([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df >= pd.Index([2, 3]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df < pd.Series([2, 3], index=["a", "b"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df <= pd.Series([2, 3], index=["a", "b"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df > pd.Series([2, 3], index=["a", "b"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df >= pd.Series([2, 3], index=["a", "b"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df < pd.array([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df <= pd.array([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df > pd.array([2, 3]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df >= pd.array([2, 3]), pd.DataFrame), pd.DataFrame)

    with pytest_warns_complex_pandas4():
        check(assert_type(df < [2j, 3j], pd.DataFrame), pd.DataFrame)
    with pytest_warns_complex_pandas4():
        check(assert_type(df <= [2j, 3j], pd.DataFrame), pd.DataFrame)
    with pytest_warns_complex_pandas4():
        check(assert_type(df > [2j, 3j], pd.DataFrame), pd.DataFrame)
    with pytest_warns_complex_pandas4():
        check(assert_type(df >= [2j, 3j], pd.DataFrame), pd.DataFrame)
    with pytest_warns_complex_pandas4():
        check(assert_type(df < np.array([2j, 3j]), pd.DataFrame), pd.DataFrame)
    with pytest_warns_complex_pandas4():
        check(assert_type(df <= np.array([2j, 3j]), pd.DataFrame), pd.DataFrame)
    with pytest_warns_complex_pandas4():
        check(assert_type(df > np.array([2j, 3j]), pd.DataFrame), pd.DataFrame)
    with pytest_warns_complex_pandas4():
        check(assert_type(df >= np.array([2j, 3j]), pd.DataFrame), pd.DataFrame)


def test_types_df_ordering_reflected() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    check(assert_type(2 < df, pd.DataFrame), pd.DataFrame)
    check(assert_type(2 <= df, pd.DataFrame), pd.DataFrame)
    check(assert_type(2 > df, pd.DataFrame), pd.DataFrame)
    check(assert_type(2 >= df, pd.DataFrame), pd.DataFrame)
    check(assert_type([2, 3] < df, pd.DataFrame), pd.DataFrame)
    check(assert_type([2, 3] <= df, pd.DataFrame), pd.DataFrame)
    check(assert_type([2, 3] > df, pd.DataFrame), pd.DataFrame)
    check(assert_type([2, 3] >= df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type((2, 3) < df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type((2, 3) <= df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type((2, 3) > df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type((2, 3) >= df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(range(2, 4) < df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(range(2, 4) <= df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(range(2, 4) > df, pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(range(2, 4) >= df, pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.Series([2, 3], index=["a", "b"]) < df, pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.Series([2, 3], index=["a", "b"]) <= df, pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.Series([2, 3], index=["a", "b"]) > df, pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.Series([2, 3], index=["a", "b"]) >= df, pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(pd.Index([2, 3]) < df, pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.Index([2, 3]) <= df, pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.Index([2, 3]) > df, pd.DataFrame), pd.DataFrame)
    check(assert_type(pd.Index([2, 3]) >= df, pd.DataFrame), pd.DataFrame)


def test_types_df_ordering_none() -> None:
    df = pd.DataFrame({"col": [1, 2]})
    check(assert_type(df < None, pd.DataFrame), pd.DataFrame)
    check(assert_type(df <= None, pd.DataFrame), pd.DataFrame)
    check(assert_type(df > None, pd.DataFrame), pd.DataFrame)
    check(assert_type(df >= None, pd.DataFrame), pd.DataFrame)
    check(assert_type(None < df, pd.DataFrame), pd.DataFrame)
    check(assert_type(None <= df, pd.DataFrame), pd.DataFrame)
    check(assert_type(None > df, pd.DataFrame), pd.DataFrame)
    check(assert_type(None >= df, pd.DataFrame), pd.DataFrame)


def test_types_df_ordering_complex_scalar() -> None:
    df = pd.DataFrame({"col": [1, 2]})
    if TYPE_CHECKING_INVALID_USAGE:
        _0 = df < 1j  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _4 = 1j < df  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = df <= 1j  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _5 = 1j <= df  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = df > 1j  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _6 = 1j > df  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _3 = df >= 1j  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _7 = 1j >= df  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        df.__lt__(np.complex128(1j))  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.__le__(np.complex128(1j))  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.__gt__(np.complex128(1j))  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.__ge__(np.complex128(1j))  # type: ignore[operator] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_head_tail() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.head(1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.tail(1), pd.DataFrame), pd.DataFrame)


def test_types_assign() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})

    check(
        assert_type(df.assign(col3=lambda frame: frame.sum(axis=1)), pd.DataFrame),
        pd.DataFrame,
    )
    df["col3"] = df.sum(axis=1)

    df = pd.DataFrame({"a": [1, 2, 3]})
    check(
        assert_type(
            df.assign(
                b=lambda df: range(len(df)),
                c=lambda _: [10, 20, 30],
                d=lambda _: (10, 20, 30),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.assign(b=range(len(df)), c=[10, 20, 30]), pd.DataFrame),
        pd.DataFrame,
    )

    df = pd.DataFrame()
    check(assert_type(df.assign(a=[], b=()), pd.DataFrame), pd.DataFrame)

    check(
        assert_type(pd.DataFrame({"x": [1]}).assign(y=pd.col("x") + 1), pd.DataFrame),
        pd.DataFrame,
    )


def test_assign() -> None:
    df = pd.DataFrame({"a": [1, 2, 3], 1: [4, 5, 6]})

    my_unnamed_func = (  # pyright: ignore[reportUnknownVariableType]
        lambda df: df["a"] * 2
    )

    def my_named_func_1(df: pd.DataFrame) -> pd.Series[str]:
        return df["a"]

    def my_named_func_2(df: pd.DataFrame) -> pd.Series:
        return df["a"]

    check(assert_type(df.assign(c=lambda df: df["a"] * 2), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.assign(c=lambda df: df["a"].index), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.assign(c=lambda df: df["a"].to_numpy()), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.assign(c=lambda df: df["a"].max()), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.assign(c=df["a"] * 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.assign(c=df["a"].index), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.assign(c=df["a"].to_numpy()), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.assign(c=2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.assign(c=my_unnamed_func), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.assign(c=my_named_func_1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.assign(c=my_named_func_2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.assign(c=None), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.assign(foo=lambda df: df.get("abc", None)), pd.DataFrame),
        pd.DataFrame,
    )


def test_select() -> None:
    df = pd.DataFrame(
        {
            "first_name": ["John", "Alice", "Bob"],
            "last_name": ["Smith", "Cooper", "Marley"],
            "age": [61, 22, 35],
        }
    )
    check(assert_type(df.select("first_name", "age"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select(["last_name", "age"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select(pd.Index(["age"])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select(pd.Series(["age"])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select(np.array(["age"])), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            df.select("first_name", pd.col("age"), age_months=pd.col("age") * 12),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.select(["first_name"], age_next=lambda d: d["age"] + 1), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.select([pd.col("age"), "last_name"]), pd.DataFrame), pd.DataFrame
    )
    if TYPE_CHECKING_INVALID_USAGE:
        # a list cannot be mixed with further positional arguments
        df.select(["first_name"], "age")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_sample() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    # GH 67
    check(assert_type(df.sample(frac=0.5), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.sample(n=1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.sample(n=1, random_state=np.random.default_rng()), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.sample(n=1, axis=1), pd.DataFrame), pd.DataFrame)


def test_types_nlargest_nsmallest() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.nlargest(1, "col1"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.nsmallest(1, "col2"), pd.DataFrame), pd.DataFrame)


def test_types_filter() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.filter(items=["col1"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(regex="co.*"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(like="1"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(pd.col("col1") > 1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(lambda d: d["col1"] > 1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(cond=pd.col("col1") > 1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(cond=df["col1"] > 1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.filter(cond=np.array([True, False])), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.filter(cond=[False, True], axis=1), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.filter(cond=pd.Index([True, False]), axis=1), pd.DataFrame),
        pd.DataFrame,
    )
    mask = pd.array([True, None], dtype="boolean")
    check(assert_type(df.filter(cond=mask, na=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(cond=[True, None]), pd.DataFrame), pd.DataFrame)
    arrow_mask = pd.array([True, None], dtype="bool[pyarrow]")
    check(assert_type(df.filter(cond=arrow_mask), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(cond=lambda _: arrow_mask), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.filter(cond=lambda d: d["col1"] > 1, na="raise"), pd.DataFrame),
        pd.DataFrame,
    )
    # GH964 Docs state `items` is `list-like`
    check(
        assert_type(df.filter(items=("col2", "col2", 1, (4,))), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.filter(["col1"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(items=df.columns), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(items=pd.Series(["col1"])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(items=np.array(["col1"])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(items=pd.array(["col1"])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.filter(items=range(2), axis=0), pd.DataFrame), pd.DataFrame)
    if TYPE_CHECKING_INVALID_USAGE:
        df.filter(cond=(True, False))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.filter(cond=mask, na="ignore")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.filter("col1")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.filter(items="col1")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.filter([["col1"]])  # type: ignore[type-var] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.filter(items=[["col1"]])  # type: ignore[type-var] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_types_setting() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    df["col1"] = 1
    df[df == 1] = 7


def test_types_drop() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.drop("col1", axis=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(columns=["col1"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(columns=pd.Index(["col1"])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(columns={"col1"}), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(columns=iter(["col1"])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop([0]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(index=[0]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(index=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(labels=0), pd.DataFrame), pd.DataFrame)

    with pytest_warns_inplace_pandas4("DataFrame"):
        check(assert_type(df.drop([0, 0], inplace=True), None), type(None))

    to_drop: list[str] = ["col1"]
    check(assert_type(df.drop(columns=to_drop), pd.DataFrame), pd.DataFrame)
    # GH 302
    check(assert_type(df.drop(pd.Index([1])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(index=pd.Index([1])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop(columns=pd.Index(["col1"])), pd.DataFrame), pd.DataFrame)

    # https://github.com/microsoft/python-type-stubs/issues/58
    df1 = pd.DataFrame(columns=["a", "b", "c"])
    df2 = pd.DataFrame(columns=["a", "c"])
    check(assert_type(df1.drop(columns=df2.columns), pd.DataFrame), pd.DataFrame)


def test_arguments_drop() -> None:
    # GH 950
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    if TYPE_CHECKING_INVALID_USAGE:
        df.drop()  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.drop([0], columns=["col1"])  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.drop([0], index=[0])  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    def _never_checker0() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(df.drop(columns=None), Never)

    def _never_checker1() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(df.drop(index=None), Never)

    def _never_checker2() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(df.drop(None), Never)


def test_types_dropna() -> None:
    df = pd.DataFrame(data={"col1": [np.nan, np.nan], "col2": [3, np.nan]})
    check(assert_type(df.dropna(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.dropna(ignore_index=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.dropna(axis=1, thresh=1), pd.DataFrame), pd.DataFrame)

    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(
                df.dropna(axis=0, how="all", subset=["col1"], inplace=True), None
            ),
            type(None),
        )

    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(
                df.dropna(
                    axis=0, how="all", subset=["col1"], inplace=True, ignore_index=False
                ),
                None,
            ),
            type(None),
        )


def test_types_drop_duplicates() -> None:
    # GH#59237
    df = pd.DataFrame(
        {
            "AAA": ["foo", "bar", "foo", "bar", "foo", "bar", "bar", "foo"],
            "B": ["one", "one", "two", "two", "two", "two", "one", "two"],
            "C": [1, 1, 2, 2, 2, 2, 1, 2],
            "D": range(8),
        }
    )

    check(assert_type(df.drop_duplicates(["AAA"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop_duplicates(("AAA",)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop_duplicates("AAA"), pd.DataFrame), pd.DataFrame)

    with pytest_warns_inplace_pandas4("DataFrame"):
        check(assert_type(df.drop_duplicates("AAA", inplace=True), None), type(None))

    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(
                df.drop_duplicates("AAA", inplace=False, ignore_index=True),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )

    check(assert_type(df.drop_duplicates({"AAA"}), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.drop_duplicates({"AAA": None}), pd.DataFrame), pd.DataFrame)


def test_types_fillna() -> None:
    df = pd.DataFrame(data={"col1": [np.nan, np.nan], "col2": [3, np.nan]})
    check(assert_type(df.fillna(0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.fillna(0, axis=1, inplace=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.fillna(0, axis=None, limit=None), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.fillna(value={"col1": 0}, limit=1), pd.DataFrame), pd.DataFrame
    )

    missing = pd.DataFrame({"col": [pd.NA]})
    check(assert_type(missing.fillna(pd.NaT), pd.DataFrame), pd.DataFrame)

    timestamps = pd.DataFrame({"col": [pd.Timestamp("2020-01-01"), pd.NaT]})
    check(assert_type(timestamps.fillna(pd.NaT), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        df.fillna()  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[missing-argument] # ty: ignore[missing-argument]


def test_types_sort_index() -> None:
    df = pd.DataFrame(data={"col1": [1, 2, 3, 4]}, index=[5, 1, 3, 2])
    df2 = pd.DataFrame(data={"col1": [1, 2, 3, 4]}, index=["a", "b", "c", "d"])
    check(assert_type(df.sort_index(), pd.DataFrame), pd.DataFrame)
    level1 = (1, 2)
    check(
        assert_type(df.sort_index(ascending=False, level=level1), pd.DataFrame),
        pd.DataFrame,
    )
    level2: list[str] = ["a", "b", "c"]
    check(assert_type(df2.sort_index(level=level2), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.sort_index(ascending=False, level=3), pd.DataFrame), pd.DataFrame
    )
    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(df.sort_index(kind="mergesort", inplace=True), None),
            type(None),
        )


# This was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_sort_index_with_key() -> None:
    df = pd.DataFrame(data={"col1": [1, 2, 3, 4]}, index=["a", "b", "C", "d"])
    check(
        assert_type(df.sort_index(key=lambda k: k.str.lower()), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_set_index() -> None:
    df = pd.DataFrame(
        data={"col1": [1, 2, 3, 4], "col2": ["a", "b", "c", "d"]}, index=[5, 1, 3, 2]
    )
    check(assert_type(df.set_index("col1"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.set_index("col1", drop=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.set_index("col1", append=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.set_index(["col1", "col2"]), pd.DataFrame), pd.DataFrame)
    with pytest_warns_inplace_pandas4("DataFrame"):
        check(assert_type(df.set_index("col1", inplace=True), None), type(None))
    # GH 140
    check(
        assert_type(df.set_index(pd.Index(["w", "x", "y", "z"])), pd.DataFrame),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        df.set_index("col1", verify_integrity=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_query() -> None:
    df = pd.DataFrame(data={"col1": [1, 2, 3, 4], "col2": [3, 0, 1, 7]})
    check(assert_type(df.query("col1 > col2"), pd.DataFrame), pd.DataFrame)
    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(df.query("col1 % col2 == 0", inplace=True), None),
            type(None),
        )


def test_types_query_kwargs() -> None:
    df = pd.DataFrame(data={"col1": [1, 2, 3, 4], "col2": [3, 0, 1, 7]})
    check(
        assert_type(
            df.query("col1 > col2", parser="pandas", engine="numexpr"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(
                df.query(
                    "col1 > col2", parser="pandas", engine="numexpr", inplace=True
                ),
                None,
            ),
            type(None),
        )


def test_types_eval() -> None:
    df = pd.DataFrame(data={"col1": [1, 2, 3, 4], "col2": [3, 0, 1, 7]})
    with pytest_warns_inplace_pandas4("DataFrame"):
        check(assert_type(df.eval("E = col1 > col2", inplace=True), None), type(None))
    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(df.eval("C = col1 % col2 == 0", inplace=True), None),
            type(None),
        )
    check(
        assert_type(
            df.eval("E = col1 > col2"),
            "Scalar | np_ndarray | pd.DataFrame | pd.Series[Any, DtypeObj]",
        ),
        pd.DataFrame,
    )


def test_types_sort_values() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.sort_values("col1"), pd.DataFrame), pd.DataFrame)
    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(df.sort_values("col1", ascending=False, inplace=True), None),
            type(None),
        )
    check(
        assert_type(
            df.sort_values(by=["col1", "col2"], ascending=[True, False]), pd.DataFrame
        ),
        pd.DataFrame,
    )

    # https://github.com/microsoft/python-type-stubs/issues/38
    check(
        assert_type(
            pd.DataFrame({"x": [12, 34], "y": [78, 9]}).sort_values(
                ["x", "y"], ascending=[True, False]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_types_sort_values_with_key() -> None:
    # This was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(
        assert_type(df.sort_values(by="col1", key=lambda k: -k), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_shift() -> None:
    df = pd.DataFrame(
        data={"col1": [1, 1], "col2": [3, 4]}, index=pd.date_range("2020", periods=2)
    )
    check(assert_type(df.shift(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(-1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(freq="1D"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(freq=BDay(1)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(freq=BQuarterEnd(5)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(freq=MonthEnd(3)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(freq=Week(4)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(freq=YearEnd(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(freq=None, fill_value=None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift([1, 2]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift([1, 2], fill_value=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift((1, 2), freq="1D"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift([1, 2], suffix="_x"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.shift(periods=[0, 1], suffix="_x", fill_value=0), pd.DataFrame),
        pd.DataFrame,
    )
    periods = np.array([1, 2], dtype=np.int64)
    check(assert_type(df.shift(periods), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.shift(periods, fill_value=0), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        df.shift(freq="1D", fill_value=4)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        df.shift(1, freq="1D", axis=0, fill_value=4)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.shift([1, 2], freq="1D", axis=0, fill_value=4)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.shift(1, suffix="_x")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_rank() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.rank(axis=0, na_option="bottom"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rank(method="min", pct=True), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.rank(method="dense", ascending=True), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.rank(method="first", numeric_only=True), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_mean() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check_series(
        assert_type(df.mean(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(df.mean(axis=0), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check(assert_type(df.mean(axis=None), Scalar), np.floating)
    check(assert_type(df.groupby(level=0).mean(), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(
            df.mean(axis=1, skipna=True, numeric_only=False), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_types_median() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check_series(
        assert_type(df.median(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(df.median(axis=0), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(assert_type(df.median(axis=None), Scalar), np.floating)
    check(assert_type(df.groupby(level=0).median(), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(
            df.median(axis=1, skipna=True, numeric_only=False),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.Float64DType,
    )


def test_types_iterrows() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    with pytest_warns_bounded(
        Pandas4Warning, "iterrows is deprecated", lower="3.2.0", upper="4.0.0"
    ):
        check(assert_type(df.iterrows(), "Iterator[tuple[Hashable, pd.Series[Any, DtypeObj]]]"), Iterable, tuple)  # type: ignore[deprecated] # pyright: ignore[reportDeprecated] # pyrefly: ignore[deprecated] # ty: ignore[deprecated]
    with pytest_warns_bounded(
        Pandas4Warning, "iterrows is deprecated", lower="3.2.0", upper="4.0.0"
    ):
        t1, t2 = next(df.iterrows())  # type: ignore[deprecated] # pyright: ignore[reportDeprecated] # pyrefly: ignore[deprecated] # ty: ignore[deprecated]
    check(assert_type(t1, Hashable), Hashable)
    check_series(assert_type(t2, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType)


def test_types_itertuples() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.itertuples(), Iterator[PandasNamedTuple]), Iterator, tuple)
    check(
        assert_type(
            df.itertuples(index=False, name="Foobar"), Iterator[PandasNamedTuple]
        ),
        Iterator,
        tuple,
    )
    check(
        assert_type(df.itertuples(index=False, name=None), Iterator[tuple[Any, ...]]),
        Iterator,
        object,
    )

    for t1 in df.itertuples():
        check(assert_type(t1, PandasNamedTuple), tuple)
        check(assert_type(t1.col1, ExtScalarOrNA), int)
        assert t1.__class__.__name__ == "Pandas"
        assert isinstance(t1.Index, int)
        assert isinstance(t1.col2, int)
        for k in [0, 1, 2]:
            assert isinstance(t1[k], int)

    for t1 in df.itertuples(name="FooBar"):
        check(assert_type(t1, PandasNamedTuple), tuple)
        assert t1.__class__.__name__ == "FooBar"
        assert isinstance(t1.Index, int)
        assert isinstance(t1.col1, int)
        assert isinstance(t1.col2, int)
        for k in [0, 1, 2]:
            assert isinstance(t1[k], int)


def test_types_items() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(
        assert_type(df.items(), "Iterator[tuple[Hashable, pd.Series[Any, DtypeObj]]]"),
        Iterator,
        tuple,
    )

    for t1, t2 in df.items():
        check(assert_type(t1, Hashable), Hashable)
        check_series(assert_type(t2, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType)


def test_frame_iterator() -> None:
    """Test iterator methods for a dataframe GH1217."""
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})

    check(
        assert_type(next(df.items()), "tuple[Hashable, pd.Series[Any, DtypeObj]]"),
        tuple,
    )
    with pytest_warns_bounded(
        Pandas4Warning, "iterrows is deprecated", lower="3.2.0", upper="4.0.0"
    ):
        check(assert_type(next(df.iterrows()), "tuple[Hashable, pd.Series[Any, DtypeObj]]"), tuple)  # type: ignore[deprecated] # pyright: ignore[reportDeprecated] # pyrefly: ignore[deprecated] # ty: ignore[deprecated]
    check(assert_type(next(df.itertuples()), PandasNamedTuple), tuple)


def test_types_sum() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check_series(
        assert_type(df.sum(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(df.sum(axis=1), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )


def test_types_cumsum() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.cumsum(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumsum(axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumsum(axis=None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumsum(numeric_only=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumsum(numeric_only=False), pd.DataFrame), pd.DataFrame)


def test_types_cummin() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.cummin(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummin(axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummin(axis=None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummin(numeric_only=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummin(numeric_only=False), pd.DataFrame), pd.DataFrame)


def test_types_cummax() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.cummax(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummax(axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummax(axis=None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummax(numeric_only=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cummax(numeric_only=False), pd.DataFrame), pd.DataFrame)


def test_types_cumprod() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.cumprod(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumprod(axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumprod(axis=None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumprod(numeric_only=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cumprod(numeric_only=False), pd.DataFrame), pd.DataFrame)


def test_types_min() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check_series(
        assert_type(df.min(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(df.min(axis=0), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check(assert_type(df.min(axis=None), Scalar), np.integer)


def test_types_max() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check_series(
        assert_type(df.max(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(df.max(axis=0), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check(assert_type(df.max(axis=None), Scalar), np.integer)


def test_types_quantile() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.quantile([0.25, 0.5]), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.quantile(0.75), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(df.quantile(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    # GH 81
    check(assert_type(df.quantile(np.array([0.25, 0.75])), pd.DataFrame), pd.DataFrame)


def test_dataframe_clip() -> None:
    """Test different clipping combinations for dataframe."""
    df = pd.DataFrame(data={"col1": [20, 12], "col2": [3, 14]})
    df2 = pd.DataFrame({"col1": [10, 15], "col2": [5, 1]})
    if TYPE_CHECKING_INVALID_USAGE:
        df.clip(lower=pd.Series([4, 5]), upper=None, axis=None)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.clip(lower=None, upper=pd.Series([4, 5]), axis=None)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.clip(lower=pd.Series([1, 2]), upper=pd.Series([4, 5]), axis=None)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.copy().clip(lower=pd.Series([1, 2]), upper=None, axis=None, inplace=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.copy().clip(lower=None, upper=pd.Series([1, 2]), axis=None, inplace=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.copy().clip(lower=pd.Series([4, 5]), upper=pd.Series([1, 2]), axis=None, inplace=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        # bounds must be orderable against numbers or datetimes, not strings
        df.clip(["1", "2"])  # type: ignore[list-item] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.clip(upper=pd.Index(["1", "2"]))  # type: ignore[arg-type] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    check(
        assert_type(df.clip(lower=None, upper=None, axis=None), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=5, upper=None, axis=None), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.clip(lower=None, upper=15, axis=None), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=None, upper=None, axis=None, inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=5, upper=None, axis=None, inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=None, upper=15, axis=None, inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )

    check(
        assert_type(df.clip(lower=None, upper=None, axis=0), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(df.clip(lower=5, upper=None, axis=0), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(lower=None, upper=15, axis=0), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.clip(lower=pd.Series([1, 2]), upper=None, axis=0), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, upper=pd.Series([1, 2]), axis=0), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=None, upper=None, axis="index", inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=5, upper=None, axis="index", inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=None, upper=15, axis="index", inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=pd.Series([1, 2]), upper=None, axis="index", inplace=True),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=None, upper=pd.Series([1, 2]), axis="index", inplace=True),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, upper=None, axis="index"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=5, upper=None, axis="index"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, upper=15, axis="index"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=df2, upper=df2), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=pd.Series([1, 2]), upper=None, axis="index"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=None, upper=pd.Series([1, 2]), axis="index"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=None, upper=None, axis=0, inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=5, upper=None, axis=0, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, upper=15, axis=0, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=df2, upper=df2, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )

    # list-like bounds aligned to the columns
    check(assert_type(df.clip([1, 2], [4, 5]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip(lower=[1, 2]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip(upper=[4.5, 5.5]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip(None, [4, 5]), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("tuple"):
        check(assert_type(df.clip((1, 2), (4, 5)), pd.DataFrame), pd.DataFrame)
    with pytest_warns_listlike_pandas4("range"):
        check(assert_type(df.clip(range(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip([1, 2], 4, axis=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip([1, 2], axis="columns"), pd.DataFrame), pd.DataFrame)

    dates = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2022-01-01"])})
    lower = pd.Timestamp("2021-01-01")
    check(assert_type(dates.clip(lower=[lower]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(dates.clip(lower=pd.DatetimeIndex([lower])), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(dates.clip(lower=lower), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(dates.clip(upper=[datetime.datetime(2021, 1, 1)]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            dates.clip(lower=np.array(["2021-01-01"], dtype="datetime64[ns]")),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    deltas = pd.DataFrame({"delta": pd.to_timedelta(["1D", "3D"])})
    check(
        assert_type(deltas.clip(upper=[pd.Timedelta("2D")]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(deltas.clip(upper=pd.TimedeltaIndex(["2D"])), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(deltas.clip(lower=datetime.timedelta(days=2)), pd.DataFrame),
        pd.DataFrame,
    )

    # array-like bounds other than Series don't need an axis
    check(assert_type(df.clip(np.array([1, 2]), [4, 5]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(upper=np.array([[15, 13], [4, 5]])), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.clip(pd.Index([1, 2])), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(pd.Index([1, 2]), np.array([4, 5]), axis=1), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(pd.array([1, 2], dtype="Int64"), upper=None, axis=1), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(upper=pd.Index([4, 5], dtype="Int64"), axis="columns"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(pd.array([1, 2], dtype="Int64"), upper=None), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=pd.Index([4, 5], dtype="Int64")), pd.DataFrame),
        pd.DataFrame,
    )
    # a Series bound with an axis can be mixed with other bounds
    check(
        assert_type(df.clip(pd.Series([1, 2]), 15, axis=0), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.clip([1, 2], pd.Series([14, 15]), axis=0), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(np.array([1, 2]), upper=pd.Series([14, 15]), axis="index"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # without lower
    check(assert_type(df.clip(upper=None, axis=None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip(upper=15, axis=None), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(upper=None, axis=None, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=15, axis=None, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )

    check(assert_type(df.clip(upper=None, axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip(upper=15, axis=0), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(upper=df2), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=pd.Series([1, 2]), axis=0), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=None, axis="index", inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=15, axis="index", inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(upper=pd.Series([1, 2]), axis="index", inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(assert_type(df.clip(upper=None, axis="index"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip(upper=15, axis="index"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(upper=pd.Series([1, 2]), axis="index"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=None, axis=0, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=15, axis=0, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(upper=df2, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )

    # without upper
    check(
        assert_type(df.clip(lower=None, axis=None), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.clip(lower=5, axis=None), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(lower=None, axis=None, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=5, axis=None, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, axis=None, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )

    check(assert_type(df.clip(lower=None, axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.clip(lower=5, axis=0), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.clip(lower=pd.Series([1, 2]), axis=0), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, axis="index", inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=5, axis="index", inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.clip(lower=pd.Series([1, 2]), axis="index", inplace=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, axis="index"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=5, axis="index"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=df2), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=pd.Series([1, 2]), axis="index"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=None, axis=0, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=5, axis=0, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.clip(lower=df2, inplace=True), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_abs() -> None:
    df = pd.DataFrame(data={"col1": [-5, 1], "col2": [3, -14]})
    check(assert_type(df.abs(), pd.DataFrame), pd.DataFrame)


def test_types_var() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [1, 4]})
    check_series(
        assert_type(df.var(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(df.var(axis=1, ddof=1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            df.var(skipna=True, numeric_only=False), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_types_std() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [1, 4]})
    check_series(
        assert_type(df.std(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(df.std(axis=1, ddof=1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            df.std(skipna=True, numeric_only=False), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_types_mode() -> None:
    df = pd.DataFrame(data={"col1": [2, 1, 1], "col2": [1, 4, 4]})
    check(assert_type(df.mode(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mode(axis=1), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.mode(numeric_only=True, dropna=False), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_idxmin() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check_series(
        assert_type(df.idxmin(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(df.idxmin(axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_types_idxmax() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check_series(
        assert_type(df.idxmax(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(df.idxmax(axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


# This was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_value_counts() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [1, 4]})
    check_series(
        assert_type(df.value_counts(), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(df.value_counts(normalize=True), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )


def test_types_unique() -> None:
    # This is really more for of a Series test
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [1, 4]})
    # TODO: astral-sh/ty#2182
    check(
        assert_type(  # ty: ignore[type-assertion-failure]
            df["col1"].unique(), np_1darray
        ),
        np_1darray,
        np.integer,
    )


def test_types_apply() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4], "col3": [5, 6]})

    def returns_scalar(_: pd.Series, _extra: int = 0) -> int:
        return 2

    def returns_scalar_na(x: pd.Series) -> int | NAType:
        return 2 if (x < 5).all() else pd.NA

    def returns_series(x: pd.Series, _extra: int = 0) -> pd.Series:
        return x**2

    def returns_listlike_of_2(_: pd.Series, _extra: int = 0) -> tuple[int, int]:
        return (7, 8)

    def returns_listlike_of_3(_: pd.Series, _extra: int = 0) -> tuple[int, int, int]:
        return (7, 8, 9)

    def returns_dict(_: pd.Series, _extra: int = 0) -> dict[str, int]:
        return {"col4": 7, "col5": 8}

    # GH 1001
    @dataclass
    class Row:
        a: int
        b: int

    def make_row(row: pd.Series) -> Row:
        return Row(a=row["a"], b=row["b"])

    def make_row_raw(values: np.ndarray) -> Row:  # noqa: TID251
        return Row(a=int(values[0]), b=int(values[1]))

    def make_row_extra(row: pd.Series, extra: int) -> Row:
        return Row(a=int(row["a"]) + extra, b=int(row["b"]))

    # Misc checks
    check(assert_type(df.apply(np.exp), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.apply(str), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )

    # GH 393
    def gethead(s: pd.Series, y: int) -> pd.Series:
        return s.head(y)

    check(assert_type(df.apply(gethead, args=(4,)), pd.DataFrame), pd.DataFrame)

    # GH 1896: first parameter is named func at runtime
    check(assert_type(df.apply(func=np.exp), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.apply(func=returns_scalar), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # Check various return types for default result_type (None) with default axis (0)
    check_series(
        assert_type(df.apply(returns_scalar), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(df.apply(returns_scalar_na), "pd.Series[int, DtypeObj]"),
        np.dtypes.ObjectDType,
        int,
    )
    check(assert_type(df.apply(returns_series), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.apply(returns_listlike_of_3), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.apply(returns_dict), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )

    # Check various return types for result_type="expand" with default axis (0)
    check_series(
        # Note that technically it does not make sense
        # to pass a result_type of "expand" to a scalar return
        assert_type(
            df.apply(returns_scalar, result_type="expand"), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(
        assert_type(df.apply(returns_series, result_type="expand"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.apply(returns_listlike_of_3, result_type="expand"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.apply(returns_dict, result_type="expand"), pd.DataFrame),
        pd.DataFrame,
    )

    # Check various return types for result_type="reduce" with default axis (0)
    check_series(
        # Note that technically it does not make sense
        # to pass a result_type of "reduce" to a scalar return
        assert_type(
            df.apply(returns_scalar, result_type="reduce"), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        # Note that technically it does not make sense
        # to pass a result_type of "reduce" to a series return
        assert_type(
            df.apply(returns_series, result_type="reduce"), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.ObjectDType,  # This technically returns a pd.Series[pd.Series], but typing does not support that
    )
    check_series(
        assert_type(
            df.apply(returns_listlike_of_3, result_type="reduce"),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
    )
    check_series(
        assert_type(
            df.apply(returns_dict, result_type="reduce"), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.ObjectDType,
    )

    # Check various return types for default result_type (None) with axis=1
    check_series(
        assert_type(df.apply(returns_scalar, axis=1), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(df.apply(returns_scalar_na, axis=1), "pd.Series[int, DtypeObj]"),
        np.dtypes.ObjectDType,
    )
    check(assert_type(df.apply(returns_series, axis=1), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(
            df.apply(returns_listlike_of_3, axis=1), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.ObjectDType,
    )
    check_series(
        assert_type(df.apply(returns_dict, axis=1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )
    rows = pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4]})
    check_series(
        assert_type(rows.apply(make_row, axis=1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Row,
    )
    check_series(
        assert_type(rows.apply(make_row, axis="columns"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        Row,
    )
    check_series(
        assert_type(
            rows.apply(func=make_row, axis=1, raw=False, result_type=None),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
        Row,
    )
    check_series(
        assert_type(
            rows.apply(lambda row: Row(a=row["a"], b=row["b"]), axis=1),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
        Row,
    )
    check_series(
        assert_type(
            rows.apply(make_row_raw, axis=1, raw=True), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.ObjectDType,
        Row,
    )
    for args in ((1,), [1]):
        check_series(
            assert_type(
                rows.apply(make_row_extra, axis=1, args=args),
                "pd.Series[Any, DtypeObj]",
            ),
            np.dtypes.ObjectDType,
            Row,
        )

    # Check various return types for result_type="expand" with axis=1
    check_series(
        # Note that technically it does not make sense
        # to pass a result_type of "expand" to a scalar return
        assert_type(
            df.apply(returns_scalar, axis=1, result_type="expand"),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(
        assert_type(
            df.apply(returns_series, axis=1, result_type="expand"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.apply(returns_listlike_of_3, axis=1, result_type="expand"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.apply(returns_dict, axis=1, result_type="expand"), pd.DataFrame),
        pd.DataFrame,
    )

    # Check various return types for result_type="reduce" with axis=1
    check_series(
        # Note that technically it does not make sense
        # to pass a result_type of "reduce" to a scalar return
        assert_type(
            df.apply(returns_scalar, axis=1, result_type="reduce"),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(
        # Note that technically it does not make sense
        # to pass a result_type of "reduce" to a series return
        assert_type(
            df.apply(returns_series, axis=1, result_type="reduce"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check_series(
        assert_type(
            df.apply(returns_listlike_of_3, axis=1, result_type="reduce"),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
    )
    check_series(
        assert_type(
            df.apply(returns_dict, axis=1, result_type="reduce"),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
    )

    # Check various return types for result_type="broadcast" with axis=0 and axis=1
    check(
        # Note that technically it does not make sense
        # to pass a result_type of "broadcast" to a scalar return
        assert_type(df.apply(returns_scalar, result_type="broadcast"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.apply(returns_series, result_type="broadcast"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        # Can only broadcast a list-like of 2 elements, not 3, because there are 2 rows
        assert_type(
            df.apply(returns_listlike_of_2, result_type="broadcast"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        # Note that technically it does not make sense
        # to pass a result_type of "broadcast" to a scalar return
        assert_type(
            df.apply(returns_scalar, axis=1, result_type="broadcast"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.apply(returns_series, axis=1, result_type="broadcast"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            # Can only broadcast a list-like of 3 elements, not 2,
            # as there are 3 columns
            df.apply(returns_listlike_of_3, axis=1, result_type="broadcast"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    # Since dicts will be assigned to elements of np.ndarray inside broadcasting,
    # we need to use a DataFrame with object dtype to make the assignment possible.
    df2 = pd.DataFrame({"col1": ["a", "b"], "col2": ["c", "d"]})
    check(
        assert_type(df2.apply(returns_dict, result_type="broadcast"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df2.apply(returns_dict, axis=1, result_type="broadcast"), pd.DataFrame
        ),
        pd.DataFrame,
    )

    # Test various other positional/keyword argument combinations
    # to ensure all overloads are supported
    check_series(
        assert_type(df.apply(returns_scalar, axis=0), "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            df.apply(returns_scalar, axis=0, result_type=None),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            df.apply(returns_scalar, 0, False, None), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            df.apply(returns_scalar, 0, False, result_type=None),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            df.apply(returns_scalar, 0, raw=False, result_type=None),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )

    # pandas-dev/pandas-stubs#2105
    check_series(
        assert_type(
            df.apply(returns_scalar, axis=1, raw=False, result_type=None, args=()),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            df.apply(returns_scalar, axis="columns", raw=True),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            df.apply(returns_listlike_of_3, axis=1, raw=False),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
    )
    check_series(
        assert_type(
            df.apply(returns_dict, axis="columns", raw=False),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
    )
    check(
        assert_type(
            df.apply(func=returns_series, axis="columns", raw=False), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.apply(returns_series, axis=1, raw=False, result_type="reduce"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.apply(gethead, axis="columns", args=(1,)), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.apply(returns_series, 1, False, result_type="expand"), pd.DataFrame
        ),
        pd.DataFrame,
    )

    for args in ((1,), [1]):
        check_series(
            assert_type(
                df.apply(returns_scalar, args=args), "pd.Series[int, DtypeObj]"
            ),
            np.dtypes.Int64DType,
            np.integer,
        )
        check(
            assert_type(df.apply(returns_series, args=args), pd.DataFrame), pd.DataFrame
        )
        check(
            assert_type(df.apply(returns_listlike_of_3, args=args), pd.DataFrame),
            pd.DataFrame,
        )
        check_series(
            assert_type(df.apply(returns_dict, args=args), "pd.Series[Any, DtypeObj]"),
            np.dtypes.ObjectDType,
        )
        check_series(
            assert_type(
                df.apply(returns_scalar, result_type="expand", args=args),
                "pd.Series[int, DtypeObj]",
            ),
            np.dtypes.Int64DType,
            np.integer,
        )
        check(
            assert_type(
                df.apply(returns_listlike_of_3, result_type="expand", args=args),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )
        check_series(
            assert_type(
                df.apply(returns_listlike_of_3, result_type="reduce", args=args),
                "pd.Series[Any, DtypeObj]",
            ),
            np.dtypes.ObjectDType,
        )
        check(
            assert_type(
                df.apply(returns_scalar, result_type="broadcast", args=args),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )
        check_series(
            assert_type(
                df.apply(returns_series, result_type="reduce", args=args),
                "pd.Series[Any, DtypeObj]",
            ),
            np.dtypes.ObjectDType,
        )
        check_series(
            assert_type(
                df.apply(returns_scalar, axis=1, args=args), "pd.Series[int, DtypeObj]"
            ),
            np.dtypes.Int64DType,
            np.integer,
        )
        check_series(
            assert_type(
                df.apply(returns_listlike_of_3, axis=1, args=args),
                "pd.Series[Any, DtypeObj]",
            ),
            np.dtypes.ObjectDType,
        )
        check(
            assert_type(df.apply(returns_series, axis=1, args=args), pd.DataFrame),
            pd.DataFrame,
        )
        check(
            assert_type(
                df.apply(returns_series, axis=1, result_type="reduce", args=args),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )
        check_series(
            assert_type(
                df.apply(returns_scalar, raw=True, args=args),
                "pd.Series[int, DtypeObj]",
            ),
            np.dtypes.Int64DType,
            np.integer,
        )
        check_series(
            assert_type(
                df.apply(returns_scalar, axis="columns", raw=True, args=args),
                "pd.Series[int, DtypeObj]",
            ),
            np.dtypes.Int64DType,
            np.integer,
        )
        check(
            assert_type(df.apply(gethead, 0, False, None, args), pd.DataFrame),
            pd.DataFrame,
        )

    def make_object(_: pd.Series) -> object:
        return object()

    if TYPE_CHECKING_INVALID_USAGE:
        df.apply(returns_scalar, False, axis=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_scalar, False, axis="columns")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_listlike_of_3, False, axis=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_dict, False, axis="columns")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, False, axis=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, False, axis="columns")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, False, axis=1, result_type="reduce")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, False, axis="columns", result_type="reduce")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_scalar, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_listlike_of_3, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_dict, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_scalar, result_type="expand", args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_listlike_of_3, result_type="expand", args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_listlike_of_3, result_type="reduce", args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_scalar, result_type="broadcast", args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, result_type="reduce", args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_scalar, axis=1, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_listlike_of_3, axis=1, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, axis=1, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(returns_series, axis=1, result_type="reduce", args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(gethead, args="abc")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(gethead, args=b"abc")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        rows.apply(make_row_extra, axis=1, args=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(make_object, axis=2)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(make_object, axis=1, result_type="invalid")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(make_object, axis=1, raw="invalid")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(object(), axis=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.apply(make_object, False, axis=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_map() -> None:
    # GH774
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    check(assert_type(df.map(lambda x: x**2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.map(np.exp), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.map(str), pd.DataFrame), pd.DataFrame)
    # na_action parameter was added in 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
    check(assert_type(df.map(np.exp, na_action="ignore"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.map(str, na_action=None), pd.DataFrame), pd.DataFrame)


def test_types_bool_removed() -> None:
    # `bool()` was removed from `NDFrame` in pandas 2.1
    df = pd.DataFrame(data={"col1": [1]})
    if TYPE_CHECKING_INVALID_USAGE:
        df.bool()  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]


def test_types_melt() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.melt(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.melt(id_vars=["col1"], value_vars=["col2"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.melt(
                id_vars=["col1"],
                value_vars=["col2"],
                var_name="someVariable",
                value_name="someValue",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(assert_type(pd.melt(df), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.melt(df, id_vars=["col1"], value_vars=["col2"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.melt(
                df,
                id_vars=["col1"],
                value_vars=["col2"],
                var_name="someVariable",
                value_name="someValue",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_types_pivot() -> None:
    df = pd.DataFrame(
        data={
            "col1": ["first", "second", "third", "fourth"],
            "col2": [50, 70, 56, 111],
            "col3": ["A", "B", "B", "A"],
            "col4": [100, 102, 500, 600],
        }
    )
    check(
        assert_type(
            df.pivot(index="col1", columns="col3", values="col2"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.pivot(index="col1", columns="col3"), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(
            df.pivot(index="col1", columns="col3", values=["col2", "col4"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(assert_type(df.pivot(columns="col3"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.pivot(columns="col3", values="col2"), pd.DataFrame), pd.DataFrame
    )


def test_types_pivot_table() -> None:
    df = pd.DataFrame(
        data={
            "col1": ["first", "second", "third", "fourth"],
            "col2": [50, 70, 56, 111],
            "col3": ["A", "B", "C", "D"],
            "col4": [100, 102, 500, 600],
        }
    )
    check(
        assert_type(
            df.pivot_table(index="col1", columns="col3", values=["col2", "col4"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.pivot_table(
                index=df["col1"].name,
                columns=df["col3"].name,
                values=[df["col2"].name, df["col4"].name],
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.pivot_table(
                index="col1", columns="col3", values=["col2", "col4"], aggfunc="sum"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.pivot_table(
                index="col1", aggfunc={"col2": "mean", "col4": ["min", "max"]}
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.pivot_table(
                index="col1", columns="col3", values=["col2", "col4"], aggfunc="nunique"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.pivot_table(
                index="col1", columns="col3", values=["col2", "col4"], aggfunc="ohlc"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.pivot_table(
                index="col1",
                columns="col3",
                values=["col2", "col4"],
                aggfunc="quantile",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # test passing kwargs for the aggfunc to pivot_table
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

    if TYPE_CHECKING_INVALID_USAGE:
        df.pivot_table(index="col1", aggfunc={"col2": ["not_a_function"]})  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-assignment] # ty: ignore[invalid-argument-type]


def test_pivot_table_aggfunc_string_reduction(sample_df: pd.DataFrame) -> None:
    """Test string aggfunc with reduction functions from ReductionKernelType."""
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="sum"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="mean"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="count"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="min"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="max"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="median"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="std"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="var"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="prod"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="first"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="last"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="sem"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc="nunique"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_string_transformation(sample_df: pd.DataFrame) -> None:
    """Test string aggfunc with transformation functions from TransformationKernelType."""
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="bfill"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="cummax"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="cummin"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc="cumprod"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="cumsum"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="diff"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="ffill"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc="pct_change"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="rank"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc="shift"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_numpy_ufunc(sample_df: pd.DataFrame) -> None:
    """Test with df.pivot_table using np.ufunc."""
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc=np.sum),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc=np.mean),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc=np.min),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc=np.max),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc=np.std),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc=np.var),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(values="C", index="A", columns="B", aggfunc=np.prod),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=np.median
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_list(sample_df: pd.DataFrame) -> None:
    """Test with df.pivot_table using list of strings."""
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=["sum", "mean"]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=["min", "max", "count"]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=["std", "var", "median"]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=["first", "last", "nunique"]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=[np.sum, np.mean]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=[np.min, np.max]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=["sum", np.mean]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            sample_df.pivot_table(
                values="C", index="A", columns="B", aggfunc=[np.sum, "mean", np.max]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_aggfunc_dict(sample_df: pd.DataFrame) -> None:
    """Test dict of aggfuncs mapping columns to functions."""
    check(
        assert_type(
            sample_df.pivot_table(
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
            sample_df.pivot_table(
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
            sample_df.pivot_table(
                values=["C", "D"],
                index="A",
                columns="B",
                aggfunc={"C": "nunique", "D": "count"},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            sample_df.pivot_table(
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
            sample_df.pivot_table(
                values=["C", "D"],
                index="A",
                columns="B",
                aggfunc={"C": "sum", "D": np.mean},
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_pivot_table_sort() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6], "d": [7, 8]})

    check(
        assert_type(
            df.pivot_table(values="a", index="b", columns="c", sort=True), pd.DataFrame
        ),
        pd.DataFrame,
    )


def test_types_merge() -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
    df2 = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [0, 1, 0]})
    check(assert_type(df.merge(df2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.merge(df2, on="col1"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.merge(df2, on="col1", how="left"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.merge(df2, on=["col1", "col2"], how="left"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.merge(df2, on=("col1", "col2"), how="left"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.merge(df2, on=("col1", "col2"), how="left", suffixes=(None, "s")),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.merge(df2, on=("col1", "col2"), how="left", suffixes=("t", "s")),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.merge(df2, on=("col1", "col2"), how="left", suffixes=("a", None)),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(assert_type(df.merge(df2, how="cross"), pd.DataFrame), pd.DataFrame)  # GH 289
    columns = ["col1", "col2"]
    check(assert_type(df.merge(df2, on=columns), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        df.merge(df2, copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]

    # https://github.com/microsoft/python-type-stubs/issues/60
    df1 = pd.DataFrame([["a", 1], ["b", 2]], columns=["let", "num"]).set_index("let")
    s2 = df1["num"]
    check(
        assert_type(pd.merge(s2, df1, left_index=True, right_index=True), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_plot() -> None:
    if TYPE_CHECKING:  # skip pytest
        df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
        df.plot.hist()
        df.plot.scatter(x="col2", y="col1")


def test_types_window() -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
    check(assert_type(df.expanding(), "Expanding[pd.DataFrame]"), Expanding)
    if TYPE_CHECKING_INVALID_USAGE:
        df.expanding(axis=1)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.rolling(2, axis=1, center=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.expanding(axis=1, center=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]

    check(assert_type(df.rolling(2), "Rolling[pd.DataFrame]"), Rolling)

    check(
        assert_type(df.rolling(2).agg("max"), pd.DataFrame),
        pd.DataFrame,
    )
    # TODO: remove ty ignores astral-sh/ty#3131
    check(
        assert_type(  # ty: ignore[type-assertion-failure]
            df.rolling(2).agg(max),  # ty: ignore[no-matching-overload]
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.rolling(2).agg([max, min]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.rolling(2).agg({"col2": max}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.rolling(2).agg({"col2": [max, min]}), pd.DataFrame),
        pd.DataFrame,
    )

    check(
        assert_type(df.rolling(2).agg(["max", "min"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.rolling(2).agg({"col2": "max"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.rolling(2).agg({"col2": ["max", "min"]}), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_cov() -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
    check(assert_type(df.cov(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.cov(min_periods=1), pd.DataFrame), pd.DataFrame)
    # ddof param was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    check(assert_type(df.cov(ddof=2), pd.DataFrame), pd.DataFrame)


def test_types_to_numpy() -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
    check(assert_type(df.to_numpy(), np_2darray), np_2darray)
    check(assert_type(df.to_numpy(dtype="str", copy=True), np_2darray), np_2darray)
    # na_value param was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    check(assert_type(df.to_numpy(na_value=0), np_2darray), np_2darray)

    df = pd.DataFrame(data={"col1": [1, 1, 2]}, dtype=np.complex128)
    check(assert_type(df.to_numpy(na_value=0), np_2darray), np_2darray)
    check(assert_type(df.to_numpy(na_value=np.int32(4)), np_2darray), np_2darray)
    check(assert_type(df.to_numpy(na_value=np.float16(3.68)), np_2darray), np_2darray)
    check(
        assert_type(df.to_numpy(na_value=np.complex128(3.8, -493.2)), np_2darray),
        np_2darray,
    )


def test_frame_array_shape() -> None:
    df = pd.DataFrame([[1, 0], [0, 1]])
    check(assert_type(df.__array__(), np_2darray), np_2darray)
    check(assert_type(df.__array__("f8"), np_2darray), np_2darray)
    check(assert_type(df.__array__(np.dtype(np.float64)), np_2darray), np_2darray)
    check(assert_type(df.__array__(copy=True), np_2darray), np_2darray)
    check(assert_type(np.asarray(df, "f8"), np_ndarray), np_ndarray)


def test_to_markdown(tmp_path: Path) -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
    check(assert_type(df.to_markdown(), str), str)
    check(assert_type(df.to_markdown(None), str), str)
    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing 'buf' as a keyword argument to DataFrame.to_markdown is deprecated",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check(assert_type(df.to_markdown(buf=None, mode="wt"), str), str)
    # index param was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    check(assert_type(df.to_markdown(index=False), str), str)
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    check(assert_type(df.to_markdown(path_str), None), type(None))
    check(assert_type(df.to_markdown(path), None), type(None))
    sio = io.StringIO()
    check(assert_type(df.to_markdown(sio), None), type(None))


def test_types_to_feather(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
    path = tmp_path / f"{uuid.uuid4()}.feather"
    path_str = str(path)
    df.to_feather(path_str)
    # kwargs for pyarrow.feather.write_feather added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    df.to_feather(
        path_str, compression="zstd", compression_level=3, chunksize=2, version=2
    )

    # to_feather has been able to accept a buffer since pandas 1.0.0
    # See https://pandas.pydata.org/docs/whatsnew/v1.0.0.html
    # Docstring and type were updated in 1.2.0.
    # https://github.com/pandas-dev/pandas/pull/35408
    with path.open("wb") as file:
        df.to_feather(file)


# compare() method added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_compare() -> None:
    df1 = pd.DataFrame(
        data={"col1": [1, 1, 2, 1], "col2": [2, None, 1, 2], "col3": [3, 4, 3, 2]}
    )
    df2 = pd.DataFrame(
        data={"col1": [1, 2, 5, 6], "col2": [3, 4, 1, 1], "col3": [3, 4, 3, 2]}
    )
    check(assert_type(df1.compare(df2), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            df2.compare(df1, align_axis=0, keep_shape=True, keep_equal=True),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_types_agg() -> None:
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]], columns=["A", "B", "C"])
    check_series(
        assert_type(df.agg("min"), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check(assert_type(df.agg(["min", "max"]), pd.DataFrame), pd.DataFrame)

    check_series(
        assert_type(df.agg(min), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check(assert_type(df.agg([min, max]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            df.agg(x=("A", max), y=("B", "min"), z=("C", np.mean)), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.agg({"A": ["min", "max"], "B": "min"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.agg({"A": ["mean"]}), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.agg("mean", axis=1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(df.agg({"A": "mean"}), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(df.agg({"A": "mean", "B": "sum"}), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_types_aggregate() -> None:
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]], columns=["A", "B", "C"])
    check_series(
        assert_type(df.aggregate("min"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(assert_type(df.aggregate(["min", "max"]), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.aggregate(min), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check(assert_type(df.aggregate([min, max]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.aggregate({"A": [min, max], "B": min}), pd.DataFrame),
        pd.DataFrame,
    )

    check(
        assert_type(df.aggregate({"A": ["min", "max"], "B": "min"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.aggregate({"A": ["mean"]}), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.aggregate("mean", axis=1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(df.aggregate({"A": "mean"}), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            df.aggregate({"A": "mean", "B": "sum"}), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )

    # aggregate resolves a string `func` via getattr, so the set of valid
    # strings is open-ended and not limited to reduction kernels.
    check_series(
        assert_type(df.aggregate("memory_usage"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )


def test_types_transform() -> None:
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]], columns=["A", "B", "C"])
    check(assert_type(df.transform("abs"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transform(abs), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transform(["abs", "sqrt"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transform([abs, np.sqrt]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.transform({"A": ["abs", "sqrt"], "B": "abs"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.transform({"A": [abs, np.sqrt], "B": abs}), pd.DataFrame),
        pd.DataFrame,
    )
    # transform resolves a string `func` via getattr, like aggregate, so
    # these are not restricted to a closed set of kernels.
    check(assert_type(df.transform("round"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transform("clip"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transform("astype", 0, "float64"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transform("add", 0, 1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transform("interpolate"), pd.DataFrame), pd.DataFrame)


def test_types_describe() -> None:
    df = pd.DataFrame(
        data={
            "col1": [1, 2, -4],
            "col2": [
                np.datetime64("2000-01-01"),
                np.datetime64("2010-01-01"),
                np.datetime64("2010-01-01"),
            ],
        }
    )
    check(assert_type(df.describe(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.describe(percentiles=[0.5], include="all"), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.describe(exclude=[np.number]), pd.DataFrame), pd.DataFrame)


def test_types_to_string() -> None:
    df = pd.DataFrame(
        data={
            "col1": [1, None, -4],
            "col2": [
                np.datetime64("2000-01-01"),
                np.datetime64("2010-01-01"),
                np.datetime64("2010-01-01"),
            ],
        }
    )
    check(
        assert_type(
            df.to_string(
                index=True,
                col_space=2,
                header=["a", "b"],
                na_rep="0",
                justify="left",
                max_rows=2,
                min_rows=0,
                max_cols=2,
                show_dimensions=True,
                line_width=3,
            ),
            str,
        ),
        str,
    )
    # col_space accepting list or dict added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    check(assert_type(df.to_string(col_space=[1, 2]), str), str)
    check(assert_type(df.to_string(col_space={"col1": 1, "col2": 3}), str), str)


def test_dataframe_to_string_float_fmt() -> None:
    """Test the different argument types for float_format."""
    df = pd.DataFrame(
        {"values": [2.304, 1.1, 3487392, 13.4732894237, 14.3, 18.0, 17.434, 19.3]}
    )
    check(assert_type(df.to_string(), str), str)

    def _formatter(x: float) -> str:
        return f"{x:.2f}"

    check(assert_type(df.to_string(float_format=_formatter), str), str)
    check(
        assert_type(
            df.to_string(float_format=EngFormatter(accuracy=2, use_eng_prefix=False)),
            str,
        ),
        str,
    )
    check(assert_type(df.to_string(float_format="%.2f"), str), str)


def test_types_to_html() -> None:
    df = pd.DataFrame(
        data={
            "col1": [1, None, -4],
            "col2": [
                np.datetime64("2000-01-01"),
                np.datetime64("2010-01-01"),
                np.datetime64("2010-01-01"),
            ],
        }
    )
    check(
        assert_type(
            df.to_html(
                index=True,
                col_space=2,
                header=True,
                na_rep="0",
                justify="left",
                max_rows=2,
                max_cols=2,
                show_dimensions=True,
            ),
            str,
        ),
        str,
    )
    # col_space accepting list or dict added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
    check(assert_type(df.to_html(col_space=[1, 2]), str), str)
    check(assert_type(df.to_html(col_space={"col1": 1, "col2": 3}), str), str)


def test_at_time() -> None:
    df = pd.DataFrame(
        {"a": [1, 2, 3]}, index=pd.date_range("2020", periods=3, freq="12h")
    )
    check(assert_type(df.at_time("12:00"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.at_time(datetime.time(12), axis=None), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.T.at_time("12:00", axis=1), pd.DataFrame), pd.DataFrame)


def test_between_time() -> None:
    df = pd.DataFrame(
        {"a": [1, 2, 3]}, index=pd.date_range("2020", periods=3, freq="12h")
    )
    check(assert_type(df.between_time("00:00", "01:00"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            df.between_time(
                datetime.time(0), datetime.time(1), inclusive="left", axis=None
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.T.between_time("00:00", "01:00", axis="columns"), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_resample() -> None:
    df = pd.DataFrame({"values": [2, 11, 3, 13, 14, 18, 17, 19]})
    df["date"] = pd.date_range("01/01/2018", periods=8, freq="W")
    df.resample("20min", origin="epoch", offset=pd.Timedelta(2, "minutes"), on="date")
    df.resample("20min", origin="epoch", offset=datetime.timedelta(2), on="date")
    df.resample(pd.Timedelta(20, "minutes"), origin="epoch", on="date")
    df.resample(datetime.timedelta(minutes=20), origin="epoch", on="date")


def test_types_from_dict() -> None:
    check(
        assert_type(
            pd.DataFrame.from_dict(
                {"col_1": [3, 2, 1, 0], "col_2": ["a", "b", "c", "d"]}
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict({1: [3, 2, 1, 0], 2: ["a", "b", "c", "d"]}),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict({"a": {1: 2}, "b": {3: 4, 1: 4}}, orient="index"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict({"a": {"row1": 2}, "b": {"row2": 4, "row1": 4}}),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict({"a": (1, 2, 3), "b": (2, 4, 5)}), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict(
                data={"col_1": {"a": 1}, "col_2": {"a": 1, "b": 2}}, orient="columns"
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    # orient param accepting "tight" added in 1.4.0 https://pandas.pydata.org/docs/whatsnew/v1.4.0.html
    check(
        assert_type(
            pd.DataFrame.from_dict(
                data={
                    "index": [("a", "b"), ("a", "c")],
                    "columns": [("x", 1), ("y", 2)],
                    "data": [[1, 3], [2, 4]],
                    "index_names": ["n1", "n2"],
                    "column_names": ["z1", "z2"],
                },
                orient="tight",
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    # added following #896
    data = {"l1": [1, 2, 3], "l2": [4, 5, 6]}
    # testing `dtype`
    check(
        assert_type(
            pd.DataFrame.from_dict(data, orient="index", dtype="float"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict(data, orient="index", dtype=float), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict(data, orient="index", dtype=None), pd.DataFrame
        ),
        pd.DataFrame,
    )
    # testing `columns`
    check(
        assert_type(
            pd.DataFrame.from_dict(data, orient="index", columns=["a", "b", "c"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_dict(
                data, orient="index", columns=[1.0, 2, datetime.datetime.now()]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        pd.DataFrame.from_dict(data, orient="columns", columns=["a", "b", "c"])  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_pipe() -> None:
    def resampler_foo(resampler: Resampler[pd.DataFrame]) -> pd.DataFrame:
        assert isinstance(resampler, Resampler)
        return pd.DataFrame(resampler)

    val = (
        pd.DataFrame(
            {
                "price": [10, 11, 9, 13, 14, 18, 17, 19],
                "volume": [50, 60, 40, 100, 50, 100, 40, 50],
            }
        )
        .assign(week_starting=pd.date_range("01/01/2018", periods=8, freq="W"))
        .resample("MS", on="week_starting")
        .pipe(resampler_foo)
    )

    def foo(df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(df)

    df = pd.DataFrame({"a": [1], "b": [2]})
    check(assert_type(val, pd.DataFrame), pd.DataFrame)

    check(assert_type(df.pipe(foo), pd.DataFrame), pd.DataFrame)

    def bar(val: Styler) -> Styler:
        return val

    check(assert_type(df.style.pipe(bar), Styler), Styler)

    def baz(val: Styler) -> str:
        return val.to_latex()

    check(assert_type(df.style.pipe(baz), str), str)

    def qux(
        df: pd.DataFrame,
        positional_only: int,
        /,
        argument_1: list[float],
        argument_2: str,
        *,
        keyword_only: tuple[int, int],
    ) -> pd.DataFrame:
        return pd.DataFrame(df)

    check(
        assert_type(
            df.pipe(qux, 1, [1.0, 2.0], argument_2="hi", keyword_only=(1, 2)),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        df.pipe(  # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            qux,
            "a",  # type: ignore[arg-type] # pyright: ignore[reportArgumentType]
            [1.0, 2.0],
            argument_2="hi",
            keyword_only=(1, 2),
        )
        df.pipe(  # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            qux,
            1,
            [1.0, "b"],  # type: ignore[list-item] # pyright: ignore[reportArgumentType]
            argument_2="hi",
            keyword_only=(1, 2),
        )
        df.pipe(  # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            qux,
            1,
            [1.0, 2.0],
            argument_2=11,  # type: ignore[arg-type] # pyright: ignore[reportArgumentType]
            keyword_only=(1, 2),
        )
        df.pipe(  # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            qux,
            1,
            [1.0, 2.0],
            argument_2="hi",
            keyword_only=(1,),  # type: ignore[arg-type] # pyright: ignore[reportArgumentType]
        )
        df.pipe(  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            qux,
            1,
            [1.0, 2.0],
            argument_3="hi",  # pyright: ignore[reportCallIssue]
            keyword_only=(1, 2),
        )
        df.pipe(  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            qux,
            1,
            [1.0, 2.0],
            11,
            (1, 2),  # pyright: ignore[reportCallIssue]
        )
        df.pipe(  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            qux,
            positional_only=1,  # pyright: ignore[reportCallIssue]
            argument_1=[1.0, 2.0],
            argument_2=11,
            keyword_only=(1, 2),
        )

    def dataframe_not_first_arg(_: int, df: pd.DataFrame) -> pd.DataFrame:
        return df

    check(
        assert_type(
            df.pipe(
                (
                    dataframe_not_first_arg,
                    "df",
                ),
                1,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        df.pipe(  # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            (
                dataframe_not_first_arg,  # type: ignore[arg-type]
                1,  # pyright: ignore[reportArgumentType]
            ),
            1,
        )
        df.pipe(  # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
            (
                1,  # type: ignore[arg-type] # pyright: ignore[reportArgumentType]
                "df",
            ),
            1,
        )


# set_flags() method added in 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
def test_types_set_flags() -> None:
    check(
        assert_type(
            pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"]).set_flags(
                allows_duplicate_labels=False
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame([[1, 2], [8, 9]], columns=["A", "A"]).set_flags(
                allows_duplicate_labels=True
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.DataFrame([[1, 2], [8, 9]], columns=["A", "A"]), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_to_parquet(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("fastparquet")
    df = pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"]).set_flags(
        allows_duplicate_labels=False
    )
    path = tmp_path / str(uuid.uuid4())
    df.to_parquet(path)
    # to_parquet() returns bytes when no path given since 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
    check(assert_type(df.to_parquet(), bytes), bytes)


def test_types_to_latex() -> None:
    df = pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"])
    check(
        assert_type(
            df.to_latex(
                columns=["A"], label="some_label", caption="some_caption", multirow=True
            ),
            str,
        ),
        str,
    )
    check(
        assert_type(df.to_latex(escape=False, decimal=",", column_format="r"), str), str
    )
    # position param was added in 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
    check(assert_type(df.to_latex(position="some"), str), str)
    check(assert_type(df.to_latex(caption=("cap1", "cap2")), str), str)

    # https://github.com/pandas-dev/pandas-stubs/issues/1647
    formatters: dict[str, Callable[[float], str]] = {"A": lambda x: f"{x:.2f}"}
    check(assert_type(df.to_latex(formatters=formatters), str), str)


def test_types_explode() -> None:
    df = pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"])
    check(assert_type(df.explode("A"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.explode("A", ignore_index=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.explode("A", ignore_index=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.explode(["A", "B"]), pd.DataFrame), pd.DataFrame)


def test_types_rename() -> None:
    df = pd.DataFrame(columns=["a"])
    col_map = {"a": "b"}
    check(assert_type(df.rename(columns=col_map), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename(columns={"a": "b"}), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename(columns={1: "b"}), pd.DataFrame), pd.DataFrame)
    # Apparently all of these calls are accepted by pandas
    check(assert_type(df.rename(columns={None: "b"}), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename(columns={"": "b"}), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.rename(columns=lambda s: s.upper()), pd.DataFrame), pd.DataFrame
    )

    df_multiindex = pd.DataFrame(
        columns=pd.Index([("a", 1), ("a", 2)], tupleize_cols=False)
    )
    check(
        assert_type(df_multiindex.rename(columns={(1, 2): ("b", "a")}), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_rename_inplace() -> None:
    """Test DataFrame.rename with inplace argument."""
    df = pd.DataFrame(columns=["a"])

    with pytest_warns_inplace_pandas4("DataFrame"):
        check(
            assert_type(df.rename(columns={"a": "b"}, inplace=True), None), type(None)
        )

    check(assert_type(df.rename(columns={"a": "b"}), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        df.rename(columns={"a": "b"}, copy=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_rename_axis() -> None:
    df = pd.DataFrame({"col_name": [1, 2, 3]})
    df.index.name = "a"
    df.columns.name = "b"

    # Rename axes with `mapper` and `axis`
    check(assert_type(df.rename_axis("A"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename_axis(["A"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename_axis(None), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename_axis("B", axis=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename_axis(["B"], axis=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rename_axis(None, axis=1), pd.DataFrame), pd.DataFrame)

    # Rename axes with `index` and `columns`
    check(
        assert_type(df.rename_axis(index="A", columns="B"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.rename_axis(index=["A"], columns=["B"]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.rename_axis(index={"a": "A"}, columns={"b": "B"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.rename_axis(
                index=lambda name: name.upper(),  # pyright: ignore[reportUnknownMemberType] # pyrefly: ignore[unknown-attribute-access]
                columns=lambda name: name.upper(),  # pyright: ignore[reportUnknownMemberType] # pyrefly: ignore[unknown-attribute-access]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.rename_axis(index=None, columns=None), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_eq() -> None:
    df1 = pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"])
    check(assert_type(df1 == 1, pd.DataFrame), pd.DataFrame)
    df2 = pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"])
    check(assert_type(df1 == df2, pd.DataFrame), pd.DataFrame)


def test_types_as_type() -> None:
    df1 = pd.DataFrame([[1, 2], [8, 9]], columns=["A", "B"])
    check(assert_type(df1.astype({"A": "int32"}), pd.DataFrame), pd.DataFrame)


def test_read_csv(tmp_path: Path) -> None:
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    path.write_text("A,B\n1,2")
    check(assert_type(pd.read_csv(path_str), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(pd.read_csv(path_str, iterator=False), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(
            pd.read_csv(path_str, iterator=False, chunksize=None), pd.DataFrame
        ),
        pd.DataFrame,
    )

    with check(
        assert_type(pd.read_csv(path_str, chunksize=1), TextFileReader), TextFileReader
    ):
        pass
    with check(
        assert_type(pd.read_csv(path_str, iterator=False, chunksize=1), TextFileReader),
        TextFileReader,
    ):
        pass
    with check(
        assert_type(pd.read_csv(path_str, iterator=True), TextFileReader),
        TextFileReader,
    ):
        pass
    with check(
        assert_type(
            pd.read_csv(path_str, iterator=True, chunksize=None), TextFileReader
        ),
        TextFileReader,
    ):
        pass
    with check(
        assert_type(pd.read_csv(path_str, iterator=True, chunksize=1), TextFileReader),
        TextFileReader,
    ):
        pass

    # https://github.com/microsoft/python-type-stubs/issues/118
    check(
        assert_type(pd.read_csv(path_str, storage_options=None), pd.DataFrame),
        pd.DataFrame,
    )

    # Allow a variety of dict types for the converters parameter
    converters1 = {"A": str, "B": str}
    check(
        assert_type(pd.read_csv(path_str, converters=converters1), pd.DataFrame),
        pd.DataFrame,
    )
    converters2 = {"A": str, "B": float}
    check(
        assert_type(pd.read_csv(path_str, converters=converters2), pd.DataFrame),
        pd.DataFrame,
    )
    converters3 = {0: str, 1: str}
    check(
        assert_type(pd.read_csv(path_str, converters=converters3), pd.DataFrame),
        pd.DataFrame,
    )
    converters4 = {0: str, 1: float}
    check(
        assert_type(pd.read_csv(path_str, converters=converters4), pd.DataFrame),
        pd.DataFrame,
    )
    converters5: dict[int | str, Callable[[str], Any]] = {
        0: str,
        "A": float,
    }
    check(
        assert_type(pd.read_csv(path_str, converters=converters5), pd.DataFrame),
        pd.DataFrame,
    )

    class ReadCsvKwargs(TypedDict, closed=True):
        converters: dict[int, Callable[[str], Any]]

    read_csv_kwargs: ReadCsvKwargs = {"converters": {0: int}}

    check(
        assert_type(pd.read_csv(path_str, **read_csv_kwargs), pd.DataFrame),
        pd.DataFrame,
    )

    # Check value covariance for various other parameters too (these only accept a str key)
    na_values = {"A": ["1"], "B": ["1"]}
    check(
        assert_type(pd.read_csv(path_str, na_values=na_values), pd.DataFrame),
        pd.DataFrame,
    )

    # There are several possible inputs for parse_dates
    path = tmp_path / str(uuid.uuid4())
    path_str = str(path)
    path.write_text("Date,Year,Month,Day\n20221125,2022,11,25")
    parse_dates_1 = ["Date"]
    check(
        assert_type(pd.read_csv(path_str, parse_dates=parse_dates_1), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.read_csv(path_str, index_col="Date", parse_dates=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    parse_dates_5 = [0]
    check(
        assert_type(pd.read_csv(path_str, parse_dates=parse_dates_5), pd.DataFrame),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        parse_dates_2 = {"combined_date": ["Year", "Month", "Day"]}
        _0 = pd.read_csv(path_str, parse_dates=parse_dates_2)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]

        parse_dates_3 = {"combined_date": [1, 2, 3]}
        _1 = pd.read_csv(path_str, parse_dates=parse_dates_3)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]

        parse_dates_4: dict[str, list[str | int]] = {"combined_date": [1, "Month", 3]}
        _2 = pd.read_csv(path_str, parse_dates=parse_dates_4)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]

        parse_dates_6 = [[1, 2, 3]]
        _3 = pd.read_csv(path_str, parse_dates=parse_dates_6)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_dataframe_pct_change() -> None:
    df = pd.DataFrame({"x": [1, 2, 2, 3, 3], "y": [10, 20, 30, 40, 50]})
    check(assert_type(df.pct_change(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pct_change(periods=-1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pct_change(fill_value=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pct_change(axis=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pct_change(axis=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pct_change(axis="columns"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pct_change(axis="index"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pct_change(fill_method=None), pd.DataFrame), pd.DataFrame)


def test_compute_values() -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4]})
    s: pd.Series = pd.Series([10, 20, 30, 40])
    # TODO: pandas-dev/pandas-stubs#1799 the original code causes ty
    # frozen with a marked overload of Series.__add__ in
    # pandas-stubs/core/series.pyi. Investigate and report to ty. When fixed,
    # use the following line and remove the line with __add__.
    # see https://github.com/pandas-dev/pandas-stubs/actions/runs/31049878204
    # check(assert_type(df["x"] + s.values, pd.Series), pd.Series, np.int64)
    check_series(
        assert_type(df["x"].__add__(s.values), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int64,
    )


# https://github.com/microsoft/python-type-stubs/issues/164
def test_sum_get_add() -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [10, 20, 30, 40, 50]})
    s = df["x"]
    check_series(assert_type(s, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType)
    summer = df.sum(axis=1)
    check_series(assert_type(summer, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType)

    assert_type(
        check_series_elements(s + summer, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(s + df["y"], np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(summer + summer, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )


def test_to_excel(tmp_path: Path) -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})

    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_excel(path_str, engine="openpyxl")

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(path_str), pd.DataFrame), pd.DataFrame)
    path = tmp_path / str(uuid.uuid4())
    df.to_excel(path, engine="openpyxl")

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(path_str), pd.DataFrame), pd.DataFrame)

    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_excel(path_str, engine="openpyxl", startrow=1, startcol=1, header=False)

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(path_str), pd.DataFrame), pd.DataFrame)
    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_excel(path_str, engine="openpyxl", sheet_name="sheet", index=False)

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(path_str), pd.DataFrame), pd.DataFrame)
    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_excel(path_str, engine="openpyxl", header=["x", "y"])

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(path_str), pd.DataFrame), pd.DataFrame)
    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_excel(path_str, engine="openpyxl", columns=["col1"])

    with pytest_warns_excel_pandas4():
        check(assert_type(pd.read_excel(path_str), pd.DataFrame), pd.DataFrame)


def test_join() -> None:
    float_frame = pd.DataFrame(getSeriesData())
    # GH 29
    left = float_frame["A"].to_frame()
    seriesB = float_frame["B"]
    frameCD = float_frame[["C", "D"]]
    right: list[pd.Series | pd.DataFrame] = [seriesB, frameCD]
    check(assert_type(left.join(right), pd.DataFrame), pd.DataFrame)
    check(assert_type(left.join(right, validate="1:1"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(left.join(right, validate="one_to_one"), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(left.join(right, validate="1:m"), pd.DataFrame), pd.DataFrame)


def test_types_join() -> None:
    df1 = pd.DataFrame({"A": [1, 2], "B": ["test", "test"]})
    df2 = pd.DataFrame({"C": [2, 3], "D": ["test", "test"]})

    check(assert_type(df1.join(df2, how="cross"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.join(df2, how="inner"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.join(df2, how="outer"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.join(df2, how="left"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.join(df2, how="right"), pd.DataFrame), pd.DataFrame)

    check(assert_type(df1.join(df2, suffixes=("_l", "_r")), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.join(df2, suffixes=["_l", "_r"]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.join(df2, suffixes=(None, "_r")), pd.DataFrame), pd.DataFrame)

    with pytest_warns_bounded(
        Pandas4Warning,
        match="The 'lsuffix' and 'rsuffix' keywords in DataFrame.join are deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(
                df1.join(df2, lsuffix="_left", rsuffix="_right"),
                pd.DataFrame,
            ),
            pd.DataFrame,
        )

    if TYPE_CHECKING_INVALID_USAGE:
        df1.join(  # pyrefly: ignore[no-matching-overload]
            df2,
            suffixes=("_l", "_r"),
            lsuffix="_l",  # pyright: ignore[reportArgumentType] # ty: ignore[invalid-argument-type]
            rsuffix="_r",  # pyright: ignore[reportArgumentType] # ty: ignore[invalid-argument-type]
        )  # type: ignore[call-overload]

        df1.join(df2, suffixes="_x")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_types_ffill() -> None:
    # GH 44
    df = pd.DataFrame([[1, 2, 3]])
    check(assert_type(df.ffill(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.ffill(inplace=False), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.ffill(inplace=False, limit_area="inside"), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.ffill(inplace=True), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.ffill(inplace=True, limit_area="outside"), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_bfill() -> None:
    # GH 44
    df = pd.DataFrame([[1, 2, 3]])
    check(assert_type(df.bfill(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.bfill(inplace=False), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.bfill(inplace=False, limit_area="inside"), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.bfill(inplace=True), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.bfill(inplace=True, limit_area="outside"), pd.DataFrame),
        pd.DataFrame,
    )


def test_types_replace() -> None:
    # GH 44
    df = pd.DataFrame([[1, 2, 3]])
    check(assert_type(df.replace(1, 2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(1, 2, inplace=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(1, 2, inplace=True), pd.DataFrame), pd.DataFrame)


def test_dataframe_replace() -> None:
    df = pd.DataFrame({"col1": ["a", "ab", "ba"], "col2": [0, 1, 2]})
    pattern = re.compile(r"^a.*")
    replace_dict_scalar = {0: 1}
    replace_dict_per_column = {"col2": {0: 1}}
    check(assert_type(df.replace("a", "x"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(pattern, "x"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace("a", "x", regex=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(pattern, "x"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(regex="a", value="x"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(regex=pattern, value="x"), pd.DataFrame), pd.DataFrame)

    check(assert_type(df.replace(["a"], ["x"]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.replace([pattern], ["x"], regex=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.replace(regex=["a"], value=["x"]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.replace(regex=[pattern], value=["x"]), pd.DataFrame),
        pd.DataFrame,
    )

    check(assert_type(df.replace({"a": "x"}), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(replace_dict_scalar), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.replace({pattern: "x"}, regex=True), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(df.replace(pd.Series({"a": "x"})), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(regex={"a": "x"}), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(regex={pattern: "x"}), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.replace(regex=pd.Series({"a": "x"})), pd.DataFrame), pd.DataFrame
    )

    check(
        assert_type(df.replace({"col1": "a"}, {"col1": "x"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.replace({"col1": pattern}, {"col1": "x"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace(pd.Series({"col1": "a"}), pd.Series({"col1": "x"})), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.replace(regex={"col1": "a"}, value={"col1": "x"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace(regex={"col1": pattern}, value={"col1": "x"}), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace(regex=pd.Series({"col1": "a"}), value=pd.Series({"col1": "x"})),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(
        assert_type(df.replace({"col1": ["a"]}, {"col1": ["x"]}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace({"col1": [pattern]}, {"col1": ["x"]}, regex=True), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace(pd.Series({"col1": ["a"]}), pd.Series({"col1": ["x"]})),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace(regex={"col1": ["a"]}, value={"col1": ["x"]}), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace(regex={"col1": [pattern]}, value={"col1": ["x"]}), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.replace(
                regex=pd.Series({"col1": ["a"]}), value=pd.Series({"col1": ["x"]})
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(assert_type(df.replace({"col1": {"a": "x"}}), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.replace(replace_dict_per_column), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.replace({"col1": {pattern: "x"}}, regex=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.replace({"col1": pd.Series({"a": "x"})}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.replace(regex={"col1": {"a": "x"}}), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.replace(regex={"col1": {pattern: "x"}}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.replace(regex={"col1": pd.Series({"a": "x"})}), pd.DataFrame),
        pd.DataFrame,
    )


def test_loop_dataframe() -> None:
    # GH 70
    df = pd.DataFrame({"x": [1, 2, 3]})
    for c in df:
        check_series(
            assert_type(df[c], "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
        )


def test_take() -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    check(assert_type(df.take([0, 1]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.take([np.int64(0), np.int64(1)]), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.take(np.array([0, 1])), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.take([0, 1], "index"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.take([0, 1], 0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.take([0, 1], "columns"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.take([0, 1], 1), pd.DataFrame), pd.DataFrame)


def test_set_columns() -> None:
    # GH 73
    df = pd.DataFrame({"a": [1, 2, 3], "b": [0.0, 1, 1]})
    df.columns = ["c", "d"]
    df.columns = [1, 2]
    df.columns = [1, "a"]
    df.columns = np.array([1, 2])
    df.columns = pd.Series([1, 2])
    df.columns = np.array([1, "a"])
    df.columns = pd.Series([1, "a"])
    df.columns = (1, 2)
    df.columns = (1, "a")
    if TYPE_CHECKING_INVALID_USAGE:
        df.columns = "abc"  # type: ignore[assignment] # pyright: ignore[reportAttributeAccessIssue] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-assignment]


def test_frame_index_numpy() -> None:
    # GH 80
    i = np.array([1.0, 2.0])
    pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["a", "b"], index=i)


def test_frame_stack() -> None:
    multicol2 = pd.MultiIndex.from_tuples([("weight", "kg"), ("height", "m")])
    df_multi_level_cols2 = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0]], index=["cat", "dog"], columns=multicol2
    )

    check(
        assert_type(
            df_multi_level_cols2.stack(0), "pd.DataFrame | pd.Series[Any, DtypeObj]"
        ),
        pd.DataFrame,
    )
    check_series(
        assert_type(
            df_multi_level_cols2.stack([0, 1]),
            "pd.DataFrame | pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.Float64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        df_multi_level_cols2.stack(0, future_stack=False)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df_multi_level_cols2.stack(0, dropna=True, sort=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_frame_reindex() -> None:
    """Test DataFrame.reindex with different arguments."""
    # GH 84
    df = pd.DataFrame({"a": [1, 2, 3]}, index=[0, 1, 2])
    check(assert_type(df.reindex([2, 1, 0]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.reindex([2, 1, 0], method="pad", tolerance=2.3), pd.DataFrame),
        pd.DataFrame,
    )

    # GH1307
    sr = pd.Series([1, 2], pd.to_datetime(["2023-01-01", "2023-01-02"]))
    df = sr.to_frame()
    check(
        assert_type(
            df.reindex(
                index=pd.to_datetime(["2023-01-02", "2023-01-03"]),
                method="ffill",
                tolerance=pd.Timedelta("1D"),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        df.reindex([2, 1, 0], copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_frame_reindex_like() -> None:
    # GH 84
    df = pd.DataFrame({"a": [1, 2, 3]}, index=[0, 1, 2])
    other = pd.DataFrame({"a": [1, 2]}, index=[1, 0])
    check(
        assert_type(
            df.reindex_like(other),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        df.reindex_like(other, copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.reindex_like(other, method="nearest", tolerance=[0.5, 0.2])  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_not_hashable() -> None:
    # GH 113
    check(assert_type(pd.DataFrame.__hash__, None), type(None))
    check(assert_type(pd.DataFrame().__hash__, None), type(None))
    check(assert_type(pd.Series.__hash__, None), type(None))
    check(assert_type(pd.Series([], dtype=object).__hash__, None), type(None))
    check(assert_type(pd.Index.__hash__, None), type(None))
    check(assert_type(pd.Index([]).__hash__, None), type(None))

    def test_func(_: Hashable) -> None:
        pass

    if TYPE_CHECKING_INVALID_USAGE:
        test_func(pd.DataFrame())  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        test_func(pd.Series([], dtype=object))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        test_func(pd.Index([]))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_resample() -> None:
    # GH 181
    N = 10
    x = list(range(N))
    index = pd.date_range("1/1/2000", periods=N, freq="min")
    x = list(range(N))
    df = pd.DataFrame({"a": x, "b": x, "c": x}, index=index)
    check(assert_type(df.resample("2min").std(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").var(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").quantile(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").sum(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").prod(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").min(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").max(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").first(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").last(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").mean(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").sem(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").median(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.resample("2min").ohlc(), pd.DataFrame), pd.DataFrame)


def test_squeeze() -> None:
    df1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    check(
        assert_type(df1.squeeze(), "pd.DataFrame | pd.Series[Any, DtypeObj] | Scalar"),
        pd.DataFrame,
    )
    df2 = pd.DataFrame({"a": [1, 2]})
    check_series(
        assert_type(df2.squeeze(), "pd.DataFrame | pd.Series[Any, DtypeObj] | Scalar"),
        np.dtypes.Int64DType,
    )
    df3 = pd.DataFrame({"a": [1], "b": [2]})
    check_series(
        assert_type(df3.squeeze(), "pd.DataFrame | pd.Series[Any, DtypeObj] | Scalar"),
        np.dtypes.Int64DType,
        np.integer,
    )
    df4 = pd.DataFrame({"a": [1]})
    check(
        assert_type(df4.squeeze(), "pd.DataFrame | pd.Series[Any, DtypeObj] | Scalar"),
        np.integer,
    )


def test_dict_items() -> None:
    # GH 180
    x = {"a": [1]}
    check(assert_type(pd.DataFrame(x.items()), pd.DataFrame), pd.DataFrame)


def test_generic() -> None:
    # GH 197
    T = TypeVar("T")

    class MyDataFrame(pd.DataFrame, Generic[T]): ...

    def func() -> MyDataFrame[int]:
        return MyDataFrame[int]({"foo": [1, 2, 3]})

    func()


def test_to_xarray() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(df.to_xarray(), xr.Dataset), xr.Dataset)


def test_to_records() -> None:
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    dtypes = {"col1": np.int8, "col2": np.int16}
    check(assert_type(df.to_records(False, "int8"), np.recarray), np.recarray)
    check(
        assert_type(df.to_records(False, index_dtypes=np.int8), np.recarray),
        np.recarray,
    )
    check(
        assert_type(
            df.to_records(False, {"col1": np.int8, "col2": np.int16}), np.recarray
        ),
        np.recarray,
    )
    check(assert_type(df.to_records(False, dtypes), np.recarray), np.recarray)


def test_to_dict_simple() -> None:
    data = pd.DataFrame({"a": [1], "b": [2]})
    check(assert_type(data.to_dict(), dict[Hashable, Any]), dict)
    check(assert_type(data.to_dict("records"), list[dict[Hashable, Any]]), list)
    check(assert_type(data.to_dict("index"), dict[Hashable, dict[Hashable, Any]]), dict)
    check(assert_type(data.to_dict("dict"), dict[Hashable, Any]), dict)
    check(assert_type(data.to_dict("list"), dict[Hashable, Any]), dict)
    check(assert_type(data.to_dict("series"), dict[Hashable, Any]), dict)
    check(assert_type(data.to_dict("split"), dict[str, list[Any]]), dict, str)

    # orient param accepting "tight" added in 1.4.0 https://pandas.pydata.org/docs/whatsnew/v1.4.0.html
    check(assert_type(data.to_dict("tight"), dict[str, list[Any]]), dict, str)

    if TYPE_CHECKING_INVALID_USAGE:

        def test(  # pyright: ignore[reportUnusedFunction]
            mapping: Mapping[Any, Any],
        ) -> None:
            data.to_dict(into=mapping)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    def _1() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict(into=defaultdict), Never)

    def _2() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict("records", into=defaultdict), Never)

    def _3() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict("index", into=defaultdict), Never)

    def _4() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict("dict", into=defaultdict), Never)

    def _5() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict("list", into=defaultdict), Never)

    def _6() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict("series", into=defaultdict), Never)

    def _7() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict("split", into=defaultdict), Never)

    def _8() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_type(data.to_dict("tight", into=defaultdict), Never)


def test_to_dict_into_defaultdict() -> None:
    """Test DataFrame.to_dict with `into` is an instance of defaultdict[Any, list]"""

    data = pd.DataFrame({("str", "rts"): [[1, 2, 4], [2, 3], [3]]})
    target: defaultdict[Hashable, list[Any]] = defaultdict(list)

    check(
        assert_type(data.to_dict(into=target), defaultdict[Hashable, list[Any]]),
        defaultdict,
        tuple,
    )
    check(
        assert_type(
            data.to_dict("index", into=target),
            defaultdict[Hashable, dict[Hashable, Any]],
        ),
        defaultdict,
    )
    check(
        assert_type(data.to_dict("tight", into=target), MutableMapping[str, list[Any]]),
        defaultdict,
        str,
    )
    check(
        assert_type(
            data.to_dict("records", into=target), list[defaultdict[Hashable, list[Any]]]
        ),
        list,
        defaultdict,
    )


def test_to_dict_into_ordered_dict() -> None:
    """Test DataFrame.to_dict with `into=OrderedDict`"""

    data = pd.DataFrame({("str", "rts"): [[1, 2, 4], [2, 3], [3]]})

    check(
        assert_type(data.to_dict(into=OrderedDict), OrderedDict[Any, Any]),
        OrderedDict,
        tuple,
    )
    check(
        assert_type(
            data.to_dict("index", into=OrderedDict),
            OrderedDict[Hashable, dict[Hashable, Any]],
        ),
        OrderedDict,
    )
    check(
        assert_type(
            data.to_dict("tight", into=OrderedDict), MutableMapping[str, list[Any]]
        ),
        OrderedDict,
        str,
    )
    check(
        assert_type(
            data.to_dict("records", into=OrderedDict), list[OrderedDict[Any, Any]]
        ),
        list,
        OrderedDict,
    )


def test_neg() -> None:
    # GH 253
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(-df, pd.DataFrame), pd.DataFrame)


def test_pos() -> None:
    # GH 253
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
    check(assert_type(+df, pd.DataFrame), pd.DataFrame)


def test_getattr() -> None:
    # GH 261
    df = pd.DataFrame({"a": [1, 2]})
    check_series(assert_type(df.a, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType)


def test_xs_key() -> None:
    # GH 214
    mi = pd.MultiIndex.from_product([[0, 1], [0, 1]], names=["foo", "bar"])
    df = pd.DataFrame({"x": [10, 20, 30, 40], "y": [50, 60, 70, 80]}, index=mi)
    check(
        assert_type(df.xs(0, level="foo"), "pd.DataFrame | pd.Series[Any, DtypeObj]"),
        pd.DataFrame,
    )


def where_cond1(x: int) -> bool:
    return x % 2 == 0


def where_cond2(x: pd.DataFrame) -> pd.DataFrame:
    return x > 1


where_cond3 = pd.DataFrame({"a": [True, True, False], "b": [False, False, False]})


@pytest.mark.parametrize("cond", [where_cond1, where_cond2, where_cond3])
def test_where(
    cond: Callable[[int], bool] | Callable[[pd.DataFrame], pd.DataFrame] | pd.DataFrame,
) -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    check(assert_type(df.where(cond), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.where(cond, inplace=True), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING:
        assert_type(df.where(where_cond1), pd.DataFrame)
        assert_type(df.where(where_cond2), pd.DataFrame)
        assert_type(df.where(where_cond3), pd.DataFrame)
        assert_type(df.where(where_cond3, None), pd.DataFrame)
        assert_type(df.where(where_cond1, inplace=True), pd.DataFrame)
        assert_type(df.where(where_cond2, inplace=True), pd.DataFrame)
        assert_type(df.where(where_cond3, inplace=True), pd.DataFrame)
        assert_type(df.where(where_cond3, None, inplace=True), pd.DataFrame)


def test_mask() -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    def cond1(x: int) -> bool:
        return x % 2 == 0

    check(assert_type(df.mask(cond1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mask(cond1, inplace=True), pd.DataFrame), pd.DataFrame)


def test_replace_na() -> None:
    # GH 262
    frame = pd.DataFrame(["N/A", "foo", "bar"])
    check(assert_type(frame.replace("N/A", pd.NA), pd.DataFrame), pd.DataFrame)


def test_reset_index_150_changes() -> None:
    frame = pd.DataFrame({"a": [1, 2, 3, 4]}, index=[-10, -9, -8, -7])
    check(
        assert_type(
            frame.reset_index(allow_duplicates=True, names="idx"), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            frame.reset_index(allow_duplicates=True, names=["idx"]), pd.DataFrame
        ),
        pd.DataFrame,
    )

    # https://github.com/microsoft/python-type-stubs/issues/55
    df3 = pd.DataFrame([["a", 1], ["b", 2]], columns=["let", "num"]).set_index("let")
    df4 = df3.reset_index()
    check(assert_type(df4, pd.DataFrame), pd.DataFrame)
    check(assert_type(df4[["num"]], pd.DataFrame), pd.DataFrame)

    with pytest_warns_inplace_pandas4("DataFrame"):
        check(assert_type(frame.reset_index(inplace=True), None), type(None))


def test_compare_150_changes() -> None:
    frame_a = pd.DataFrame({"a": [1, 2, 3, 4]}, index=[-10, -9, -8, -7])
    frame_b = pd.DataFrame({"a": [1, 2, 4, 3]}, index=[-10, -9, -8, -7])
    check(
        assert_type(
            frame_a.compare(frame_b, result_names=("one", "the_other")), pd.DataFrame
        ),
        pd.DataFrame,
    )


def test_quantile_150_changes() -> None:
    frame = pd.DataFrame(getSeriesData())
    check_series(
        assert_type(frame.quantile(0.5, method="single"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(
            frame.quantile([0.25, 0.5, 0.75], interpolation="nearest", method="table"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )


def test_resample_150_changes() -> None:
    idx = pd.date_range("2020-1-1", periods=700)
    frame = pd.DataFrame(np.random.standard_normal((700, 1)), index=idx, columns=["a"])

    resampler = frame.resample("MS", group_keys=True)
    check(
        assert_type(resampler, "DatetimeIndexResampler[pd.DataFrame]"),
        DatetimeIndexResampler,
    )

    def f(s: pd.DataFrame) -> pd.Series:
        return s.mean()

    check(assert_type(resampler.apply(f), pd.DataFrame), pd.DataFrame)


def test_df_accepting_dicts_iterator() -> None:
    # GH 392
    data = [{"a": 1, "b": 2}, {"a": 3, "b": 5}]
    check(assert_type(pd.DataFrame(iter(data)), pd.DataFrame), pd.DataFrame)


def test_series_added_in_astype() -> None:
    # GH410
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    check(assert_type(df.astype(df.dtypes), pd.DataFrame), pd.DataFrame)


def test_axes_as_tuple() -> None:
    # GH 384
    index = (3, 5, 7)
    columns = ["a", "b", "c"]
    df = pd.DataFrame(data=1, index=index, columns=columns)
    check(assert_type(df, pd.DataFrame), pd.DataFrame)


def test_astype_dict() -> None:
    # GH 447
    df = pd.DataFrame({"a": [1, 2, 3], 43: [4, 5, 6]})
    columns_types = {"a": "int", 43: "float"}
    de = df.astype(columns_types)
    check(assert_type(de, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.astype({"a": "int", 43: "float"}), pd.DataFrame), pd.DataFrame)


def test_frame_dropna_subset() -> None:
    # GH 434
    data = {"col1": [1, 3, 4], "col2": [2, 3, 5], "col3": [2, 4, 4]}
    df = pd.DataFrame(data)
    check(
        assert_type(df.dropna(subset=df.columns.drop("col1")), pd.DataFrame),
        pd.DataFrame,
    )


def test_in_columns() -> None:
    # GH 532 (PR)
    df = pd.DataFrame(np.random.random((3, 4)), columns=["cat", "dog", "rat", "pig"])
    cols = [c for c in df.columns if "at" in c]
    check(assert_type(cols, list[str]), list, str)
    check(assert_type(df.loc[:, cols], pd.DataFrame), pd.DataFrame)
    check(assert_type(df[cols], pd.DataFrame), pd.DataFrame)
    check(assert_type(df.groupby(by=cols).sum(), pd.DataFrame), pd.DataFrame)


def test_loc_slice() -> None:
    """Test DataFrame.loc with slice."""
    df = pd.DataFrame(
        {"c1": [1, 2, 3, 4], "c2": [10, 20, 30, 40]}, index=["a", "b", "c", "d"]
    )

    check(assert_type(df.loc["b":"c", :], pd.DataFrame), pd.DataFrame)
    check(assert_type(df.loc[:, "c1":"c2"], pd.DataFrame), pd.DataFrame)


def test_loc_str() -> None:
    """Test DataFrame.loc for str and np.str_ types."""
    df = pd.DataFrame(
        {"c1": [1, 2, 3, 4], "c2": [10, 20, 30, 40]}, index=["a", "b", "c", "d"]
    )

    check_series(
        assert_type(df.loc["b", :], "pd.DataFrame | pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(assert_type(df.loc[["b"], :], pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.loc[np.str_("a")], "pd.DataFrame | pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(assert_type(df.loc[[np.str_("b")], :], pd.DataFrame), pd.DataFrame)


def test_insert_newvalues() -> None:
    df = pd.DataFrame({"a": [1, 2]})
    ab = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
    ef = pd.DataFrame({"z": [4, 5, 6]})
    check(assert_type(df.insert(loc=0, column="b", value=None), None), type(None))
    check(
        assert_type(ab.insert(loc=0, column="newcol", value=[99, 99]), None), type(None)
    )
    check(assert_type(ef.insert(loc=0, column="g", value=4), None), type(None))


def test_astype() -> None:
    s = pd.DataFrame({"d": [1, 2]})
    ab = pd.DataFrame({"col1": [1, 2], "col2": ["a", "b"]})

    check(assert_type(s.astype(int), "pd.DataFrame"), pd.DataFrame)
    check(assert_type(s.astype(pd.Int64Dtype()), "pd.DataFrame"), pd.DataFrame)
    check(assert_type(s.astype(str), "pd.DataFrame"), pd.DataFrame)
    check(assert_type(s.astype(bytes), "pd.DataFrame"), pd.DataFrame)
    check(assert_type(s.astype(pd.Float64Dtype()), "pd.DataFrame"), pd.DataFrame)
    check(assert_type(s.astype(complex), "pd.DataFrame"), pd.DataFrame)
    check(
        assert_type(ab.astype({"col1": "int32", "col2": str}), "pd.DataFrame"),
        pd.DataFrame,
    )
    check(assert_type(s.astype(pd.CategoricalDtype()), "pd.DataFrame"), pd.DataFrame)
    check(assert_type(s.astype("category"), "pd.DataFrame"), pd.DataFrame)  # GH 559

    population_dict = {
        "California": 38332521,
        "Texas": 26448193,
        "New York": 19651127,
        "Florida": 19552860,
        "Illinois": 12882135,
    }
    area_dict = {
        "California": 423967,
        "Texas": 695662,
        "New York": 141297,
        "Florida": 170312,
        "Illinois": 149995,
    }
    population = pd.Series(population_dict)
    area = pd.Series(area_dict)

    states = pd.DataFrame({"population": population, "area": area})
    check(assert_type(states.astype(object), pd.DataFrame), pd.DataFrame, object)

    # https://github.com/microsoft/python-type-stubs/issues/32
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5, 6]})
    check(assert_type(df.astype(int), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        s.astype(int, copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        # unit-less datetime64/timedelta64 (and short codes) are rejected
        df.astype("datetime64")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.astype("timedelta64")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.astype("M8")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        df.astype("m8")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_xs_frame_new() -> None:
    d = {
        "num_legs": [4, 4, 2, 2],
        "num_wings": [0, 0, 2, 2],
        "class": ["mammal", "mammal", "mammal", "bird"],
        "animal": ["cat", "dog", "bat", "penguin"],
        "locomotion": ["walks", "walks", "flies", "walks"],
    }
    df = pd.DataFrame(data=d)
    df = df.set_index(["class", "animal", "locomotion"])
    check(
        assert_type(
            df.xs(("mammal", "cat"), level=["class", "animal"]),
            "pd.Series[Any, DtypeObj] | pd.DataFrame",
        ),
        pd.DataFrame,
    )
    s1 = df.xs("mammal", axis=0)
    s2 = df.xs("num_wings", axis=1)
    check(assert_type(s1, "pd.Series[Any, DtypeObj] | pd.DataFrame"), pd.DataFrame)
    check_series(
        assert_type(s2, "pd.Series[Any, DtypeObj] | pd.DataFrame"), np.dtypes.Int64DType
    )

    if TYPE_CHECKING_INVALID_USAGE:
        df.xs(["mammel"])  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_align() -> None:
    df0 = pd.DataFrame(
        data=np.array(
            [
                ["A0", "A1", "A2", "A3"],
                ["B0", "B1", "B2", "B3"],
                ["C0", "C1", "C2", "C3"],
            ]
        ).T,
        index=[0, 1, 2, 3],
        columns=["A", "B", "C"],
    )

    # TODO: https://github.com/facebook/pyrefly/issues/4913
    s0 = pd.Series(data={0: "1", 3: "3", 5: "5"})
    aligned_df0, aligned_s0 = df0.align(s0, axis="index")
    check(assert_type(aligned_df0, pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            aligned_s0, "pd.Series[str, DtypeObj]"
        ),
        pd.StringDtype,
        str,
    )

    with pytest_warns_bounded(
        Pandas4Warning,
        "'int' is not supported as a fill value for str dtype. In",
        lower="3.1.0",
        upper="4.0.0",
    ):
        aligned_df0, aligned_s0 = df0.align(s0, axis="index", fill_value=0)
        check(assert_type(aligned_df0, pd.DataFrame), pd.DataFrame)
        check_series(
            assert_type(  # pyrefly: ignore[assert-type]
                aligned_s0, "pd.Series[str, DtypeObj]"
            ),
            np.dtypes.ObjectDType,
            str,
        )

    # TODO: https://github.com/facebook/pyrefly/issues/4913
    s1 = pd.Series(data={"A": "A", "D": "D"})
    aligned_df0, aligned_s1 = df0.align(s1, axis="columns")
    check(assert_type(aligned_df0, pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            aligned_s1, "pd.Series[str, DtypeObj]"
        ),
        pd.StringDtype,
        str,
    )

    df1 = pd.DataFrame(
        data=np.array(
            [
                ["A1", "A3", "A5"],
                ["D1", "D3", "D5"],
            ]
        ).T,
        index=[1, 3, 5],
        columns=["A", "D"],
    )
    aligned_df0, aligned_df1 = df0.align(df1)
    check(assert_type(aligned_df0, pd.DataFrame), pd.DataFrame)
    check(assert_type(aligned_df1, pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        # copy argument is deprecated from 3.0
        df0.align(df1, copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_to_dict_index() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": [9, 10]})
    check(
        assert_type(
            df.to_dict(orient="records", index=True), list[dict[Hashable, Any]]
        ),
        list,
    )
    check(assert_type(df.to_dict(orient="dict", index=True), dict[Hashable, Any]), dict)
    check(
        assert_type(df.to_dict(orient="series", index=True), dict[Hashable, Any]), dict
    )
    check(
        assert_type(
            df.to_dict(orient="index", index=True), dict[Hashable, dict[Hashable, Any]]
        ),
        dict,
    )
    check(
        assert_type(df.to_dict(orient="split", index=True), dict[str, list[Any]]),
        dict,
        str,
    )
    check(
        assert_type(df.to_dict(orient="tight", index=True), dict[str, list[Any]]),
        dict,
        str,
    )
    check(
        assert_type(df.to_dict(orient="tight", index=False), dict[str, list[Any]]),
        dict,
        str,
    )
    check(
        assert_type(df.to_dict(orient="split", index=False), dict[str, list[Any]]),
        dict,
        str,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        df.to_dict(orient="records", index=False)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.to_dict(orient="dict", index=False)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.to_dict(orient="series", index=False)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.to_dict(orient="index", index=False)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_suffix_prefix_index() -> None:
    df = pd.DataFrame({"A": [1, 2, 3, 4], "B": [3, 4, 5, 6]})
    check(assert_type(df.add_suffix("_col", axis=1), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.add_suffix("_col", axis="index"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.add_prefix("_col", axis="index"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.add_prefix("_col", axis="columns"), pd.DataFrame), pd.DataFrame
    )


def test_convert_dtypes_convert_floating() -> None:
    df = pd.DataFrame({"A": [1, 2, 3, 4], "B": [3, 4, 5, 6]})

    with pytest_warns_bounded(
        Pandas4Warning,
        match="convert_floating keyword in DataFrame.convert_dtypes is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        dfn = df.convert_dtypes(convert_floating=False)
    check(assert_type(dfn, pd.DataFrame), pd.DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        match="infer_objects keyword in DataFrame.convert_dtypes is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(df.convert_dtypes(infer_objects=False), pd.DataFrame),
            pd.DataFrame,
        )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="convert_string keyword in DataFrame.convert_dtypes is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(df.convert_dtypes(convert_string=False), pd.DataFrame),
            pd.DataFrame,
        )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="convert_integer keyword in DataFrame.convert_dtypes is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(df.convert_dtypes(convert_integer=False), pd.DataFrame),
            pd.DataFrame,
        )
    with pytest_warns_bounded(
        Pandas4Warning,
        match="convert_boolean keyword in DataFrame.convert_dtypes is deprecated",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(
            assert_type(df.convert_dtypes(convert_boolean=False), pd.DataFrame),
            pd.DataFrame,
        )


def test_convert_dtypes_dtype_backend() -> None:
    df = pd.DataFrame({"A": [1, 2, 3, 4], "B": [3, 4, 5, 6]})
    dfn = df.convert_dtypes(dtype_backend="numpy_nullable")
    check(assert_type(dfn, pd.DataFrame), pd.DataFrame)


def test_select_dtypes() -> None:
    df = pd.DataFrame({"a": [1, 2] * 3, "b": [True, False] * 3, "c": [1.0, 2.0] * 3})
    check(assert_type(df.select_dtypes("number"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select_dtypes("integer"), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select_dtypes(np.number), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select_dtypes(object), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.select_dtypes(include="bool"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(
            df.select_dtypes(include=["float64"], exclude=None),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.select_dtypes(exclude=["int64"], include=None),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.select_dtypes(exclude=["int64", object]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.select_dtypes(
                exclude=[
                    np.datetime64,
                    "datetime64",
                    "datetime",
                    np.timedelta64,
                    "timedelta",
                    "timedelta64",
                    "category",
                    "datetimetz",
                    pd.DatetimeTZDtype(tz=ZoneInfo("UTC")),
                    "datetime64[ns]",
                ]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # include and exclude shall not be both empty
    def _0() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_never(df.select_dtypes([], []))

    if TYPE_CHECKING_INVALID_USAGE:
        df.select_dtypes()  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    # str like dtypes are not allowed
    def _2() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_never(df.select_dtypes(str))

    def _3() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_never(df.select_dtypes(exclude=str))

    def _4() -> None:  # pyright: ignore[reportUnusedFunction]
        assert_never(df.select_dtypes(None, str))


def test_to_json_mode() -> None:
    df = pd.DataFrame(
        [["a", "b"], ["c", "d"]],
        index=["row 1", "row 2"],
        columns=["col 1", "col 2"],
    )
    result = df.to_json(orient="records", lines=True, mode="a")
    result1 = df.to_json(orient="split", mode="w")
    result2 = df.to_json(orient="columns", mode="w")
    result4 = df.to_json(orient="records", mode="w")
    check(assert_type(result, str), str)
    check(assert_type(result1, str), str)
    check(assert_type(result2, str), str)
    check(assert_type(result4, str), str)
    if TYPE_CHECKING_INVALID_USAGE:
        df.to_json(orient="records", lines=False, mode="a")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        df.to_json(date_format="epoch")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]


def test_interpolate() -> None:
    # GH 691
    df = pd.DataFrame({"a": range(3)})
    check(assert_type(df.interpolate(method="linear"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.interpolate(method="linear", inplace=False), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.interpolate(method="linear", inplace=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.interpolate(limit_direction=None), pd.DataFrame), pd.DataFrame)


def test_itertuples() -> None:
    # GH 822
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})

    for item in df.itertuples():
        check(assert_type(item, PandasNamedTuple), tuple)
        check(assert_type(item.a, ExtScalarOrNA), int)

    df = pd.DataFrame(
        {
            "period": [pd.Period("2020-01")],
            "interval": [pd.Interval(0, 1)],
            "missing": pd.Series([None], dtype=object),
        }
    )
    for item in df.itertuples():
        check(assert_type(item.period, ExtScalarOrNA), pd.Period)
        check(assert_type(item.interval, ExtScalarOrNA), pd.Interval)
        check(assert_type(item.missing, ExtScalarOrNA), type(None))


@pytest.mark.parametrize("d", [1])
def test_get(d: int) -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})

    # Get single column
    check_series(
        assert_type(df.get("a"), "pd.Series[Any, DtypeObj] | None"),
        np.dtypes.Int64DType,
        np.int64,
    )
    check(assert_type(df.get("z"), "pd.Series[Any, DtypeObj] | None"), type(None))
    check_series(
        assert_type(df.get("a", default=None), "pd.Series[Any, DtypeObj] | None"),
        np.dtypes.Int64DType,
        np.int64,
    )
    check(
        assert_type(df.get("z", default=None), "pd.Series[Any, DtypeObj] | None"),
        type(None),
    )
    # ty specialises to pd.Series | Literal[1] if we insert default=1
    check_series(
        assert_type(df.get("a", default=d), "pd.Series[Any, DtypeObj] | int"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(df.get("z", default=d), "pd.Series[Any, DtypeObj] | int"), int)

    # Get multiple columns
    check(assert_type(df.get(["a"]), pd.DataFrame | None), pd.DataFrame)
    check(assert_type(df.get(["a", "b"]), pd.DataFrame | None), pd.DataFrame)
    check(assert_type(df.get(["z"]), pd.DataFrame | None), type(None))
    check(
        assert_type(df.get(["a", "b"], default=None), pd.DataFrame | None), pd.DataFrame
    )
    check(assert_type(df.get(["z"], default=None), pd.DataFrame | None), type(None))
    check(assert_type(df.get(["a", "b"], default=d), pd.DataFrame | int), pd.DataFrame)
    check(assert_type(df.get(["z"], default=d), pd.DataFrame | int), int)

    key = ["a", "b"]
    check(assert_type(df.get(key), pd.DataFrame | None), pd.DataFrame)


def test_info() -> None:
    df = pd.DataFrame()

    check(assert_type(df.info(verbose=True), None), type(None))
    check(assert_type(df.info(verbose=False), None), type(None))
    check(assert_type(df.info(verbose=None), None), type(None))

    check(assert_type(df.info(buf=io.StringIO()), None), type(None))

    check(assert_type(df.info(max_cols=1), None), type(None))
    check(assert_type(df.info(max_cols=None), None), type(None))

    check(assert_type(df.info(memory_usage=True), None), type(None))
    check(assert_type(df.info(memory_usage=False), None), type(None))
    check(assert_type(df.info(memory_usage="deep"), None), type(None))
    check(assert_type(df.info(memory_usage=None), None), type(None))

    check(assert_type(df.info(show_counts=True), None), type(None))
    check(assert_type(df.info(show_counts=False), None), type(None))
    check(assert_type(df.info(show_counts=None), None), type(None))


def test_frame_bool_fails() -> None:
    # GH 663

    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    try:
        # We want the type checker to tell us the next line is invalid
        # mypy doesn't seem to figure that out, but pyright does
        if df == "foo":  # pyright: ignore[reportGeneralTypeIssues]
            # Next line is unreachable.
            _s = df["a"]
    except ValueError:
        pass


def test_frame_subclass() -> None:
    class MyClass(pd.DataFrame):
        @property
        def _constructor(self) -> type[MyClass]:
            return MyClass

    df = MyClass({"a": [1, 2, 3], "b": [4, 5, 6]})
    check(assert_type(df.iloc[1:2], MyClass), MyClass)
    check(assert_type(df.loc[:, ["a", "b"]], MyClass), MyClass)
    check(assert_type(df[["a", "b"]], MyClass), MyClass)
    check(assert_type(df < 2, MyClass), MyClass)
    check(assert_type(df <= 2, MyClass), MyClass)
    check(assert_type(df > 2, MyClass), MyClass)
    check(assert_type(df >= 2, MyClass), MyClass)


def test_frame_iloc_series_bool() -> None:
    """Check that DataFrame.__getitem__ supports a Series of boolean."""
    df = pd.DataFrame({"a": pd.Series([0, 1, 2])})
    check(
        assert_type(df.iloc[pd.Series([True, False, False])], pd.DataFrame),
        pd.DataFrame,
    )


def test_hashable_args(tmp_path: Path) -> None:
    # GH 1104
    df = pd.DataFrame([["abc"]], columns=["test"], index=["ind"])
    test = ["test"]

    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_stata(path_str, version=117, convert_strl=test)
    df.to_stata(path_str, version=117, convert_strl=["test"])

    df.to_html(path_str, columns=test)
    df.to_html(path_str, columns=["test"])

    df.to_xml(path_str, attr_cols=test)
    df.to_xml(path_str, attr_cols=["test"])

    df.to_xml(path_str, elem_cols=test)
    df.to_xml(path_str, elem_cols=["test"])

    df.columns = test
    df.columns = ["test"]

    testDict = {"test": 1}
    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_string(path_str, col_space=testDict)
    df.to_string(path_str, col_space={"test": 1})


# GH 906
@pd.api.extensions.register_dataframe_accessor("geo")
class GeoAccessor: ...


def test_transpose() -> None:
    df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    check(assert_type(df.transpose(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.transpose(None), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        df.transpose(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_combine() -> None:
    df1 = pd.DataFrame({"A": [0, 0], "B": [4, 4]})
    df2 = pd.DataFrame({"A": [1, 1], "B": [3, 3]})

    take_smaller = lambda s1, s2: (  # pyright: ignore[reportUnknownVariableType]
        s1
        if s1.sum()  # pyright: ignore[reportUnknownMemberType] # pyrefly: ignore[unknown-attribute-access]
        < s2.sum()  # pyright: ignore[reportUnknownMemberType] # pyrefly: ignore[unknown-attribute-access]
        else s2
    )
    assert_type(
        check(
            df1.combine(df2, take_smaller, fill_value=0, overwrite=False), pd.DataFrame
        ),
        pd.DataFrame,
    )

    check(
        assert_type(
            df1.combine(
                df2,
                lambda s1, s2: assert_type(s1, "pd.Series[Any, DtypeObj]")
                + assert_type(s2, "pd.Series[Any, DtypeObj]"),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df1.combine(
                df2,
                lambda s1, s2: np.int64(
                    len(assert_type(s1, "pd.Series[Any, DtypeObj]"))
                    + len(assert_type(s2, "pd.Series[Any, DtypeObj]"))
                ),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(assert_type(df1.combine(df2, np.minimum), pd.DataFrame), pd.DataFrame)


def test_unstack() -> None:
    """Test different types of argument for `fill_value` in DataFrame.unstack."""
    df = pd.DataFrame(
        [
            ["a", "b", pd.Timestamp(2021, 3, 2)],
            ["a", "a", pd.Timestamp(2023, 4, 2)],
            ["b", "b", pd.Timestamp(2024, 3, 2)],
        ]
    ).set_index([0, 1])
    df_sr = pd.DataFrame(
        [
            ["a", "b", "abc"],
            ["a", "a", "def"],
            ["b", "b", "ghi"],
        ]
    ).set_index([0, 1])
    df_flt = pd.DataFrame(
        [
            ["a", "b", 1],
            ["a", "a", 12.2],
            ["b", "b", 14],
        ]
    ).set_index([0, 1])

    check(
        assert_type(df.unstack(0), "pd.DataFrame | pd.Series[Any, DtypeObj]"),
        pd.DataFrame,
    )
    check(
        assert_type(df.unstack([0]), "pd.DataFrame | pd.Series[Any, DtypeObj]"),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.unstack(1, fill_value=pd.Timestamp(2023, 4, 5)),
            "pd.DataFrame | pd.Series[Any, DtypeObj]",
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df_flt.unstack(1, fill_value=0.0), "pd.DataFrame | pd.Series[Any, DtypeObj]"
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df_flt.unstack(1, fill_value=1), "pd.DataFrame | pd.Series[Any, DtypeObj]"
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df_sr.unstack(1, fill_value="string"),
            "pd.DataFrame | pd.Series[Any, DtypeObj]",
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.unstack(0, sort=False), "pd.DataFrame | pd.Series[Any, DtypeObj]"
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.unstack(1, fill_value=pd.Timestamp(2023, 4, 5), sort=True),
            "pd.DataFrame | pd.Series[Any, DtypeObj]",
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df_flt.unstack(1, fill_value=0.0, sort=False),
            "pd.DataFrame | pd.Series[Any, DtypeObj]",
        ),
        pd.DataFrame,
    )


def test_from_records() -> None:
    # test with np.ndarray
    arr = np.array([[1, "a"], [2, "b"]], dtype=object).reshape(2, 2)
    check(assert_type(pd.DataFrame.from_records(arr), pd.DataFrame), pd.DataFrame)

    # testing with list of tuples
    data_tuples = [(1, "a"), (2, "b"), (3, "c")]
    check(
        assert_type(
            pd.DataFrame.from_records(data_tuples, columns=["id", "name"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # testing with an iterable of tuples
    check(
        assert_type(
            pd.DataFrame.from_records(iter(data_tuples), columns=["id", "name"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # testing with pd.Index as columns parameter
    check(
        assert_type(
            pd.DataFrame.from_records(data_tuples, columns=pd.Index(["id", "name"])),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # testing with list of dictionaries
    data_dict_list = [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]
    check(
        assert_type(
            pd.DataFrame.from_records(data_dict_list, columns=["id", "name"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # test with an iterable of dictionaries
    check(
        assert_type(
            pd.DataFrame.from_records(iter(data_dict_list), columns=["id", "name"]),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # Testing with index parameter as string
    check(
        assert_type(
            pd.DataFrame.from_records(data_tuples, columns=["id", "name"], index="id"),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # Testing with index parameter as sequence
    check(
        assert_type(
            pd.DataFrame.from_records(
                data_tuples, columns=["id", "name"], index=["id"]
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # Testing with exclude parameter
    check(
        assert_type(
            pd.DataFrame.from_records(
                [(1, "a", "extra"), (2, "b", "extra")],
                columns=["id", "name", "extra"],
                exclude=["extra"],
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # Testing with all parameters
    check(
        assert_type(
            pd.DataFrame.from_records(
                data_tuples,
                index=None,
                columns=["id", "name"],
                exclude=None,
                coerce_float=True,
                nrows=2,
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # Testing parameter order
    check(
        assert_type(
            pd.DataFrame.from_records(
                data_tuples, columns=["id", "name"], exclude=None
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    # GH1358
    data, py_l = [[1, 2, 3], [4, 5, 6]], ["a", "b"]

    check(
        assert_type(pd.DataFrame.from_records(data, pd.Index(py_l)), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(pd.DataFrame.from_records(data, pd.Series(py_l)), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_records(data, pd.Series(py_l).array), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_records(data, pd.Series(py_l).values), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(pd.DataFrame.from_records(data, np.asarray(py_l)), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            pd.DataFrame.from_records(data, np.asarray(py_l, np.str_)), pd.DataFrame
        ),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        # test with single dictionary
        data_single_dict = {"id": 1, "name": "a"}
        _0 = pd.DataFrame.from_records(data_single_dict, index=["0"])  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]

        # testing with mapping of sequences
        data_mapping_dict = {"id": [1, 2], "name": ["a", "b"]}
        _1 = pd.DataFrame.from_records(data_mapping_dict)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_frame_index_setter() -> None:
    """Test DataFrame.index setter property GH1366."""
    df = pd.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})

    check(assert_type(df.index, pd.Index), pd.Index)
    df.index = [2, 3]
    check(assert_type(df.index, pd.Index), pd.Index)


def test_frame_delitem() -> None:
    """Test deleting the first column."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})

    check(assert_type(df.__delitem__("A"), None), type(None))
    del df["B"]


def test_frame_copy_deprecated() -> None:
    """Test that copy argument is deprecated from 3.0 for various DataFrame methods."""
    df = pd.DataFrame({"a": [1, 2, 3]})

    if TYPE_CHECKING_INVALID_USAGE:
        df.truncate(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.tz_convert("UTC", copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.tz_localize("UTC", copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.infer_objects(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.set_axis([1, 2, 3], copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.to_period(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        df.to_timestamp(copy=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_rolling_first() -> None:
    """Test DataFrame.rolling.first method."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})
    check(assert_type(df.rolling(3).first(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.rolling(3).first(numeric_only=True), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.rolling(3).first(numeric_only=False), pd.DataFrame), pd.DataFrame
    )


def test_rolling_last() -> None:
    """Test DataFrame.rolling.last method."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})
    check(assert_type(df.rolling(3).last(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.rolling(3).last(numeric_only=True), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.rolling(3).last(numeric_only=False), pd.DataFrame), pd.DataFrame
    )


def test_rolling_nunique() -> None:
    """Test DataFrame.rolling.nunique method."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})
    check(assert_type(df.rolling(3).nunique(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.rolling(3).nunique(numeric_only=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.rolling(3).nunique(numeric_only=False), pd.DataFrame),
        pd.DataFrame,
    )


def test_expanding_first() -> None:
    """Test DataFrame.expanding.first method."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})
    check(assert_type(df.expanding().first(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.expanding().first(numeric_only=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.expanding().first(numeric_only=False), pd.DataFrame),
        pd.DataFrame,
    )


def test_expanding_last() -> None:
    """Test DataFrame.expanding.last method."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})
    check(assert_type(df.expanding().last(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.expanding().last(numeric_only=True), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(df.expanding().last(numeric_only=False), pd.DataFrame), pd.DataFrame
    )


def test_expanding_nunique() -> None:
    """Test DataFrame.expanding.nunique method."""
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]})
    check(assert_type(df.expanding().nunique(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.expanding().nunique(numeric_only=True), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.expanding().nunique(numeric_only=False), pd.DataFrame),
        pd.DataFrame,
    )


def test_frame_corrwith() -> None:
    """Test DataFrame.corrwith with min_periods argument."""
    df1 = pd.DataFrame(
        {
            "A": [1, np.nan, 7, 8],
            "B": [False, True, True, False],
            "C": [10, 4, 9, 3],
        }
    )
    df2 = df1[["B", "C"]]
    check_series(
        assert_type((df1 + 1).corrwith(df2["B"]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(
            (df1 + 1).corrwith(df2["B"], min_periods=2), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.floating,
    )

    check_series(
        assert_type((df1 + 1).corrwith(df2), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(
            (df1 + 1).corrwith(df2, min_periods=2), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.floating,
    )


def test_frame_pipe() -> None:
    """Test Rolling.pipe and Expanding.pipe."""
    df = pd.DataFrame(
        {
            "B": np.random.default_rng(2).standard_normal(10),
            "C": np.random.default_rng(2).standard_normal(10),
        }
    )

    def func_r(x: pd.DataFrame, k: int) -> pd.Series:
        return x.max() - k * x.min()

    def func_e(x: pd.DataFrame, k: int) -> pd.Series:
        return x.max() - k * x.min()

    check(
        assert_type(df.rolling(2).pipe(lambda x: x.min() - x.max()), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.rolling(2).pipe(func_r, k=2), pd.DataFrame), pd.DataFrame)

    check(
        assert_type(df.expanding().pipe(lambda x: x.min() - x.max()), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.expanding().pipe(func_e, k=2), pd.DataFrame), pd.DataFrame)
