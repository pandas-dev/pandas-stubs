# mypy: disable-error-code=type-arg
# pyright: reportMissingTypeArgument=false,reportUnknownParameterType=false
# ty ignore missing-type-argument is unnecessary with dist, but necessary with src
# ty: ignore[missing-type-argument,unused-ignore-comment,unused-ignore-comment]
"""Test module for classes in pandas.api.typing."""

from pathlib import Path
from typing import (
    TypeAlias,
    assert_type,
)
import uuid

import numpy as np
import pandas as pd
from pandas import read_json
from pandas.api import typing as api_typing
from pandas.api.typing import (
    DataFrameGroupBy,
    DatetimeIndexResamplerGroupBy,
    Expanding,
    ExpandingGroupBy,
    ExponentialMovingWindow,
    ExponentialMovingWindowGroupBy,
    JsonReader,
    NaTType,
    NAType,
    PeriodIndexResamplerGroupBy,
    Resampler,
    Rolling,
    RollingGroupBy,
    SeriesGroupBy,
    StataReader,
    TimedeltaIndexResamplerGroupBy,
    TimeGrouper,
    Window,
)

from pandas.errors import Pandas4Warning

from tests import (
    check,
    pytest_warns_bounded,
)

ResamplerGroupBy: TypeAlias = (
    DatetimeIndexResamplerGroupBy
    | PeriodIndexResamplerGroupBy
    | TimedeltaIndexResamplerGroupBy
)


def test_dataframegroupby() -> None:
    df = pd.DataFrame({"a": [1, 2, 3]})
    group = df.groupby("a")

    def f1(gb: DataFrameGroupBy) -> None:
        check(gb, DataFrameGroupBy)

    f1(group)


def test_seriesgroupby() -> None:
    sr = pd.Series([1, 2, 3], index=pd.Index(["a", "b", "a"]))

    def f1(gb: SeriesGroupBy) -> None:
        check(gb, SeriesGroupBy)

    f1(sr.groupby(level=0))


def tests_datetimeindexersamplergroupby() -> None:
    idx = pd.date_range("1999-1-1", periods=365, freq="D")
    df = pd.DataFrame(
        np.random.standard_normal((365, 2)), index=idx, columns=["col1", "col2"]
    )
    gb_df = df.groupby("col2")

    def f1(gb: ResamplerGroupBy) -> None:
        check(gb, DatetimeIndexResamplerGroupBy)

    f1(gb_df.resample("ME"))


def test_timedeltaindexresamplergroupby() -> None:
    idx = pd.TimedeltaIndex(["0 days", "1 days", "2 days", "3 days", "4 days"])
    df = pd.DataFrame(
        np.random.standard_normal((5, 2)), index=idx, columns=["col1", "col2"]
    )
    gb_df = df.groupby("col2")

    def f1(gb: ResamplerGroupBy) -> None:
        check(gb, TimedeltaIndexResamplerGroupBy)

    f1(gb_df.resample("1D"))


def test_periodindexresamplergroupby() -> None:
    idx = pd.period_range("2020-01-28 09:00", periods=4, freq="D")
    df = pd.DataFrame(data=4 * [range(2)], index=idx, columns=["a", "b"])

    def f1(gb: ResamplerGroupBy) -> None:
        check(gb, PeriodIndexResamplerGroupBy)

    f1(df.groupby("a").resample("3min"))


def test_natype() -> None:
    i64dt = pd.Int64Dtype()
    check(assert_type(i64dt.na_value, NAType), NAType)


def test_nattype() -> None:
    td = pd.Timedelta("1 day")
    as_nat = pd.NaT

    check(assert_type(td + as_nat, NaTType), NaTType)


def test_expanding() -> None:
    df = pd.DataFrame({"B": [0, 1, 2, np.nan, 4]})

    def f1(gb: Expanding) -> None:
        check(gb, Expanding)

    f1(df.expanding())


def test_expanding_groubpy() -> None:
    df = pd.DataFrame({"B": [0, 1, 2, np.nan, 4]})

    def f1(gb: ExpandingGroupBy) -> None:
        check(gb, ExpandingGroupBy)

    f1(df.groupby("B").expanding())


def test_ewm() -> None:
    df = pd.DataFrame({"B": [0, 1, 2, np.nan, 4]})

    def f1(gb: ExponentialMovingWindow) -> None:
        check(gb, ExponentialMovingWindow)

    f1(df.ewm(2))


def test_ewm_groubpy() -> None:
    df = pd.DataFrame({"B": [0, 1, 2, np.nan, 4]})

    def f1(gb: ExponentialMovingWindowGroupBy) -> None:
        check(gb, ExponentialMovingWindowGroupBy)

    f1(df.groupby("B").ewm(2))


def test_json_reader(tmp_path: Path) -> None:
    df = pd.DataFrame({"B": [0, 1, 2, np.nan, 4]})

    def f1(gb: JsonReader) -> None:
        check(gb, JsonReader)

    path_str = str(tmp_path / str(uuid.uuid4()))
    # TODO: zubanls/zuban#693
    check(
        assert_type(df.to_json(path_str), None),  # zuban: ignore[func-returns-value]
        type(None),
    )
    json_reader = read_json(path_str, chunksize=1, lines=True)
    f1(json_reader)
    json_reader.close()


def test_resampler() -> None:
    s = pd.Series([1, 2, 3, 4, 5], index=pd.date_range("20130101", periods=5, freq="s"))

    def f1(gb: Resampler) -> None:
        check(gb, Resampler)

    f1(s.resample("3min"))


def test_rolling() -> None:
    df = pd.DataFrame({"B": [0, 1, 2, np.nan, 4]})

    def f1(gb: Rolling) -> None:
        check(gb, Rolling)

    f1(df.rolling(2))


def test_rolling_groupby() -> None:
    df = pd.DataFrame({"B": [0, 1, 2, np.nan, 4]})

    def f1(gb: RollingGroupBy) -> None:
        check(gb, RollingGroupBy)

    f1(df.groupby("B").rolling(2))


def test_timegrouper() -> None:
    grouper = pd.Grouper(key="Publish date", freq="1W")

    def f1(gb: TimeGrouper) -> None:
        check(gb, TimeGrouper)

    f1(grouper)


def test_window() -> None:
    ser = pd.Series([0, 1, 5, 2, 8])

    def f1(gb: Window) -> None:
        check(gb, Window)

    f1(ser.rolling(2, win_type="gaussian"))


def test_statereader(tmp_path: Path) -> None:
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["col_1", "col_2"])
    time_stamp = pd.Timestamp(2000, 2, 29, 14, 21)
    variable_labels = {"col_1": "This is an example"}
    path_str = str(tmp_path / str(uuid.uuid4()))
    df.to_stata(
        path_str, time_stamp=time_stamp, variable_labels=variable_labels, version=None
    )

    def f1(gb: StataReader) -> None:
        check(gb, StataReader)

    with StataReader(path_str) as reader:
        f1(reader)


def test_groupby_old_spelling() -> None:
    with pytest_warns_bounded(
        Pandas4Warning,
        "is deprecated and will be removed in a future version.",
        lower="3.1.0",
        upper="4.0.0",
        upper_exception=AttributeError,
    ):
        _ = api_typing.RollingGroupby  # type: ignore[attr-defined,unused-ignore] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
