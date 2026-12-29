import datetime as dt
from typing import (
    TYPE_CHECKING,
    Any,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.api.typing.aliases import TimeUnit
from pandas.core.indexes.accessors import (
    DatetimeProperties,
    PeriodProperties,
    TimedeltaProperties,
)
import pyarrow as pa

from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
    pytest_warns_bounded,
    pytest_warns_dt_alias_pandas4,
)
from tests._typing import np_1darray_object

if TYPE_CHECKING:
    from pandas.core.indexes.accessors import SeriesDtProperties  # noqa: F401


def test_property_dt() -> None:
    """Test the Series.dt property"""
    check(
        assert_type(
            pd.Series([pd.Timestamp(2025, 9, 28)]).dt,
            "SeriesDtProperties[pd.Timestamp]",
        ),
        DatetimeProperties,
    )
    check(
        assert_type(
            pd.Series([pd.Timedelta(1, "s")]).dt, "SeriesDtProperties[pd.Timedelta]"
        ),
        TimedeltaProperties,
    )
    check(
        assert_type(
            pd.period_range(start="2022-06-01", periods=10).to_series().dt,
            "SeriesDtProperties[pd.Period]",
        ),
        PeriodProperties,
    )

    df = pd.DataFrame({"ts": [pd.Timestamp(2025, 12, 6)], "td": [pd.Timedelta(1, "s")]})
    check(assert_type(df["ts"].dt, "SeriesDtProperties[Any]"), DatetimeProperties)
    check(assert_type(df["td"].dt, "SeriesDtProperties[Any]"), TimedeltaProperties)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = pd.Series([1]).dt  # type: ignore[type-var] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-specialization] # ty: ignore[invalid-attribute-access]
        _1 = pd.Series(["2025-01-01"]).dt  # type: ignore[type-var] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-specialization] # ty: ignore[invalid-attribute-access]


def test_series_dt_any_timestamp_period() -> None:
    """Test the `.dt` members that `Series[Any]` shares with Timestamp and Period."""
    df = pd.DataFrame(
        {
            "ts": pd.date_range(start="2022-06-01", periods=10),
            "p": pd.period_range(start="2022-06-01", periods=10),
        }
    )

    ts = df["ts"]
    check_series(
        assert_type(ts, "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(ts.dt.year, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.month, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.day, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.hour, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.minute, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.second, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(ts.dt.dayofweek, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )
    check_series(
        assert_type(ts.dt.day_of_week, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(ts.dt.weekday, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(ts.dt.dayofyear, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )
    check_series(
        assert_type(ts.dt.day_of_year, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.quarter, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(ts.dt.daysinmonth, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )
    check_series(
        assert_type(ts.dt.days_in_month, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.is_leap_year, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(ts.dt.strftime("%Y"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )

    p = df["p"]
    check_series(assert_type(p, "pd.Series[Any, DtypeObj]"), pd.PeriodDtype, pd.Period)
    check_series(
        assert_type(p.dt.year, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.month, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.day, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.hour, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.minute, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.second, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(p.dt.dayofweek, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int64DType,
            np.integer,
        )
    check_series(
        assert_type(p.dt.day_of_week, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(p.dt.weekday, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int64DType,
            np.integer,
        )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(p.dt.dayofyear, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int64DType,
            np.integer,
        )
    check_series(
        assert_type(p.dt.day_of_year, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.quarter, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(p.dt.daysinmonth, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int64DType,
            np.integer,
        )
    check_series(
        assert_type(p.dt.days_in_month, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.is_leap_year, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(p.dt.strftime("%Y"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )


def test_series_dt_any_timestamp_timedelta() -> None:
    """Test the `.dt` members that `Series[Any]` shares with Timestamp and Timedelta."""
    df = pd.DataFrame(
        {
            "ts": pd.date_range(start="2022-06-01", periods=10),
            "td": pd.timedelta_range(start="1 day", periods=10),
        }
    )

    ts = df["ts"]
    check_series(
        assert_type(ts, "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(ts.dt.round("D"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(ts.dt.floor("D"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(ts.dt.ceil("D"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check(assert_type(ts.dt.unit, TimeUnit), str)
    check_series(
        assert_type(ts.dt.as_unit("s"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )

    td = df["td"]
    check_series(
        assert_type(td, "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(td.dt.round("D"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(td.dt.floor("D"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(td.dt.ceil("D"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check(assert_type(td.dt.unit, TimeUnit), str)
    check_series(
        assert_type(td.dt.as_unit("s"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )


def test_series_dt_any_timestamp() -> None:
    """Test the Timestamp-only `.dt` members on `Series[Any]`."""
    df = pd.DataFrame(
        {
            "ts": pd.date_range(start="2022-06-01", periods=10),
            "ts_utc": pd.date_range(start="2022-06-01", periods=10, tz="UTC"),
        }
    )

    ts = df["ts"]
    check_series(
        assert_type(ts, "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(ts.dt.microsecond, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.nanosecond, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(ts.dt.is_month_start, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(ts.dt.is_month_end, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(ts.dt.is_quarter_start, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(ts.dt.is_quarter_end, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(ts.dt.is_year_start, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(ts.dt.is_year_end, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check(assert_type(ts.dt.tz, dt.tzinfo | None), type(None))
    check_series(
        assert_type(ts.dt.date, "pd.Series[dt.date, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.date,
    )
    check_series(
        assert_type(ts.dt.time, "pd.Series[dt.time, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.time,
    )
    check_series(
        assert_type(ts.dt.timetz, "pd.Series[dt.time, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.time,
    )
    check_series(
        assert_type(ts.dt.to_period("D"), "pd.Series[pd.Period, DtypeObj]"),
        pd.PeriodDtype,
        pd.Period,
    )
    check_series(
        assert_type(ts.dt.tz_localize("UTC"), "pd.Series[pd.Timestamp, DtypeObj]"),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check_series(
        assert_type(ts.dt.normalize(), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(ts.dt.month_name(), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check_series(
        assert_type(ts.dt.day_name(), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check_series(
        assert_type(ts.dt.to_pydatetime(), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.datetime,
    )
    check(assert_type(ts.dt.isocalendar(), pd.DataFrame), pd.DataFrame)

    ts_utc = df["ts_utc"]
    check_series(
        assert_type(ts_utc, "pd.Series[Any, DtypeObj]"),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check(assert_type(ts_utc.dt.tz, dt.tzinfo | None), dt.tzinfo)
    check_series(
        assert_type(
            ts_utc.dt.tz_convert("America/Panama"), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )


def test_series_dt_any_timedelta() -> None:
    """Test the Timedelta-only `.dt` members on `Series[Any]`."""
    df = pd.DataFrame({"td": pd.timedelta_range(start="1 day", periods=10)})

    td = df["td"]
    check_series(
        assert_type(td, "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(td.dt.days, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(td.dt.seconds, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(td.dt.microseconds, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(td.dt.nanoseconds, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check(assert_type(td.dt.components, pd.DataFrame), pd.DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        "The behavior of TimedeltaProperties.to_pytimedelta is deprecated",
        lower="3.1.2",
        upper="4.0.0",
    ):
        check(
            assert_type(td.dt.to_pytimedelta(), np_1darray_object),
            np_1darray_object,
            dt.timedelta,
        )
    check_series(
        assert_type(td.dt.total_seconds(), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )


def test_series_dt_any_period() -> None:
    """Test the Period-only `.dt` members on `Series[Any]`."""
    df = pd.DataFrame({"p": pd.period_range(start="2022-06-01", periods=10)})

    p = df["p"]
    check_series(assert_type(p, "pd.Series[Any, DtypeObj]"), pd.PeriodDtype, pd.Period)
    check_series(
        assert_type(p.dt.qyear, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(p.dt.start_time, "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(p.dt.end_time, "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(p.dt.to_timestamp(), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(p.dt.asfreq("D"), "pd.Series[pd.Period, DtypeObj]"),
        pd.PeriodDtype,
        pd.Period,
    )


def test_series_dt_any_freq() -> None:
    """Test `.dt.freq` on `Series[Any]`: a `str` or a `BaseOffset` at runtime."""
    df = pd.DataFrame(
        {
            "ts": pd.date_range(start="2022-06-01", periods=10),
            "td": pd.timedelta_range(start="1 day", periods=10),
            "p": pd.period_range(start="2022-06-01", periods=10),
        }
    )

    with pytest_warns_bounded(
        Pandas4Warning,
        "return a BaseOffset object instead of a string from Series.dt.freq",
        lower="3.1.2",
        upper="4.0.0",
    ):
        check(assert_type(df["ts"].dt.freq, Any), str)
    with pytest_warns_bounded(
        Pandas4Warning,
        "return a BaseOffset object instead of a string from Series.dt.freq",
        lower="3.1.2",
        upper="4.0.0",
    ):
        check(assert_type(df["td"].dt.freq, Any), str)
    check(assert_type(df["p"].dt.freq, Any), pd.offsets.BaseOffset)


def test_property_list() -> None:
    series = pd.Series([[1, 2, 3], [4, 5]], dtype=pd.ArrowDtype(pa.list_(pa.int64())))
    check_series(
        assert_type(series.list.len(), "pd.Series[int, DtypeObj]"),
        pd.ArrowDtype(pa.int32()),
        int,
    )
    check_series(
        assert_type(series.list.flatten(), "pd.Series[Any, DtypeObj]"),
        pd.ArrowDtype(pa.int64()),
    )
    check_series(
        assert_type(series.list[0], "pd.Series[Any, DtypeObj]"),
        pd.ArrowDtype(pa.int64()),
    )
    check_series(assert_type(series.list[1:], "pd.Series[Any, DtypeObj]"), series.dtype)

    if TYPE_CHECKING_INVALID_USAGE:
        for _ in series.list:  # type: ignore[attr-defined,func-returns-value,unused-ignore] # pyright: ignore[reportGeneralTypeIssues,reportUnknownVariableType] # ty: ignore[not-iterable]
            pass


def test_property_array() -> None:
    """Test that Series.array returns ExtensionArray and its subclasses"""
    sr = pd.Series([1], dtype="category")
    check(assert_type(sr.array, "pd.Categorical[int]"), pd.Categorical, int)
    check(
        assert_type(pd.Series(pd.interval_range(0, 1)).array, pd.arrays.IntervalArray),
        pd.arrays.IntervalArray,
        pd.Interval,
    )
    check(
        assert_type(
            pd.Series([pd.Timestamp(2025, 9, 28)]).array, pd.arrays.DatetimeArray
        ),
        pd.arrays.DatetimeArray,
        pd.Timestamp,
    )
    check(
        assert_type(pd.Series([pd.Timedelta(1, "s")]).array, pd.arrays.TimedeltaArray),
        pd.arrays.TimedeltaArray,
        pd.Timedelta,
    )
    check(
        assert_type(pd.Series([1]).array, pd.api.extensions.ExtensionArray),
        pd.api.extensions.ExtensionArray,
        np.integer,
    )
    # python/mypy#19952: mypy believes ExtensionArray and its subclasses have a
    # conflict and gives Any for s.array
    check(assert_type(pd.Series([1, "s"]).array, pd.api.extensions.ExtensionArray), pd.api.extensions.ExtensionArray)  # type: ignore[assert-type]
