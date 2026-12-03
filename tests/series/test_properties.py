import datetime as dt
from typing import (
    TYPE_CHECKING,
    Any,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import TimeUnit
from pandas.core.indexes.accessors import (
    DatetimeProperties,
    PeriodProperties,
    TimedeltaProperties,
)
import pytz

from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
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
    check(
        assert_type(df["ts"].dt, "SeriesDtProperties[Any]"),
        DatetimeProperties,
    )
    check(
        assert_type(df["td"].dt, "SeriesDtProperties[Any]"),
        TimedeltaProperties,
    )

    check(
        assert_type(df["ts"].dt.year, "pd.Series[int]"),
        pd.Series,
        np.integer,
    )
    check(
        assert_type(df["td"].dt.total_seconds(), "pd.Series[float]"),
        pd.Series,
        np.floating,
    )
    check(
        assert_type(df["ts"].dt.ceil("D"), "pd.Series[Any]"),
        pd.Series,
        pd.Timestamp,
    )
    df_p = pd.DataFrame({"p": pd.period_range(start="2022-06-01", periods=2)})
    check(assert_type(df_p["p"].dt.freq, Any), pd.offsets.BaseOffset)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = pd.Series([1]).dt  # type: ignore[type-var] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-specialization] # ty: ignore[invalid-attribute-access]
        _1 = pd.Series(["2025-01-01"]).dt  # type: ignore[type-var] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-specialization] # ty: ignore[invalid-attribute-access]
        _2 = pd.Series([pd.Timedelta(1, "s")]).dt.year  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _3 = pd.Series([pd.Timestamp(2025, 9, 28)]).dt.total_seconds()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _4 = pd.period_range(start="2022-06-01", periods=10).to_series().dt.ceil("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_series_dt_accessors() -> None:
    # GH 131
    i0 = pd.date_range(start="2022-06-01", periods=10)
    check(assert_type(i0, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)

    s0 = pd.Series(i0)

    check(assert_type(s0.dt.date, "pd.Series[dt.date]"), pd.Series, dt.date)
    check(assert_type(s0.dt.time, "pd.Series[dt.time]"), pd.Series, dt.time)
    check(assert_type(s0.dt.timetz, "pd.Series[dt.time]"), pd.Series, dt.time)
    check(assert_type(s0.dt.year, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.month, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.day, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.hour, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.minute, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.second, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.microsecond, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.nanosecond, "pd.Series[int]"), pd.Series, np.integer)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(s0.dt.dayofweek, "pd.Series[int]"), pd.Series, np.integer)

    check(assert_type(s0.dt.day_of_week, "pd.Series[int]"), pd.Series, np.integer)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(s0.dt.weekday, "pd.Series[int]"), pd.Series, np.integer)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(s0.dt.dayofyear, "pd.Series[int]"), pd.Series, np.integer)

    check(assert_type(s0.dt.day_of_year, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.quarter, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.is_month_start, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(s0.dt.is_month_end, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(s0.dt.is_quarter_start, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(s0.dt.is_quarter_end, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(s0.dt.is_year_start, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(s0.dt.is_year_end, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(s0.dt.is_leap_year, "pd.Series[bool]"), pd.Series, np.bool_)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(s0.dt.daysinmonth, "pd.Series[int]"), pd.Series, np.integer)

    check(assert_type(s0.dt.days_in_month, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s0.dt.tz, dt.tzinfo | None), type(None))

    with pytest_warns_bounded(
        Pandas4Warning,
        "return a BaseOffset object instead of a string from Series.dt.freq",
        upper="4.0.0",
    ):
        check(assert_type(s0.dt.freq, str | None), str)

    check(assert_type(s0.dt.isocalendar(), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(s0.dt.to_period("D"), "pd.Series[pd.Period]"), pd.Series, pd.Period
    )

    check(assert_type(s0.dt.to_pydatetime(), "pd.Series"), pd.Series, dt.datetime)
    s0_local = s0.dt.tz_localize("UTC")
    check(assert_type(s0_local, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(
        assert_type(s0.dt.tz_localize(None), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s0.dt.tz_localize(pytz.UTC, nonexistent=dt.timedelta(0)),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s0.dt.tz_localize(pytz.timezone("America/New_York")),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s0_local.dt.tz_convert("America/Panama"), "pd.Series[pd.Timestamp]"
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0_local.dt.tz_convert(None), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0_local.dt.tz_convert(pytz.UTC), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0_local.dt.tz_convert(1), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s0_local.dt.tz_convert(pytz.timezone("America/New_York")),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(assert_type(s0.dt.tz, dt.tzinfo | None), type(None))
    check(assert_type(s0_local.dt.tz, dt.tzinfo | None), dt.tzinfo)
    check(
        assert_type(s0.dt.normalize(), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(assert_type(s0.dt.strftime("%Y"), "pd.Series[str]"), pd.Series, str)
    check(
        assert_type(
            s0.dt.round("D", nonexistent=dt.timedelta(1)), "pd.Series[pd.Timestamp]"
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.round(dt.timedelta(days=1)), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.round("D", ambiguous="infer"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s0.dt.floor("D", nonexistent=dt.timedelta(1)), "pd.Series[pd.Timestamp]"
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.floor(dt.timedelta(days=1)), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.floor("D", ambiguous="raise"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s0.dt.ceil("D", nonexistent=dt.timedelta(1)), "pd.Series[pd.Timestamp]"
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.ceil(dt.timedelta(days=1)), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.ceil("D", ambiguous="NaT"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.ceil("D", ambiguous=True), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s0.dt.ceil("D", ambiguous=np.array([True, False])),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )
    check(assert_type(s0.dt.month_name(), "pd.Series[str]"), pd.Series, str)
    check(assert_type(s0.dt.day_name(), "pd.Series[str]"), pd.Series, str)
    check(assert_type(s0.dt.unit, TimeUnit), str)
    check(
        assert_type(s0.dt.as_unit("s"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.as_unit("ms"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.as_unit("us"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s0.dt.as_unit("ns"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )

    i1 = pd.period_range(start="2022-06-01", periods=10)

    check(assert_type(i1, pd.PeriodIndex), pd.PeriodIndex)

    s1 = pd.Series(i1)

    check(assert_type(s1.dt.qyear, "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(s1.dt.start_time, "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s1.dt.end_time, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp
    )
    check(
        assert_type(s1.dt.to_timestamp(), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(assert_type(s1.dt.asfreq("D"), "pd.Series[pd.Period]"), pd.Series, pd.Period)

    i2 = pd.timedelta_range(start="1 day", periods=10)
    check(assert_type(i2, pd.TimedeltaIndex), pd.TimedeltaIndex)

    check(
        assert_type(i2.to_series(), "pd.Series[pd.Timedelta]"), pd.Series, pd.Timedelta
    )

    s2 = pd.Series(i2)

    check(assert_type(s2.dt.days, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s2.dt.seconds, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s2.dt.microseconds, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s2.dt.nanoseconds, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(s2.dt.components, pd.DataFrame), pd.DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        "The behavior of TimedeltaProperties.to_pytimedelta is deprecated",
        upper="4.0.0",
    ):
        check(
            assert_type(s2.dt.to_pytimedelta(), np_1darray_object),
            np_1darray_object,
            dt.timedelta,
        )
    check(assert_type(s2.dt.total_seconds(), "pd.Series[float]"), pd.Series, float)
    check(
        assert_type(s2.dt.round(dt.timedelta(days=1)), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s2.dt.floor(dt.timedelta(days=1)), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s2.dt.ceil(dt.timedelta(days=1)), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(assert_type(s2.dt.unit, TimeUnit), str)
    check(
        assert_type(s2.dt.as_unit("s"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s2.dt.as_unit("ms"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s2.dt.as_unit("us"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s2.dt.as_unit("ns"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )

    # Checks for general Series other than Series[Timestamp] and Series[Timedelta]

    s4 = pd.Series([pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")])

    check(assert_type(s4, "pd.Series[pd.Timestamp]"), pd.Series, pd.Timestamp)
    check(assert_type(s4.dt.unit, TimeUnit), str)
    check(
        assert_type(s4.dt.as_unit("s"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s4.dt.as_unit("ms"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s4.dt.as_unit("us"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(s4.dt.as_unit("ns"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )

    s5 = pd.Series([pd.Timedelta("1 day"), pd.Timedelta("2 days")])

    check(assert_type(s5.dt.unit, TimeUnit), str)
    check(
        assert_type(s5.dt.as_unit("s"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s5.dt.as_unit("ms"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s5.dt.as_unit("us"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(s5.dt.as_unit("ns"), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )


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
