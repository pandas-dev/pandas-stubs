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

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = pd.Series([1]).dt  # type: ignore[type-var] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-specialization] # ty: ignore[invalid-attribute-access]
        _1 = pd.Series(["2025-01-01"]).dt  # type: ignore[type-var] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-specialization] # ty: ignore[invalid-attribute-access]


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


def test_series_dt_timestamp_invalid() -> None:
    s = pd.Series([pd.Timestamp(2025, 9, 28)])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s.dt.to_pytimedelta()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _1 = s.dt.components  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _2 = s.dt.days  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _3 = s.dt.seconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _4 = s.dt.microseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _5 = s.dt.nanoseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _6 = s.dt.total_seconds()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _7 = s.dt.start_time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _8 = s.dt.end_time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _9 = s.dt.qyear  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _10 = s.dt.to_timestamp()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _11 = s.dt.asfreq("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_series_dt_timedelta_invalid() -> None:
    s = pd.Series([pd.Timedelta(1, "s")])

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s.dt.year  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _1 = s.dt.month  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _2 = s.dt.day  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _3 = s.dt.hour  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _4 = s.dt.minute  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _5 = s.dt.second  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _6 = s.dt.weekday  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _7 = s.dt.dayofweek  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _8 = s.dt.day_of_week  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _9 = s.dt.dayofyear  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _10 = s.dt.day_of_year  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _11 = s.dt.quarter  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _12 = s.dt.days_in_month  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _13 = s.dt.daysinmonth  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _14 = s.dt.is_leap_year  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _15 = s.dt.strftime("%Y")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _16 = s.dt.microsecond  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _17 = s.dt.nanosecond  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _18 = s.dt.is_month_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _19 = s.dt.is_month_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _20 = s.dt.is_quarter_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _21 = s.dt.is_quarter_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _22 = s.dt.is_year_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _23 = s.dt.is_year_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _24 = s.dt.tz  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _25 = s.dt.date  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _26 = s.dt.time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _27 = s.dt.timetz  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _28 = s.dt.to_period()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _29 = s.dt.tz_localize("UTC")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _30 = s.dt.tz_convert("UTC")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _31 = s.dt.normalize()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _32 = s.dt.month_name()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _33 = s.dt.day_name()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _34 = s.dt.to_pydatetime()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _35 = s.dt.isocalendar()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _36 = s.dt.start_time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _37 = s.dt.end_time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _38 = s.dt.qyear  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _39 = s.dt.to_timestamp()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _40 = s.dt.asfreq("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_series_dt_period_invalid() -> None:
    s = pd.period_range(start="2022-06-01", periods=10).to_series()

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = s.dt.round("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _1 = s.dt.floor("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _2 = s.dt.ceil("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _3 = s.dt.unit  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _4 = s.dt.as_unit("s")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _5 = s.dt.microsecond  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _6 = s.dt.nanosecond  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _7 = s.dt.is_month_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _8 = s.dt.is_month_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _9 = s.dt.is_quarter_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _10 = s.dt.is_quarter_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _11 = s.dt.is_year_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _12 = s.dt.is_year_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _13 = s.dt.tz  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _14 = s.dt.date  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _15 = s.dt.time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _16 = s.dt.timetz  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _17 = s.dt.to_period()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _18 = s.dt.tz_localize("UTC")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _19 = s.dt.tz_convert("UTC")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _20 = s.dt.normalize()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _21 = s.dt.month_name()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _22 = s.dt.day_name()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _23 = s.dt.to_pydatetime()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _24 = s.dt.isocalendar()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _25 = s.dt.to_pytimedelta()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _26 = s.dt.components  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _27 = s.dt.days  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _28 = s.dt.seconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _29 = s.dt.microseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _30 = s.dt.nanoseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _31 = s.dt.total_seconds()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_series_dt_any_timestamp_period() -> None:
    """Test the `.dt` members that `Series[Any]` shares with Timestamp and Period."""
    df = pd.DataFrame(
        {
            "ts": pd.date_range(start="2022-06-01", periods=10),
            "p": pd.period_range(start="2022-06-01", periods=10),
        }
    )

    ts = df["ts"]
    check(assert_type(ts, pd.Series), pd.Series, pd.Timestamp)
    check(assert_type(ts.dt.year, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.month, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.day, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.hour, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.minute, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.second, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(ts.dt.dayofweek, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.day_of_week, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(ts.dt.weekday, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(ts.dt.dayofyear, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.day_of_year, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.quarter, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(ts.dt.daysinmonth, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.days_in_month, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.is_leap_year, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(ts.dt.strftime("%Y"), "pd.Series[str]"), pd.Series, str)

    p = df["p"]
    check(assert_type(p, pd.Series), pd.Series, pd.Period)
    check(assert_type(p.dt.year, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.month, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.day, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.hour, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.minute, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.second, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(p.dt.dayofweek, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.day_of_week, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(p.dt.weekday, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(p.dt.dayofyear, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.day_of_year, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.quarter, "pd.Series[int]"), pd.Series, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(p.dt.daysinmonth, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.days_in_month, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(p.dt.is_leap_year, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(p.dt.strftime("%Y"), "pd.Series[str]"), pd.Series, str)


def test_series_dt_any_timestamp_timedelta() -> None:
    """Test the `.dt` members that `Series[Any]` shares with Timestamp and Timedelta."""
    df = pd.DataFrame(
        {
            "ts": pd.date_range(start="2022-06-01", periods=10),
            "td": pd.timedelta_range(start="1 day", periods=10),
        }
    )

    ts = df["ts"]
    check(assert_type(ts, pd.Series), pd.Series, pd.Timestamp)
    check(assert_type(ts.dt.round("D"), "pd.Series[Any]"), pd.Series, pd.Timestamp)
    check(assert_type(ts.dt.floor("D"), "pd.Series[Any]"), pd.Series, pd.Timestamp)
    check(assert_type(ts.dt.ceil("D"), "pd.Series[Any]"), pd.Series, pd.Timestamp)
    check(assert_type(ts.dt.unit, TimeUnit), str)
    check(assert_type(ts.dt.as_unit("s"), "pd.Series[Any]"), pd.Series, pd.Timestamp)

    td = df["td"]
    check(assert_type(td, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(td.dt.round("D"), "pd.Series[Any]"), pd.Series, pd.Timedelta)
    check(assert_type(td.dt.floor("D"), "pd.Series[Any]"), pd.Series, pd.Timedelta)
    check(assert_type(td.dt.ceil("D"), "pd.Series[Any]"), pd.Series, pd.Timedelta)
    check(assert_type(td.dt.unit, TimeUnit), str)
    check(assert_type(td.dt.as_unit("s"), "pd.Series[Any]"), pd.Series, pd.Timedelta)


def test_series_dt_any_timestamp() -> None:
    """Test the Timestamp-only `.dt` members on `Series[Any]`."""
    df = pd.DataFrame(
        {
            "ts": pd.date_range(start="2022-06-01", periods=10),
            "ts_utc": pd.date_range(start="2022-06-01", periods=10, tz="UTC"),
        }
    )

    ts = df["ts"]
    check(assert_type(ts, pd.Series), pd.Series, pd.Timestamp)
    check(assert_type(ts.dt.microsecond, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.nanosecond, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(ts.dt.is_month_start, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(ts.dt.is_month_end, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(ts.dt.is_quarter_start, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(ts.dt.is_quarter_end, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(ts.dt.is_year_start, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(ts.dt.is_year_end, "pd.Series[bool]"), pd.Series, np.bool_)
    check(assert_type(ts.dt.tz, dt.tzinfo | None), type(None))
    check(assert_type(ts.dt.date, "pd.Series[dt.date]"), pd.Series, dt.date)
    check(assert_type(ts.dt.time, "pd.Series[dt.time]"), pd.Series, dt.time)
    check(assert_type(ts.dt.timetz, "pd.Series[dt.time]"), pd.Series, dt.time)
    check(
        assert_type(ts.dt.to_period("D"), "pd.Series[pd.Period]"),
        pd.Series,
        pd.Period,
    )
    check(
        assert_type(ts.dt.tz_localize("UTC"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(ts.dt.normalize(), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(assert_type(ts.dt.month_name(), "pd.Series[str]"), pd.Series, str)
    check(assert_type(ts.dt.day_name(), "pd.Series[str]"), pd.Series, str)
    check(assert_type(ts.dt.to_pydatetime(), pd.Series), pd.Series, dt.datetime)
    check(assert_type(ts.dt.isocalendar(), pd.DataFrame), pd.DataFrame)

    ts_utc = df["ts_utc"]
    check(assert_type(ts_utc, pd.Series), pd.Series, pd.Timestamp)
    check(assert_type(ts_utc.dt.tz, dt.tzinfo | None), dt.tzinfo)
    check(
        assert_type(ts_utc.dt.tz_convert("America/Panama"), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )


def test_series_dt_any_timedelta() -> None:
    """Test the Timedelta-only `.dt` members on `Series[Any]`."""
    df = pd.DataFrame({"td": pd.timedelta_range(start="1 day", periods=10)})

    td = df["td"]
    check(assert_type(td, pd.Series), pd.Series, pd.Timedelta)
    check(assert_type(td.dt.days, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(td.dt.seconds, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(td.dt.microseconds, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(td.dt.nanoseconds, "pd.Series[int]"), pd.Series, np.integer)
    check(assert_type(td.dt.components, pd.DataFrame), pd.DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        "The behavior of TimedeltaProperties.to_pytimedelta is deprecated",
        upper="4.0.0",
    ):
        check(
            assert_type(td.dt.to_pytimedelta(), np_1darray_object),
            np_1darray_object,
            dt.timedelta,
        )
    check(assert_type(td.dt.total_seconds(), "pd.Series[float]"), pd.Series, float)


def test_series_dt_any_period() -> None:
    """Test the Period-only `.dt` members on `Series[Any]`."""
    df = pd.DataFrame({"p": pd.period_range(start="2022-06-01", periods=10)})

    p = df["p"]
    check(assert_type(p, pd.Series), pd.Series, pd.Period)
    check(assert_type(p.dt.qyear, "pd.Series[int]"), pd.Series, np.integer)
    check(
        assert_type(p.dt.start_time, "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(p.dt.end_time, "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(p.dt.to_timestamp(), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(assert_type(p.dt.asfreq("D"), "pd.Series[pd.Period]"), pd.Series, pd.Period)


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
        upper="4.0.0",
    ):
        check(assert_type(df["ts"].dt.freq, Any), str)
    with pytest_warns_bounded(
        Pandas4Warning,
        "return a BaseOffset object instead of a string from Series.dt.freq",
        upper="4.0.0",
    ):
        check(assert_type(df["td"].dt.freq, Any), str)
    check(assert_type(df["p"].dt.freq, Any), pd.offsets.BaseOffset)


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
