import datetime as dt
from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import TimeUnit
import pytz

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    pytest_warns_dt_alias_pandas4,
)
from tests._typing import (
    np_1darray_bool,
    np_1darray_int64,
    np_1darray_object,
)

from pandas.tseries.offsets import BaseOffset


def test_accessors() -> None:
    # GH 194
    x = pd.DatetimeIndex(["2022-08-14", "2022-08-20"])
    check(assert_type(x.month, "pd.Index[int]"), pd.Index)

    i0 = pd.date_range(start="2022-06-01", periods=10)
    check(assert_type(i0, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)

    check(assert_type(i0.date, np_1darray_object), np_1darray_object, dt.date)
    check(assert_type(i0.time, np_1darray_object), np_1darray_object, dt.time)
    check(assert_type(i0.timetz, np_1darray_object), np_1darray_object, dt.time)
    check(assert_type(i0.year, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.month, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.day, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.hour, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.minute, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.second, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.microsecond, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.nanosecond, "pd.Index[int]"), pd.Index, np.int32)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.dayofweek, "pd.Index[int]"), pd.Index, np.int32)

    check(assert_type(i0.day_of_week, "pd.Index[int]"), pd.Index, np.int32)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.weekday, "pd.Index[int]"), pd.Index, np.int32)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.dayofyear, "pd.Index[int]"), pd.Index, np.int32)

    check(assert_type(i0.day_of_year, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.quarter, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.is_month_start, np_1darray_bool), np_1darray_bool)
    check(assert_type(i0.is_month_end, np_1darray_bool), np_1darray_bool)
    check(assert_type(i0.is_quarter_start, np_1darray_bool), np_1darray_bool)
    check(assert_type(i0.is_quarter_end, np_1darray_bool), np_1darray_bool)
    check(assert_type(i0.is_year_start, np_1darray_bool), np_1darray_bool)
    check(assert_type(i0.is_year_end, np_1darray_bool), np_1darray_bool)
    check(assert_type(i0.is_leap_year, np_1darray_bool), np_1darray_bool)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.daysinmonth, "pd.Index[int]"), pd.Index, np.int32)

    check(assert_type(i0.days_in_month, "pd.Index[int]"), pd.Index, np.int32)
    check(assert_type(i0.tz, dt.tzinfo | None), type(None))
    check(assert_type(i0.freq, BaseOffset | None), BaseOffset)
    check(assert_type(i0.asi8, np_1darray_int64), np_1darray_int64, np.int64)
    check(assert_type(i0.mean(), pd.Timestamp), pd.Timestamp)
    check(assert_type(i0.mean(skipna=False), pd.Timestamp), pd.Timestamp)
    check(assert_type(i0.isocalendar(), pd.DataFrame), pd.DataFrame)
    check(assert_type(i0.to_period("D"), pd.PeriodIndex), pd.PeriodIndex, pd.Period)
    check(
        assert_type(i0.to_pydatetime(), np_1darray_object),
        np_1darray_object,
        dt.datetime,
    )
    ilocal = i0.tz_localize("UTC")
    check(assert_type(ilocal, pd.DatetimeIndex), pd.DatetimeIndex)
    check(assert_type(i0.tz_localize(pytz.UTC), pd.DatetimeIndex), pd.DatetimeIndex)
    check(
        assert_type(i0.tz_localize(pytz.timezone("America/Chicago")), pd.DatetimeIndex),
        pd.DatetimeIndex,
    )
    check(
        assert_type(ilocal.tz_convert("America/Panama"), pd.DatetimeIndex),
        pd.DatetimeIndex,
    )
    check(assert_type(ilocal.tz_convert(pytz.UTC), pd.DatetimeIndex), pd.DatetimeIndex)
    check(
        assert_type(
            ilocal.tz_convert(pytz.timezone("America/Los_Angeles")), pd.DatetimeIndex
        ),
        pd.DatetimeIndex,
    )
    check(assert_type(ilocal.tz, dt.tzinfo | None), dt.tzinfo)
    check(assert_type(i0.normalize(), pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(assert_type(i0.strftime("%Y"), "pd.Index[str]"), pd.Index, str)
    check(assert_type(i0.round("D"), pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(assert_type(i0.floor("D"), pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(assert_type(i0.ceil("D"), pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(
        assert_type(i0.round(dt.timedelta(days=1)), pd.DatetimeIndex),
        pd.DatetimeIndex,
        pd.Timestamp,
    )
    check(
        assert_type(i0.floor(dt.timedelta(days=1)), pd.DatetimeIndex),
        pd.DatetimeIndex,
        pd.Timestamp,
    )
    check(
        assert_type(i0.ceil(dt.timedelta(days=1)), pd.DatetimeIndex),
        pd.DatetimeIndex,
        pd.Timestamp,
    )
    check(assert_type(i0.month_name(), "pd.Index[str]"), pd.Index, str)
    check(assert_type(i0.day_name(), "pd.Index[str]"), pd.Index, str)
    check(assert_type(i0.is_normalized, bool), bool)
    check(assert_type(i0.unit, TimeUnit), str)
    check(assert_type(i0.as_unit("s"), pd.DatetimeIndex), pd.DatetimeIndex)
    check(assert_type(i0.as_unit("ms"), pd.DatetimeIndex), pd.DatetimeIndex)
    check(assert_type(i0.as_unit("us"), pd.DatetimeIndex), pd.DatetimeIndex)
    check(assert_type(i0.as_unit("ns"), pd.DatetimeIndex), pd.DatetimeIndex)

    if TYPE_CHECKING_INVALID_USAGE:
        _to_pytimedelta = i0.to_pytimedelta()  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _components = i0.components  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _days = i0.days  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _seconds = i0.seconds  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _microseconds = i0.microseconds  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _nanoseconds = i0.nanoseconds  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _total_seconds = i0.total_seconds()  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _start_time = i0.start_time  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _end_time = i0.end_time  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _qyear = i0.qyear  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _to_timestamp = i0.to_timestamp()  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
        _asfreq = i0.asfreq("D")  # type: ignore[attr-defined] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[missing-attribute] # ty: ignore[missing-attribute]
