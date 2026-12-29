import datetime as dt
from typing import Any  # noqa: F401
from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.api.typing.aliases import TimeUnit
import pytz

from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
    pytest_warns_bounded,
    pytest_warns_dt_alias_pandas4,
)


def test_dt_accessors() -> None:
    # GH 131
    i0 = pd.date_range(start="2022-06-01", periods=10)
    check(assert_type(i0, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)

    s0 = pd.Series(i0)

    check_series(
        assert_type(s0.dt.date, "pd.Series[dt.date, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.date,
    )
    check_series(
        assert_type(s0.dt.time, "pd.Series[dt.time, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.time,
    )
    check_series(
        assert_type(s0.dt.timetz, "pd.Series[dt.time, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.time,
    )
    check_series(
        assert_type(s0.dt.year, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.month, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.day, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.hour, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.minute, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.second, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.microsecond, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.nanosecond, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )

    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(s0.dt.dayofweek, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )

    check_series(
        assert_type(s0.dt.day_of_week, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )

    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(s0.dt.weekday, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )

    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(s0.dt.dayofyear, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )

    check_series(
        assert_type(s0.dt.day_of_year, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.quarter, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check_series(
        assert_type(s0.dt.is_month_start, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s0.dt.is_month_end, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s0.dt.is_quarter_start, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s0.dt.is_quarter_end, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s0.dt.is_year_start, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s0.dt.is_year_end, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(s0.dt.is_leap_year, "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )

    with pytest_warns_dt_alias_pandas4():
        check_series(
            assert_type(s0.dt.daysinmonth, "pd.Series[int, DtypeObj]"),
            np.dtypes.Int32DType,
            np.integer,
        )

    check_series(
        assert_type(s0.dt.days_in_month, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int32DType,
        np.integer,
    )
    check(assert_type(s0.dt.tz, dt.tzinfo | None), type(None))

    with pytest_warns_bounded(
        Pandas4Warning,
        "return a BaseOffset object instead of a string from Series.dt.freq",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(s0.dt.freq, str | None), str)

    check(assert_type(s0.dt.isocalendar(), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(s0.dt.to_period("D"), "pd.Series[pd.Period, DtypeObj]"),
        pd.PeriodDtype,
        pd.Period,
    )

    check_series(
        assert_type(s0.dt.to_pydatetime(), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        dt.datetime,
    )
    s0_local = s0.dt.tz_localize("UTC")
    check_series(
        assert_type(s0_local, "pd.Series[pd.Timestamp, DtypeObj]"),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0.dt.tz_localize(None), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.tz_localize(pytz.UTC, nonexistent=dt.timedelta(0)),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.tz_localize(pytz.timezone("America/New_York")),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0_local.dt.tz_convert("America/Panama"),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0_local.dt.tz_convert(None), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0_local.dt.tz_convert(pytz.UTC), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0_local.dt.tz_convert(1), "pd.Series[pd.Timestamp, DtypeObj]"),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0_local.dt.tz_convert(pytz.timezone("America/New_York")),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        pd.DatetimeTZDtype,
        pd.Timestamp,
    )
    check(assert_type(s0.dt.tz, dt.tzinfo | None), type(None))
    check(assert_type(s0_local.dt.tz, dt.tzinfo | None), dt.tzinfo)
    check_series(
        assert_type(s0.dt.normalize(), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0.dt.strftime("%Y"), "pd.Series[str, DtypeObj]"),
        pd.StringDtype,
        str,
    )
    check_series(
        assert_type(
            s0.dt.round("D", nonexistent=dt.timedelta(1)),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.round(dt.timedelta(days=1)), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.round("D", ambiguous="infer"), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.floor("D", nonexistent=dt.timedelta(1)),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.floor(dt.timedelta(days=1)), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.floor("D", ambiguous="raise"), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.ceil("D", nonexistent=dt.timedelta(1)),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.ceil(dt.timedelta(days=1)), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.ceil("D", ambiguous="NaT"), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.ceil("D", ambiguous=True), "pd.Series[pd.Timestamp, DtypeObj]"
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s0.dt.ceil("D", ambiguous=np.array([True, False])),
            "pd.Series[pd.Timestamp, DtypeObj]",
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0.dt.month_name(), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check_series(
        assert_type(s0.dt.day_name(), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check(assert_type(s0.dt.unit, TimeUnit), str)
    check_series(
        assert_type(s0.dt.as_unit("s"), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0.dt.as_unit("ms"), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0.dt.as_unit("us"), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s0.dt.as_unit("ns"), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        _to_pytimedelta = s0.dt.to_pytimedelta()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _components = s0.dt.components  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _days = s0.dt.days  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _seconds = s0.dt.seconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _microseconds = s0.dt.microseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _nanoseconds = s0.dt.nanoseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _total_seconds = s0.dt.total_seconds()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _start_time = s0.dt.start_time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _end_time = s0.dt.end_time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _qyear = s0.dt.qyear  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _to_timestamp = s0.dt.to_timestamp()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _asfreq = s0.dt.asfreq("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
