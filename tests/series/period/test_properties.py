from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)


def test_dt_accessors() -> None:
    i1 = pd.period_range(start="2022-06-01", periods=10)

    check(assert_type(i1, pd.PeriodIndex), pd.PeriodIndex)

    s1 = pd.Series(i1)

    check_series(
        assert_type(s1.dt.qyear, "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s1.dt.start_time, "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s1.dt.end_time, "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s1.dt.to_timestamp(), "pd.Series[pd.Timestamp, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s1.dt.asfreq("D"), "pd.Series[pd.Period, DtypeObj]"),
        pd.PeriodDtype,
        pd.Period,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        _round = s1.dt.round("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _floor = s1.dt.floor("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _ceil = s1.dt.ceil("D")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _unit = s1.dt.unit  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _as_unit = s1.dt.as_unit("s")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _microsecond = s1.dt.microsecond  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _nanosecond = s1.dt.nanosecond  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _is_month_start = s1.dt.is_month_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _is_month_end = s1.dt.is_month_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _is_quarter_start = s1.dt.is_quarter_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _is_quarter_end = s1.dt.is_quarter_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _is_year_start = s1.dt.is_year_start  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _is_year_end = s1.dt.is_year_end  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _tz = s1.dt.tz  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _date = s1.dt.date  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _time = s1.dt.time  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _timetz = s1.dt.timetz  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _to_period = s1.dt.to_period()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _tz_localize = s1.dt.tz_localize("UTC")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _tz_convert = s1.dt.tz_convert("UTC")  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _normalize = s1.dt.normalize()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _month_name = s1.dt.month_name()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _day_name = s1.dt.day_name()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _to_pydatetime = s1.dt.to_pydatetime()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _isocalendar = s1.dt.isocalendar()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _to_pytimedelta = s1.dt.to_pytimedelta()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        _components = s1.dt.components  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _days = s1.dt.days  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _seconds = s1.dt.seconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _microseconds = s1.dt.microseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _nanoseconds = s1.dt.nanoseconds  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-attribute-access]
        _total_seconds = s1.dt.total_seconds()  # type: ignore[misc] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
