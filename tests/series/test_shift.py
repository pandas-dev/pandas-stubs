import datetime
from typing import Any  # noqa: F401
from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)

from pandas.tseries.offsets import (
    BDay,
    BQuarterEnd,
    MonthEnd,
    Week,
    YearEnd,
)


def test_types_shift() -> None:
    """Test shift operator on series with different arguments."""
    s = pd.Series([1, 2, 3], index=pd.date_range("2020", periods=3))
    check_series(
        assert_type(s.shift(), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.shift(axis=0, periods=1), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(s.shift(-1, fill_value=0), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.shift(freq="1D"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.shift(freq=BDay(1)), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.shift(freq=BQuarterEnd(5)), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.shift(freq=MonthEnd(3)), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.shift(freq=Week(4)), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.shift(freq=YearEnd(2)), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(s.shift(freq=None, fill_value=None), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check(assert_type(s.shift([1, 2]), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift(periods=[0, -1]), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift([1, 2], fill_value=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift((1, 2), freq="1D"), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift([1, 2], suffix="_x"), pd.DataFrame), pd.DataFrame)
    periods = np.array([1, 2], dtype=np.int64)
    check(assert_type(s.shift(periods), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift(periods, fill_value=0), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        s.shift(freq="1D", fill_value=4)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        s.shift([1, 2], freq="1D", fill_value=0)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(["a", "b"])  # type: ignore[list-item] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload] # zuban: ignore[arg-type]
        s.shift("ab")  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(1, suffix="_x")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_shift_timestamp() -> None:
    """Test fill_value of pd.Series[pd.Timestamp].shift."""
    s = pd.Series(pd.date_range("2020", periods=3))
    ts = pd.Timestamp("2020")
    check_series(
        assert_type(s.shift(1, fill_value=ts), "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(
            s.shift(1, fill_value=np.datetime64("2020-01-02")),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.DateTime64DType,
        pd.Timestamp,
    )
    check_series(
        assert_type(s.shift(1, fill_value=pd.NA), "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
    )
    check_series(
        assert_type(s.shift(1, fill_value=pd.NaT), "pd.Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
    )
    check(assert_type(s.shift([1, 2], fill_value=ts), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        s.shift(1, fill_value=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(1, fill_value=np.int64(1))  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(1, fill_value="a")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift([1, 2], fill_value=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_shift_timedelta() -> None:
    """Test fill_value of pd.Series[pd.Timedelta].shift."""
    s = pd.Series(pd.to_timedelta([1, 2, 3], unit="D"))
    td = pd.Timedelta(1, "D")
    check_series(
        assert_type(s.shift(1, fill_value=td), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(
            s.shift(1, fill_value=np.timedelta64(1, "D")), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.TimeDelta64DType,
        pd.Timedelta,
    )
    check_series(
        assert_type(s.shift(1, fill_value=pd.NA), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )
    check_series(
        assert_type(s.shift(1, fill_value=pd.NaT), "pd.Series[Any, DtypeObj]"),
        np.dtypes.TimeDelta64DType,
    )
    check(assert_type(s.shift([1, 2], fill_value=td), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        s.shift(1, fill_value=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(1, fill_value=np.int64(1))  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(1, fill_value="a")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift([1, 2], fill_value=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_shift_period() -> None:
    """Test fill_value of pd.Series[pd.Period].shift."""
    s = pd.Series(pd.period_range("2020", periods=3, freq="D"))
    per = pd.Period("2020", "D")
    check_series(
        assert_type(s.shift(1, fill_value=per), "pd.Series[Any, DtypeObj]"),
        pd.PeriodDtype,
        pd.Period,
    )
    check_series(
        assert_type(s.shift(1, fill_value=pd.NA), "pd.Series[Any, DtypeObj]"),
        pd.PeriodDtype,
    )
    check_series(
        assert_type(s.shift(1, fill_value=pd.NaT), "pd.Series[Any, DtypeObj]"),
        pd.PeriodDtype,
    )
    check(assert_type(s.shift([1, 2], fill_value=per), pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        s.shift(1, fill_value=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(1, fill_value=np.int64(1))  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift(1, fill_value="a")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        s.shift([1, 2], fill_value=1)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_types_shift_date_time() -> None:
    """Test fill_value of pd.Series[date], [time], and object-dtype [datetime], [timedelta]."""
    s = pd.Series(pd.date_range("2020", periods=3))
    s_date = s.dt.date
    s_time = s.dt.time
    check_series(
        assert_type(
            s_date.shift(1, fill_value=datetime.date(2020, 1, 2)),
            "pd.Series[Any, DtypeObj]",
        ),
        np.dtypes.ObjectDType,
        datetime.date,
    )
    check_series(
        assert_type(
            s_time.shift(1, fill_value=datetime.time(1)), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.ObjectDType,
        datetime.time,
    )
    check(
        assert_type(
            s_date.shift([1, 2], fill_value=datetime.date(2020, 1, 2)), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(s_time.shift([1, 2], fill_value=datetime.time(1)), pd.DataFrame),
        pd.DataFrame,
    )
    s_datetime = pd.Series([datetime.datetime(2020, 1, 1)], dtype=object)
    s_timedelta = pd.Series([datetime.timedelta(1)], dtype=object)
    check_series(
        assert_type(s_datetime.shift(1, fill_value=0), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        int,
    )
    check_series(
        assert_type(s_timedelta.shift(1, fill_value=0), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        int,
    )
    check(
        assert_type(s_datetime.shift([1, 2], fill_value=0), pd.DataFrame), pd.DataFrame
    )


def test_types_shift_mixed_temporal() -> None:
    """Test missing fills of a Series that mixes datetime-like types."""
    s = pd.Series([pd.Timestamp("2020"), pd.Period("2020", "D")], dtype=object)
    check_series(
        assert_type(s.shift(1, fill_value=pd.NaT), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )
    check_series(
        assert_type(s.shift(1, fill_value=pd.NA), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )
    check(assert_type(s.shift([1, 2], fill_value=pd.NaT), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift([1, 2], fill_value=pd.NA), pd.DataFrame), pd.DataFrame)


def test_types_shift_any() -> None:
    """Test fill_value of pd.Series[Any].shift."""
    s_any = pd.DataFrame({"a": [1, 2, 3]})["a"]
    check_series(
        assert_type(s_any.shift(1, fill_value=0), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(s_any.shift([1, 2], fill_value=0), pd.DataFrame), pd.DataFrame)
