import datetime
from typing import assert_type

import numpy as np
import pandas as pd

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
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
    check(assert_type(s.shift(), pd.Series), pd.Series, np.floating)
    check(assert_type(s.shift(axis=0, periods=1), pd.Series), pd.Series, np.floating)
    check(assert_type(s.shift(-1, fill_value=0), pd.Series), pd.Series, np.integer)
    check(assert_type(s.shift(freq="1D"), pd.Series), pd.Series, np.integer)
    check(assert_type(s.shift(freq=BDay(1)), pd.Series), pd.Series, np.integer)
    check(assert_type(s.shift(freq=BQuarterEnd(5)), pd.Series), pd.Series, np.integer)
    check(assert_type(s.shift(freq=MonthEnd(3)), pd.Series), pd.Series, np.integer)
    check(assert_type(s.shift(freq=Week(4)), pd.Series), pd.Series, np.integer)
    check(assert_type(s.shift(freq=YearEnd(2)), pd.Series), pd.Series, np.integer)
    check(
        assert_type(s.shift(freq=None, fill_value=None), pd.Series),
        pd.Series,
        np.floating,
    )
    check(assert_type(s.shift([1, 2]), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift(periods=[0, -1]), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift([1, 2], fill_value=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift((1, 2), freq="1D"), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift([1, 2], suffix="_x"), pd.DataFrame), pd.DataFrame)
    periods = np.array([1, 2], dtype=np.int64)
    check(
        assert_type(s.shift(periods), pd.DataFrame),  # zuban: ignore[assert-type]
        pd.DataFrame,
    )
    check(
        assert_type(
            s.shift(periods, fill_value=0), pd.DataFrame
        ),  # zuban: ignore[assert-type]
        pd.DataFrame,
    )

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
    check(assert_type(s.shift(1, fill_value=ts), pd.Series), pd.Series, pd.Timestamp)
    check(
        assert_type(
            s.shift(1, fill_value=np.datetime64("2020-01-02")), pd.Series
        ),  # zuban: ignore[assert-type]
        pd.Series,
        pd.Timestamp,
    )
    check(assert_type(s.shift(1, fill_value=pd.NA), pd.Series), pd.Series)
    check(assert_type(s.shift(1, fill_value=pd.NaT), pd.Series), pd.Series)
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
    check(assert_type(s.shift(1, fill_value=td), pd.Series), pd.Series, pd.Timedelta)
    check(
        assert_type(
            s.shift(1, fill_value=np.timedelta64(1, "D")), pd.Series
        ),  # zuban: ignore[assert-type]
        pd.Series,
        pd.Timedelta,
    )
    check(assert_type(s.shift(1, fill_value=pd.NA), pd.Series), pd.Series)
    check(assert_type(s.shift(1, fill_value=pd.NaT), pd.Series), pd.Series)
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
    check(assert_type(s.shift(1, fill_value=per), pd.Series), pd.Series, pd.Period)
    check(assert_type(s.shift(1, fill_value=pd.NA), pd.Series), pd.Series)
    check(assert_type(s.shift(1, fill_value=pd.NaT), pd.Series), pd.Series)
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
    check(
        assert_type(s_date.shift(1, fill_value=datetime.date(2020, 1, 2)), pd.Series),
        pd.Series,
        datetime.date,
    )
    check(
        assert_type(s_time.shift(1, fill_value=datetime.time(1)), pd.Series),
        pd.Series,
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
    check(assert_type(s_datetime.shift(1, fill_value=0), pd.Series), pd.Series, int)
    check(assert_type(s_timedelta.shift(1, fill_value=0), pd.Series), pd.Series, int)
    check(
        assert_type(s_datetime.shift([1, 2], fill_value=0), pd.DataFrame), pd.DataFrame
    )


def test_types_shift_mixed_temporal() -> None:
    """Test missing fills of a Series that mixes datetime-like types."""
    s = pd.Series([pd.Timestamp("2020"), pd.Period("2020", "D")], dtype=object)
    check(assert_type(s.shift(1, fill_value=pd.NaT), pd.Series), pd.Series)
    check(assert_type(s.shift(1, fill_value=pd.NA), pd.Series), pd.Series)
    check(assert_type(s.shift([1, 2], fill_value=pd.NaT), pd.DataFrame), pd.DataFrame)
    check(assert_type(s.shift([1, 2], fill_value=pd.NA), pd.DataFrame), pd.DataFrame)


def test_types_shift_any() -> None:
    """Test fill_value of pd.Series[Any].shift."""
    s_any = pd.DataFrame({"a": [1, 2, 3]})["a"]
    check(assert_type(s_any.shift(1, fill_value=0), pd.Series), pd.Series, np.integer)
    check(assert_type(s_any.shift([1, 2], fill_value=0), pd.DataFrame), pd.DataFrame)
