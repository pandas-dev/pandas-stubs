from typing import assert_type

import numpy as np
import pandas as pd

from tests import (
    check,
    pytest_warns_dt_alias_pandas4,
)
from tests._typing import (
    np_1darray_int64,
)

from pandas.tseries.offsets import BaseOffset


def test_accessors() -> None:
    # GH 395

    i0 = pd.period_range(start="2022-06-01", periods=10)
    check(assert_type(i0, pd.PeriodIndex), pd.PeriodIndex, pd.Period)

    check(assert_type(i0.year, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.month, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.day, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.hour, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.minute, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.second, "pd.Index[int]"), pd.Index, np.integer)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.dayofweek, "pd.Index[int]"), pd.Index, np.integer)

    check(assert_type(i0.day_of_week, "pd.Index[int]"), pd.Index, np.integer)
    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.weekday, "pd.Index[int]"), pd.Index, np.integer)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.dayofyear, "pd.Index[int]"), pd.Index, np.integer)

    check(assert_type(i0.day_of_year, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.quarter, "pd.Index[int]"), pd.Index, np.integer)

    with pytest_warns_dt_alias_pandas4():
        check(assert_type(i0.daysinmonth, "pd.Index[int]"), pd.Index, np.integer)

    check(assert_type(i0.days_in_month, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.freq, BaseOffset | None), BaseOffset)
    check(assert_type(i0.asi8, np_1darray_int64), np_1darray_int64, np.int64)
    check(assert_type(i0.strftime("%Y"), pd.Index), pd.Index, str)
    check(assert_type(i0.asfreq("D"), pd.PeriodIndex), pd.PeriodIndex, pd.Period)
    check(assert_type(i0.end_time, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(assert_type(i0.start_time, pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp)
    check(
        assert_type(i0.to_timestamp(), pd.DatetimeIndex), pd.DatetimeIndex, pd.Timestamp
    )
    check(assert_type(i0.freqstr, str), str)
