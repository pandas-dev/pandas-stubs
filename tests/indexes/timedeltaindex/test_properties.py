import datetime as dt
from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import TimeUnit

from tests import check
from tests._typing import (
    np_1darray_int64,
    np_1darray_object,
)


def test_accessors() -> None:
    # GH 292
    i0 = pd.date_range("1/1/2021", "1/5/2021") - pd.Timestamp("1/3/2019")
    check(assert_type(i0, pd.TimedeltaIndex), pd.TimedeltaIndex)
    check(assert_type(i0.days, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.seconds, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.microseconds, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.nanoseconds, "pd.Index[int]"), pd.Index, np.integer)
    check(assert_type(i0.components, pd.DataFrame), pd.DataFrame)
    check(
        assert_type(i0.to_pytimedelta(), np_1darray_object),
        np_1darray_object,
        dt.timedelta,
    )
    check(assert_type(i0.total_seconds(), "pd.Index[float]"), pd.Index, float)
    check(
        assert_type(i0.round("D"), pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta
    )
    check(
        assert_type(i0.floor("D"), pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta
    )
    check(assert_type(i0.ceil("D"), pd.TimedeltaIndex), pd.TimedeltaIndex, pd.Timedelta)
    check(
        assert_type(i0.round(dt.timedelta(days=1)), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
        pd.Timedelta,
    )
    check(
        assert_type(i0.floor(dt.timedelta(days=1)), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
        pd.Timedelta,
    )
    check(
        assert_type(i0.ceil(dt.timedelta(days=1)), pd.TimedeltaIndex),
        pd.TimedeltaIndex,
        pd.Timedelta,
    )
    check(assert_type(i0.unit, TimeUnit), str)
    check(assert_type(i0.as_unit("s"), pd.TimedeltaIndex), pd.TimedeltaIndex)
    check(assert_type(i0.as_unit("ms"), pd.TimedeltaIndex), pd.TimedeltaIndex)
    check(assert_type(i0.as_unit("us"), pd.TimedeltaIndex), pd.TimedeltaIndex)
    check(assert_type(i0.as_unit("ns"), pd.TimedeltaIndex), pd.TimedeltaIndex)
    check(assert_type(i0.asi8, np_1darray_int64), np_1darray_int64, np.int64)
    check(assert_type(i0.mean(), pd.Timedelta), pd.Timedelta)
    check(assert_type(i0.mean(skipna=False), pd.Timedelta), pd.Timedelta)
