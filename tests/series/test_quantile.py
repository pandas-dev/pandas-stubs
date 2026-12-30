from typing import assert_type

import numpy as np
import pandas as pd

from tests import check


def test_quantile_timestamp() -> None:
    s = pd.Series(pd.date_range("2020-01-01", periods=3))

    check(assert_type(s.quantile(), pd.Timestamp), pd.Timestamp)
    check(assert_type(s.quantile(0.25), pd.Timestamp), pd.Timestamp)
    check(assert_type(s.quantile(0.25, "lower"), pd.Timestamp), pd.Timestamp)
    check(
        assert_type(s.quantile([0.25, 0.5]), "pd.Series[pd.Timestamp]"),
        pd.Series,
        pd.Timestamp,
    )
    check(
        assert_type(
            s.quantile(np.array([0.25, 0.5]), interpolation="nearest"),
            "pd.Series[pd.Timestamp]",
        ),
        pd.Series,
        pd.Timestamp,
    )


def test_quantile_timedelta() -> None:
    s = pd.Series(pd.timedelta_range("1 day", periods=3))

    check(assert_type(s.quantile(), pd.Timedelta), pd.Timedelta)
    check(assert_type(s.quantile(0.25), pd.Timedelta), pd.Timedelta)
    check(assert_type(s.quantile(0.25, "lower"), pd.Timedelta), pd.Timedelta)
    check(
        assert_type(s.quantile([0.25, 0.5]), "pd.Series[pd.Timedelta]"),
        pd.Series,
        pd.Timedelta,
    )
    check(
        assert_type(
            s.quantile(np.array([0.25, 0.5]), interpolation="nearest"),
            "pd.Series[pd.Timedelta]",
        ),
        pd.Series,
        pd.Timedelta,
    )


def test_quantile_period() -> None:
    s = pd.Series(pd.period_range("2020-01-01", periods=3, freq="D"))

    check(assert_type(s.quantile(), pd.Period), pd.Period)
    check(assert_type(s.quantile(0.25), pd.Period), pd.Period)
    check(assert_type(s.quantile(0.25, "lower"), pd.Period), pd.Period)
    check(
        assert_type(s.quantile([0.25, 0.5]), "pd.Series[pd.Period]"),
        pd.Series,
        pd.Period,
    )
    check(
        assert_type(
            s.quantile(np.array([0.25, 0.5]), interpolation="nearest"),
            "pd.Series[pd.Period]",
        ),
        pd.Series,
        pd.Period,
    )
