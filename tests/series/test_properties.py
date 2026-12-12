from typing import (
    TYPE_CHECKING,
    assert_type,
)
from typing import Any  # noqa: F401

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import TimeUnit
from pandas.core.indexes.accessors import (
    CombinedDatetimelikeProperties,
    DatetimeProperties,
    PeriodProperties,
    TimedeltaProperties,
)

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)

if TYPE_CHECKING:
    from pandas.core.indexes.accessors import TimestampProperties  # noqa: F401


def test_property_dt() -> None:
    """Test the Series.dt property"""
    check(
        assert_type(pd.Series([pd.Timestamp(2025, 9, 28)]).dt, "TimestampProperties"),
        DatetimeProperties,
    )
    check(
        assert_type(pd.Series([pd.Timedelta(1, "s")]).dt, TimedeltaProperties),
        TimedeltaProperties,
    )
    check(
        assert_type(
            pd.period_range(start="2022-06-01", periods=10).to_series().dt,
            "PeriodProperties[Any]",
        ),
        PeriodProperties,
    )

    df = pd.DataFrame({"ts": [pd.Timestamp(2025, 12, 6)], "td": [pd.Timedelta(1, "s")]})
    # TODO: pandas-dev/pandas-stubs#1987: fix Series[Any].dt accessor inference
    # and remove both assert-type and unknown-attribute-access suppressions.
    check(
        assert_type(df["ts"].dt, CombinedDatetimelikeProperties),  # type: ignore[assert-type] # pyrefly: ignore[assert-type,unknown-attribute-access] # ty: ignore[type-assertion-failure]
        DatetimeProperties,
    )
    check(
        assert_type(df["td"].dt, CombinedDatetimelikeProperties),  # type: ignore[assert-type] # pyrefly: ignore[assert-type,unknown-attribute-access] # ty: ignore[type-assertion-failure]
        TimedeltaProperties,
    )

    check(
        assert_type(df["ts"].dt.year, "pd.Series[int]"),  # type: ignore[assert-type] # pyrefly: ignore[assert-type,unknown-attribute-access] # ty: ignore[type-assertion-failure]
        pd.Series,
        np.integer,
    )
    check(
        assert_type(df["td"].dt.total_seconds(), "pd.Series[float]"),  # type: ignore[assert-type] # pyrefly: ignore[assert-type,unknown-attribute-access] # ty: ignore[type-assertion-failure]
        pd.Series,
        np.floating,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = pd.Series([1]).dt  # type: ignore[arg-type] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-attribute-access]
        _1 = pd.Series(["2025-01-01"]).dt  # type: ignore[arg-type] # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType,reportUnknownVariableType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-attribute-access]


def test_series_dt_accessors() -> None:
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
