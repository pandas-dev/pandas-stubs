from __future__ import annotations

from collections.abc import (
    Callable,
    Hashable,
    Iterator,
)
from typing import (
    TYPE_CHECKING,
    Any,
    assert_type,
)
from typing import Literal  # noqa: F401

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.api.typing.aliases import Scalar
from pandas.core.groupby.generic import (
    AggScalar,
    DataFrameGroupBy,
    NamedAgg,
)

from pandas.errors import Pandas4Warning

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
    pytest_warns_bounded,
)

if TYPE_CHECKING:
    from pandas._typing import S1


def test_types_groupby_as_index() -> None:
    """Test type of groupby.size method depending on `as_index`."""
    df = pd.DataFrame({"a": [1, 2, 3]})
    check(
        assert_type(
            df.groupby("a", as_index=False).size(),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check_series(
        assert_type(
            df.groupby("a", as_index=True).size(),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            df.groupby("a").size(),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )


def test_types_groupby_as_index_list() -> None:
    """Test type of groupby.size method depending on list of grouper GH1045."""
    df = pd.DataFrame({"a": [1, 1, 2], "b": [2, 3, 2]})
    check(
        assert_type(
            df.groupby(["a", "b"], as_index=False).size(),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check_series(
        assert_type(
            df.groupby(["a", "b"], as_index=True).size(),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(
            df.groupby(["a", "b"]).size(),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )


def test_types_groupby_as_index_value_counts() -> None:
    """Test type of groupby.value_counts method depending on `as_index`."""
    df = pd.DataFrame({"a": [1, 2, 3]})
    check(
        assert_type(
            df.groupby("a", as_index=False).value_counts(),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check_series(
        assert_type(
            df.groupby("a", as_index=True).value_counts(),
            "pd.Series[int, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )


def test_types_groupby_size() -> None:
    """Test for GH886."""
    data = [
        {"date": "2023-12-01", "val": 12},
        {"date": "2023-12-02", "val": 2},
        {"date": "2023-12-03", "val": 1},
        {"date": "2023-12-03", "val": 10},
    ]

    df = pd.DataFrame(data)
    groupby = df.groupby("date")
    size = groupby.size()
    frame = size.to_frame()
    check(assert_type(frame.reset_index(), pd.DataFrame), pd.DataFrame)


def test_types_groupby() -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5], "col3": [0, 1, 0]})
    df.index.name = "ind"
    check(
        assert_type(df.groupby(by="col1"), "DataFrameGroupBy[Scalar, Literal[True]]"),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby(level="ind"),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby(by="col1", sort=False, as_index=True),
            "DataFrameGroupBy[Scalar, Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby(by=["col1", "col2"]),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    # GH 284
    check(
        assert_type(
            df.groupby(df["col1"] > 2), "DataFrameGroupBy[bool, Literal[True]]"
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby([df["col1"] > 2, df["col2"] % 2 == 1]),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby(lambda x: x),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby([lambda x: x % 2, lambda x: x % 3]),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby(np.array([1, 0, 1])),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby([np.array([1, 0, 0]), np.array([0, 0, 1])]),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby({1: 1, 2: 2, 3: 3}),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby([{1: 1, 2: 1, 3: 2}, {1: 1, 2: 2, 3: 2}]),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(df.groupby(df.index), "DataFrameGroupBy[Any, Literal[True]]"),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby([pd.Index([1, 0, 0]), pd.Index([0, 0, 1])]),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby(pd.Grouper(level=0)),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )
    check(
        assert_type(
            df.groupby([pd.Grouper(level=0), pd.Grouper(key="col1")]),
            "DataFrameGroupBy[tuple[Hashable, ...], Literal[True]]",
        ),
        DataFrameGroupBy,
    )

    check(assert_type(df.groupby(by="col1").agg("sum"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.groupby(level="ind").aggregate("sum"), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.groupby(by="col1", sort=False, as_index=True).transform(
                lambda x: x.max()
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.groupby(by=["col1", "col2"]).count(), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(
            df.groupby(by=["col1", "col2"]).filter(lambda x: x["col1"] > 0),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.groupby(by=["col1", "col2"]).nunique(), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.groupby("col1").transform("sum"), pd.DataFrame), pd.DataFrame)
    s1 = df.set_index("col1")["col2"]
    check_series(assert_type(s1, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType)
    check_series(
        assert_type(s1.groupby("col1").transform("sum"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )


def test_types_groupby_methods() -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5], "col3": [0, 1, 0]})
    check(assert_type(df.groupby("col1").sum(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.groupby("col1").prod(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.groupby("col1").sample(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.groupby("col1").count(), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(
            df.groupby("col1").value_counts(normalize=False), "pd.Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(
            df.groupby("col1").value_counts(subset=None, normalize=True),
            "pd.Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        float,
    )
    check(assert_type(df.groupby("col1").idxmax(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.groupby("col1").idxmin(), pd.DataFrame), pd.DataFrame)


def test_types_groupby_agg() -> None:
    df = pd.DataFrame(
        data={"col1": [1, 1, 2], "col2": [3, 4, 5], "col3": [0, 1, 0], 0: [-1, -1, -1]}
    )
    check(assert_type(df.groupby("col1").agg("min"), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(df.groupby("col1").agg(["min", "max"]), pd.DataFrame), pd.DataFrame
    )
    check(
        assert_type(
            df.groupby("col1").agg({"col2": "min", "col3": "max", 0: "sum"}),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    agg_dict1 = {"col2": "min", "col3": "max", 0: "sum"}
    check(assert_type(df.groupby("col1").agg(agg_dict1), pd.DataFrame), pd.DataFrame)

    def wrapped_min(x: pd.Series[S1]) -> S1:
        return x.min()

    check_series(
        assert_type(df.groupby("col1")["col3"].agg(min), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(
        assert_type(df.groupby("col1")["col3"].agg([min, max]), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.groupby("col1")["col3"].agg(lo="min", hi="max"), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.groupby("col1").agg(min), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.groupby("col1").agg([min, max]), pd.DataFrame), pd.DataFrame)
    agg_dict2 = {"col2": min, "col3": max, 0: min}
    check(assert_type(df.groupby("col1").agg(agg_dict2), pd.DataFrame), pd.DataFrame)

    check(
        assert_type(
            df.groupby("col1").agg(
                {
                    "col2": min,
                    "col3": "max",
                    0: wrapped_min,
                }
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df.groupby("col1").agg({"col2": "sum"}), pd.DataFrame), pd.DataFrame
    )
    check(assert_type(df.groupby("col1").agg({0: "sum"}), pd.DataFrame), pd.DataFrame)

    # A stored mixed dict needs an explicit annotation; the inline dict above
    # does not.
    agg_dict3: dict[str | int, str | Callable[..., Any]] = {
        "col2": min,
        "col3": "max",
        0: wrapped_min,
    }
    check(assert_type(df.groupby("col1").agg(agg_dict3), pd.DataFrame), pd.DataFrame)
    agg_dict4 = {"col2": "sum"}
    check(assert_type(df.groupby("col1").agg(agg_dict4), pd.DataFrame), pd.DataFrame)
    agg_dict5 = {0: "sum"}
    check(assert_type(df.groupby("col1").agg(agg_dict5), pd.DataFrame), pd.DataFrame)

    # GroupBy.aggregate resolves a string `func` via getattr, so the set of
    # valid strings is open-ended, unlike GroupBy.transform which validates
    # against a closed list (see TransformReductionListType below).
    check(assert_type(df.groupby("col1").agg("describe"), pd.DataFrame), pd.DataFrame)

    named_agg = pd.NamedAgg(column="col2", aggfunc="max")
    check(
        assert_type(df.groupby("col1").agg(new_col=named_agg), pd.DataFrame),
        pd.DataFrame,
    )
    # GH#187
    cols: list[str] = ["col1", "col2"]
    check(assert_type(df.groupby(by=cols).sum(), pd.DataFrame), pd.DataFrame)

    cols_opt: list[str | None] = ["col1", "col2"]
    check(assert_type(df.groupby(by=cols_opt).sum(), pd.DataFrame), pd.DataFrame)

    cols_mixed: list[str | int] = ["col1", 0]
    check(assert_type(df.groupby(by=cols_mixed).sum(), pd.DataFrame), pd.DataFrame)
    # GH 736
    check_series(
        assert_type(
            df.groupby(by="col1").aggregate("size"), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(df.groupby(by="col1").agg("size"), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )


# This was added in 1.1.0 https://pandas.pydata.org/docs/whatsnew/v1.1.0.html
def test_types_group_by_with_dropna_keyword() -> None:
    df = pd.DataFrame(
        data={"col1": [1, 1, 2, 1], "col2": [2, None, 1, 2], "col3": [3, 4, 3, 2]}
    )
    check(
        assert_type(df.groupby(by="col2", dropna=True).sum(), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(df.groupby(by="col2", dropna=False).sum(), pd.DataFrame),
        pd.DataFrame,
    )
    check(assert_type(df.groupby(by="col2").sum(), pd.DataFrame), pd.DataFrame)


def test_types_groupby_any() -> None:
    df = pd.DataFrame(
        data={
            "col1": [1, 1, 2],
            "col2": [True, False, False],
            "col3": [False, False, False],
        }
    )
    check(assert_type(df.groupby("col1").any(), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.groupby("col1").all(), pd.DataFrame), pd.DataFrame)
    check_series(
        assert_type(df.groupby("col1")["col2"].any(), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(df.groupby("col1")["col2"].any(), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )


def test_types_groupby_iter() -> None:
    df = pd.DataFrame(data={"col1": [1, 1, 2], "col2": [3, 4, 5]})
    series_groupby = pd.Series([True, True, False], dtype=bool)
    first_group = next(iter(df.groupby(series_groupby)))
    check(
        assert_type(first_group[0], bool),
        bool,
    )
    check(
        assert_type(first_group[1], pd.DataFrame),
        pd.DataFrame,
    )


def test_types_groupby_level() -> None:
    # GH 836
    data = {
        "col1": [0, 0, 0],
        "col2": [0, 1, 0],
        "col3": [1, 2, 3],
        "col4": [1, 2, 3],
    }
    df = pd.DataFrame(data=data).set_index(["col1", "col2", "col3"])
    check(
        assert_type(df.groupby(level=["col1", "col2"]).sum(), pd.DataFrame),
        pd.DataFrame,
    )


def test_groupby_series_methods() -> None:
    df = pd.DataFrame({"x": [1, 2, 2, 3, 3], "y": [10, 20, 30, 40, 50]})
    gb = df.groupby("x")["y"]
    check(assert_type(gb.describe(), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.describe([0.25, 0.5, 0.75]), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.describe(percentiles=[0.5]), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.count().loc[2], int), np.integer)
    check_series(
        assert_type(gb.pct_change(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(gb.bfill(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.cummax(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.cummin(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.cumprod(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.cumsum(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.ffill(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.first(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.head(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.last(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.max(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.mean(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(gb.median(), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(gb.min(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.nlargest(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.nsmallest(), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(gb.nth(0), "pd.DataFrame | pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    with pytest_warns_bounded(
        Pandas4Warning, "GroupBy.nth", lower="3.1.0", upper="4.0.0"
    ):
        check_series(
            assert_type(gb.nth[0, 1, 2], "pd.DataFrame | pd.Series[Any, DtypeObj]"),
            np.dtypes.Int64DType,
        )
    check_series(
        assert_type(gb.nth((0, 1, 2)), "pd.DataFrame | pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        gb.pct_change(limit=3)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        gb.pct_change(fill_method=None)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_groupby_index() -> None:
    # GH 42
    df = pd.DataFrame(
        data={"col1": [1, 1, 2], "col2": [3, 4, 5], "col3": [0, 1, 0]}
    ).set_index("col1")
    check(assert_type(df.groupby(df.index).min(), pd.DataFrame), pd.DataFrame)


def test_groupby_result() -> None:
    # GH 142
    df = pd.DataFrame({"a": [0, 1, 2], "b": [4, 5, 6], "c": [7, 8, 9]})
    iterator = df.groupby(["a", "b"]).__iter__()
    check(
        assert_type(iterator, Iterator[tuple[tuple[Hashable, ...], pd.DataFrame]]),
        Iterator,
    )
    index, value = next(iterator)
    check(
        assert_type((index, value), tuple[tuple[Hashable, ...], pd.DataFrame]),
        tuple,
    )

    check(assert_type(index, tuple[Hashable, ...]), tuple, int)

    check(assert_type(value, pd.DataFrame), pd.DataFrame)

    iterator2 = df.groupby("a").__iter__()
    check(
        assert_type(iterator2, Iterator[tuple[Scalar, pd.DataFrame]]),
        Iterator,
    )
    index2, value2 = next(iterator2)
    check(
        assert_type((index2, value2), tuple[Scalar, pd.DataFrame]),
        tuple,
    )

    check(assert_type(index2, Scalar), int)
    check(assert_type(value2, pd.DataFrame), pd.DataFrame)

    # GH 674
    # grouping by pd.MultiIndex should always resolve to a tuple as well
    multi_index = pd.MultiIndex.from_frame(df[["a", "b"]])
    iterator3 = df.groupby(multi_index).__iter__()
    check(
        assert_type(iterator3, Iterator[tuple[tuple[Hashable, ...], pd.DataFrame]]),
        Iterator,
    )
    index3, value3 = next(iterator3)
    check(
        assert_type((index3, value3), tuple[tuple[Hashable, ...], pd.DataFrame]),
        tuple,
    )

    check(assert_type(index3, tuple[Hashable, ...]), tuple, int)
    check(assert_type(value3, pd.DataFrame), pd.DataFrame)

    # Want to make sure these cases are differentiated
    for (_k1, _k2), _g in df.groupby(["a", "b"]):
        pass

    for _kk, _g in df.groupby("a"):
        pass

    for (_k1, _k2), _g in df.groupby(multi_index):
        pass


def test_groupby_result_for_scalar_indexes() -> None:
    # GH 674
    dates = pd.date_range("2020-01-01", "2020-12-31")
    df = pd.DataFrame({"date": dates, "days": 1})
    period_index = pd.PeriodIndex(df.date, freq="M")
    iterator = df.groupby(period_index).__iter__()
    check(
        assert_type(iterator, Iterator[tuple[pd.Period, pd.DataFrame]]),
        Iterator,
    )
    index, value = next(iterator)
    check(
        assert_type((index, value), tuple[pd.Period, pd.DataFrame]),
        tuple,
    )

    check(assert_type(index, pd.Period), pd.Period)
    check(assert_type(value, pd.DataFrame), pd.DataFrame)

    dt_index = pd.DatetimeIndex(dates)
    iterator2 = df.groupby(dt_index).__iter__()
    check(
        assert_type(iterator2, Iterator[tuple[pd.Timestamp, pd.DataFrame]]),
        Iterator,
    )
    index2, value2 = next(iterator2)
    check(
        assert_type((index2, value2), tuple[pd.Timestamp, pd.DataFrame]),
        tuple,
    )

    check(assert_type(index2, pd.Timestamp), pd.Timestamp)
    check(assert_type(value2, pd.DataFrame), pd.DataFrame)

    tdelta_index = pd.TimedeltaIndex(dates - pd.Timestamp("2020-01-01"))
    iterator3 = df.groupby(tdelta_index).__iter__()
    check(
        assert_type(iterator3, Iterator[tuple[pd.Timedelta, pd.DataFrame]]),
        Iterator,
    )
    index3, value3 = next(iterator3)
    check(
        assert_type((index3, value3), tuple[pd.Timedelta, pd.DataFrame]),
        tuple,
    )

    check(assert_type(index3, pd.Timedelta), pd.Timedelta)
    check(assert_type(value3, pd.DataFrame), pd.DataFrame)

    intervals: list[pd.Interval[pd.Timestamp]] = [
        pd.Interval(date, date + pd.DateOffset(days=1), closed="left") for date in dates
    ]
    interval_index = pd.IntervalIndex(intervals)
    check(
        assert_type(interval_index, "pd.IntervalIndex[pd.Interval[pd.Timestamp]]"),
        pd.IntervalIndex,
    )
    iterator4 = df.groupby(interval_index).__iter__()
    check(
        assert_type(
            iterator4, Iterator[tuple["pd.Interval[pd.Timestamp]", pd.DataFrame]]
        ),
        Iterator,
    )
    index4, value4 = next(iterator4)
    check(
        assert_type((index4, value4), tuple["pd.Interval[pd.Timestamp]", pd.DataFrame]),
        tuple,
    )

    check(assert_type(index4, "pd.Interval[pd.Timestamp]"), pd.Interval)
    check(assert_type(value4, pd.DataFrame), pd.DataFrame)

    for _p, _g in df.groupby(period_index):
        pass

    for _dt, _g in df.groupby(dt_index):
        pass

    for _tdelta, _g in df.groupby(tdelta_index):
        pass

    for _interval, _g in df.groupby(interval_index):
        pass


def test_groupby_result_for_ambiguous_indexes() -> None:
    # GH 674
    df = pd.DataFrame({"a": [0, 1, 2], "b": [4, 5, 6], "c": [7, 8, 9]})
    # this will use pd.Index which is ambiguous
    iterator = df.groupby(df.index).__iter__()
    check(
        assert_type(iterator, Iterator[tuple[Any, pd.DataFrame]]),
        Iterator,
    )
    index, value = next(iterator)
    check(
        assert_type((index, value), tuple[Any, pd.DataFrame]),
        tuple,
    )

    check(assert_type(index, Any), int)
    check(assert_type(value, pd.DataFrame), pd.DataFrame)

    # categorical indexes are also ambiguous
    categorical_index = pd.CategoricalIndex(df.a)
    iterator2 = df.groupby(categorical_index).__iter__()
    check(assert_type(iterator2, Iterator[tuple[Any, pd.DataFrame]]), Iterator)
    index2, value2 = next(iterator2)
    check(
        assert_type((index2, value2), tuple[Any, pd.DataFrame]),
        tuple,
    )

    check(assert_type(index2, Any), int)
    check(assert_type(value2, pd.DataFrame), pd.DataFrame)


def test_groupby_apply() -> None:
    # GH 167
    df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
    df_gb = df.groupby("col1")

    def sum_mean(x: pd.DataFrame) -> float:
        # TODO: remove ty ignore astral-sh/ty#4360 astral-sh/ty#4135
        return x.sum().mean()  # ty: ignore[unsound-return]

    check_series(
        assert_type(df_gb.apply(sum_mean), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            df_gb.apply(sum_mean, include_groups=False), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )

    # TODO: revert to the original once astral-sh/ty#4135 are fixed
    lfunc: Callable[[pd.DataFrame], float] = lambda _: 1.0  # x: x.sum().mean()
    check_series(
        assert_type(df_gb.apply(lfunc), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            df_gb.apply(lambda _: 1, include_groups=False), "pd.Series[Any, DtypeObj]"
        ),
        np.dtypes.Int64DType,
    )

    def sum_to_list(x: pd.DataFrame) -> list[Any]:
        return x.sum().tolist()

    check_series(
        assert_type(df_gb.apply(sum_to_list), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )

    def to_range(x: pd.DataFrame) -> range:
        return range(len(x))

    check_series(
        assert_type(df_gb.apply(to_range), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )

    def sum_to_series(x: pd.DataFrame) -> pd.Series:
        return x.sum()

    check(
        assert_type(
            df_gb.apply(sum_to_series), "pd.Series[Any, DtypeObj] | pd.DataFrame"
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df_gb.apply(sum_to_series, include_groups=False),
            "pd.Series[Any, DtypeObj] | pd.DataFrame",
        ),
        pd.DataFrame,
    )

    def same_len(x: pd.DataFrame) -> pd.Series:
        return x["col2"]

    check_series(
        assert_type(df_gb.apply(same_len), "pd.Series[Any, DtypeObj] | pd.DataFrame"),
        np.dtypes.Int64DType,
    )

    def sample_to_df(x: pd.DataFrame) -> pd.DataFrame:
        return x.sample()

    check(
        assert_type(
            df.groupby("col1", group_keys=False).apply(sample_to_df), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.groupby("col1").apply(sample_to_df, include_groups=False), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(df_gb.apply("sum", include_groups=False), pd.DataFrame),
        pd.DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        df_gb.apply(sample_to_df, include_groups=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_series_groupby_and_value_counts() -> None:
    df = pd.DataFrame(
        {
            "Animal": ["Falcon", "Falcon", "Parrot", "Parrot"],
            "Max Speed": [380, 370, 24, 26],
        }
    )
    c1 = df.groupby("Animal")["Max Speed"].value_counts()
    c2 = df.groupby("Animal")["Max Speed"].value_counts(normalize=True)
    check_series(
        assert_type(c1, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.integer
    )
    check_series(
        assert_type(c2, "pd.Series[float, DtypeObj]"), np.dtypes.Float64DType, float
    )


def test_groupby_and_transform() -> None:
    df = pd.DataFrame(
        {
            "A": ["foo", "bar", "foo", "bar", "foo", "bar"],
            "B": ["one", "one", "two", "three", "two", "two"],
            "C": [1, 5, 5, 2, 5, 5],
            "D": [2.0, 5.0, 8.0, 1.0, 2.0, 9.0],
        }
    )
    ser = pd.Series(
        [390.0, 350.0, 30.0, 20.0],
        index=["Falcon", "Falcon", "Parrot", "Parrot"],
        name="Max Speed",
    )
    grouped = df.groupby("A")[["C", "D"]]
    grouped1 = ser.groupby(ser > 100)
    c1 = grouped.transform("sum")
    # TODO: remove this ignore once the upstream fix is released.
    # https://github.com/facebook/pyrefly/commit/bb73a2ddef96d31b1bd7d8351691c1f243e2feba
    c2 = grouped.transform(
        lambda x: (x - x.mean()) / x.std()  # pyrefly: ignore[unknown-attribute-access]
    )
    c3 = grouped1.transform("cumsum")
    c4 = grouped1.transform(lambda x: x.max() - x.min())
    check(assert_type(c1, pd.DataFrame), pd.DataFrame)
    check(assert_type(c2, pd.DataFrame), pd.DataFrame)
    check_series(assert_type(c3, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType)
    check_series(assert_type(c4, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType)

    df2 = pd.DataFrame({"col": list("aab"), "val": range(3), "other": range(3)})
    grouped2 = df2.groupby("col")
    check(assert_type(grouped2.transform(["sum", "min"]), pd.DataFrame), pd.DataFrame)
    check(
        assert_type(grouped2.transform({"val": "sum", "other": "min"}), pd.DataFrame),
        pd.DataFrame,
    )
    check(
        assert_type(
            grouped2.transform({"val_sum": pd.NamedFunc("val", "sum")}), pd.DataFrame
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            grouped2.transform(
                val_sum=pd.NamedFunc("val", "sum"),
                other_min=pd.NamedFunc("other", "min"),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        # dict of lists raises NotImplementedError
        grouped2.transform({"val": ["sum", "min"]})  # type: ignore[dict-item] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_getattr_and_dataframe_groupby() -> None:
    df = pd.DataFrame(
        data={"col1": [1, 1, 2], "col2": [3, 4, 5], "col3": [0, 1, 0], 0: [-1, -1, -1]}
    )
    check_series(
        assert_type(df.groupby("col1").col3.agg(min), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(
        assert_type(df.groupby("col1").col3.agg([min, max]), pd.DataFrame), pd.DataFrame
    )


def test_named_arg_args() -> None:
    """Test support for args and kwargs in NamedAgg."""

    def n_between(ser: pd.Series, low: Scalar, high: Scalar, **kwargs: Any) -> Scalar:
        return ser.between(low, high, **kwargs).sum()

    df = pd.DataFrame({"A": [0, 0, 1, 1], "B": [-1, 0, 1, 2]})
    named_agg = pd.NamedAgg("B", n_between, 0, 1)
    check(assert_type(named_agg, NamedAgg), NamedAgg)
    check(
        assert_type(
            df.groupby("A").agg(count_between=named_agg),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.groupby("A").agg(
                count_between_kw=pd.NamedAgg("B", n_between, 0, 1, inclusive="both")
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.groupby("A").agg(
                count_between_mix=pd.NamedAgg("B", n_between, 0, 1, inclusive="neither")
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )
    check(
        assert_type(
            df.groupby("A").agg(
                n_between01=pd.NamedAgg("B", n_between, 0, 1),
                n_between13=pd.NamedAgg("B", n_between, 1, 3),
                n_between02=pd.NamedAgg("B", n_between, 0, 2),
            ),
            pd.DataFrame,
        ),
        pd.DataFrame,
    )

    check(assert_type(named_agg.column, Hashable), Hashable)
    check(assert_type(named_agg.aggfunc, AggScalar), type(n_between))
    check(assert_type(pd.NamedFunc("B", "sum"), NamedAgg), NamedAgg)


def test_groupby_skipna_dataframe() -> None:
    """Test skipna parameter for DataFrameGroupBy aggregation methods."""
    df = pd.DataFrame(
        data={"col1": [1, 1, 2], "col2": [3.0, 4.0, 5.0], "col3": [0.0, 1.0, 0.0]}
    )
    gb = df.groupby("col1")
    check(assert_type(gb.sum(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.sum(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.mean(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.mean(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.mean(False, False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.mean(False, True, "cython", None), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.median(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.median(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.prod(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.prod(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.min(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.min(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.max(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.max(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.std(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.std(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.var(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.var(skipna=False), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.sem(skipna=True), pd.DataFrame), pd.DataFrame)
    check(assert_type(gb.sem(skipna=False), pd.DataFrame), pd.DataFrame)


def test_groupby_skipna_series() -> None:
    """Test skipna parameter for SeriesGroupBy aggregation methods."""
    df = pd.DataFrame({"x": [1, 2, 2, 3, 3], "y": [10.0, 20.0, 30.0, 40.0, 50.0]})
    gb = df.groupby("x")["y"]
    check_series(
        assert_type(gb.sum(skipna=True), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.sum(skipna=False), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.mean(skipna=True), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.mean(skipna=False), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.mean(False, False), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.median(skipna=True), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.median(skipna=False), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.prod(skipna=True), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.prod(skipna=False), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.min(skipna=True), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.min(skipna=False), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.max(skipna=True), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.max(skipna=False), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(gb.std(skipna=True), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(gb.std(skipna=False), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(gb.var(skipna=True), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(gb.var(skipna=False), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(gb.sem(skipna=True), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(gb.sem(skipna=False), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
