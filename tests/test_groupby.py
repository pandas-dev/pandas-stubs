from __future__ import annotations

from collections.abc import (
    Callable,
    Hashable,
    Iterator,
)
import datetime as dt
from typing import (
    TYPE_CHECKING,
    Literal,
    Never,
    assert_type,
    cast,
)
from typing import Any  # noqa: F401

import numpy as np
from pandas import (
    DataFrame,
    Index,
    Series,
    Timedelta,
    date_range,
)
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.core.groupby.generic import (
    DataFrameGroupBy,
    SeriesGroupBy,
)
from pandas.core.resample import (
    DatetimeIndexResamplerGroupBy,
    Resampler,
)
from pandas.core.window import (
    ExpandingGroupBy,
    ExponentialMovingWindowGroupBy,
    RollingGroupBy,
)

from pandas.errors import Pandas4Warning

from tests import (
    PD_LT_32,
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
    pytest_warns_bounded,
)
from tests._typing import np_1darray_int64

if TYPE_CHECKING:
    from pandas.core.groupby.groupby import ResamplerGroupBy  # noqa: F401

DR = date_range("1999-1-1", periods=365, freq="D")
DF_ = DataFrame(np.random.standard_normal((365, 1)), index=DR)
BY = Series(np.random.choice([1, 2], 365), index=DR)
S = DF_.iloc[:, 0]
DF = DataFrame({"col1": S, "col2": S, "col3": BY})
GB_DF = DF.groupby("col3")
# GB_DF.col1 infers as SeriesGroupBy[Any, Scalar]; the cast recovers the precise
# SeriesGroupBy[float, int]. ty 0.0.84 enables disjoint-cast by default
# (astral-sh/ruff#28783), which flags this legitimate narrowing cast as disjoint
# on the invariant ByT param even though int ⊂ Scalar (the instantiations overlap).
# TODO: remove the double unused-ignore-comment when astral-sh/ty#2681 is resolved
GB_S = cast(
    "SeriesGroupBy[float, int]", GB_DF.col1
)  # ty: ignore[disjoint-cast,unused-ignore-comment,unused-ignore-comment]


def s2scalar(val: Series) -> float:
    # TODO: remove ty ignore astral-sh/ty#4360 astral-sh/ty#4135
    return val.mean()  # ty: ignore[unsound-return]


def test_frame_groupby_resample() -> None:
    check(
        assert_type(
            GB_DF.resample("ME", "left", "right", None, None, "start_day", None, True),
            "ResamplerGroupBy[DataFrame]",
        ),
        DatetimeIndexResamplerGroupBy,
    )
    check(
        assert_type(
            GB_DF.resample("ME", include_groups=False), "ResamplerGroupBy[DataFrame]"
        ),
        DatetimeIndexResamplerGroupBy,
    )
    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing additional keyword arguments",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check(
            assert_type(
                GB_DF.resample(
                    "ME",
                    obj=DF,
                    level=None,
                    dropna=False,
                    include_groups=False,
                ),
                "ResamplerGroupBy[DataFrame]",
            ),
            DatetimeIndexResamplerGroupBy,
        )

    # basic
    check(
        assert_type(GB_DF.resample("ME"), "ResamplerGroupBy[DataFrame]"),
        DatetimeIndexResamplerGroupBy,
        DataFrame,
    )
    check(
        assert_type(GB_DF.resample(Timedelta(days=30)), "ResamplerGroupBy[DataFrame]"),
        DatetimeIndexResamplerGroupBy,
        DataFrame,
    )
    check(
        assert_type(
            GB_DF.resample(dt.timedelta(days=30)), "ResamplerGroupBy[DataFrame]"
        ),
        DatetimeIndexResamplerGroupBy,
        DataFrame,
    )

    # agg funcs
    check(assert_type(GB_DF.resample("ME").sum(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").prod(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").min(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").max(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").first(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").last(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").mean(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").sum(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").median(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").ohlc(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").nunique(), DataFrame), DataFrame)

    # quantile
    check(assert_type(GB_DF.resample("ME").quantile(0.5), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").quantile([0.5, 0.7]), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.resample("ME").quantile(np.array([0.5, 0.7])), DataFrame),
        DataFrame,
    )

    # std / var
    check(assert_type(GB_DF.resample("ME").std(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").var(2), DataFrame), DataFrame)

    # size / count
    check_series(
        assert_type(GB_DF.resample("ME").size(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(GB_DF.resample("ME").count(), DataFrame), DataFrame)

    # filling
    check(assert_type(GB_DF.resample("ME").ffill(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").nearest(), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").bfill(), DataFrame), DataFrame)

    # fillna (deprecated)
    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.resample("ME").fillna("ffill")  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]

    # aggregate / apply
    check(
        assert_type(GB_DF.resample("ME").aggregate(np.sum), DataFrame),
        DataFrame,
    )
    check(assert_type(GB_DF.resample("ME").agg(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").apply(np.sum), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.resample("ME").aggregate([np.sum, np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_DF.resample("ME").aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            GB_DF.resample("ME").aggregate({"col1": "sum", "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            GB_DF.resample("ME").aggregate({"col1": ["sum", np.mean], "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )

    def f(val: DataFrame) -> Series:
        return val.mean()

    check(assert_type(GB_DF.resample("ME").aggregate(f), DataFrame), DataFrame)

    # aggregate combinations
    def df2frame(val: DataFrame) -> DataFrame:
        return DataFrame(val)

    def df2series(val: DataFrame) -> Series:
        return val.mean()

    def df2scalar(val: DataFrame) -> float:
        return float(val.mean().mean())

    check(assert_type(GB_DF.resample("ME").aggregate(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").aggregate([np.mean]), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.resample("ME").aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_DF.resample("ME").aggregate({"col1": np.sum}), DataFrame),
        DataFrame,
    )
    check(
        GB_DF.resample("ME").aggregate({"col1": np.sum, "col2": np.mean}),
        DataFrame,
    )
    check(
        GB_DF.resample("ME").aggregate({"col1": [np.sum], "col2": ["sum", np.mean]}),
        DataFrame,
    )
    check(
        GB_DF.resample("ME").aggregate({"col1": np.sum, "col2": ["sum", np.mean]}),
        DataFrame,
    )
    check(
        GB_DF.resample("ME").aggregate({"col1": "sum", "col2": [np.mean]}),
        DataFrame,
    )
    check(assert_type(GB_DF.resample("ME").aggregate("sum"), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").aggregate(df2frame), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").aggregate(df2series), DataFrame), DataFrame)
    check(assert_type(GB_DF.resample("ME").aggregate(df2scalar), DataFrame), DataFrame)

    # asfreq
    check(assert_type(GB_DF.resample("ME").asfreq(-1.0), DataFrame), DataFrame)

    # getattr
    check(
        assert_type(GB_DF.resample("ME").col1, "ResamplerGroupBy[DataFrame]"),
        DatetimeIndexResamplerGroupBy,
    )

    # getitem
    check(
        assert_type(GB_DF.resample("ME")["col1"], "ResamplerGroupBy[DataFrame]"),
        DatetimeIndexResamplerGroupBy,
    )
    check(
        assert_type(
            GB_DF.resample("ME")[["col1", "col2"]], "ResamplerGroupBy[DataFrame]"
        ),
        DatetimeIndexResamplerGroupBy,
    )

    def resample_interpolate(x: DataFrame) -> DataFrame:
        return x.resample("ME").interpolate()

    check(assert_type(GB_DF.apply(resample_interpolate), DataFrame), DataFrame)

    def resample_interpolate_linear(x: DataFrame) -> DataFrame:
        return x.resample("ME").interpolate(method="linear")

    check(assert_type(GB_DF.apply(resample_interpolate_linear), DataFrame), DataFrame)

    # mypy cannot infer the return type of raw lambdas against Protocol-based overloads;
    # use typed Callable variables to work around this limitation.
    _interp_linear: Callable[[DataFrame], DataFrame] = lambda x: x.resample(
        "ME"
    ).interpolate(method="linear")
    check(assert_type(GB_DF.apply(_interp_linear), DataFrame), DataFrame)

    _interp: Callable[[DataFrame], DataFrame] = lambda x: x.resample("ME").interpolate()
    check(assert_type(GB_DF.apply(_interp), DataFrame), DataFrame)

    # pipe
    def g(val: Resampler[DataFrame]) -> DataFrame:
        assert isinstance(val, Resampler)
        return val.mean()

    check(assert_type(GB_DF.resample("ME").pipe(g), DataFrame), DataFrame)

    def h(val: Resampler[DataFrame]) -> Series:
        assert isinstance(val, Resampler)
        return val.mean().mean()

    check_series(
        assert_type(GB_DF.resample("ME").pipe(h), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    def i(val: Resampler[DataFrame]) -> float:
        assert isinstance(val, Resampler)
        return float(val.mean().mean().mean())

    check(assert_type(GB_DF.resample("ME").pipe(i), float), float)

    # transform
    def j(val: Series) -> Series:
        return -1 * val

    check(assert_type(GB_DF.resample("ME").transform(j), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.resample("ME", axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.resample("ME", how="mean")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.resample("ME", fill_method="ffill")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.resample("ME", limit=1)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.resample("ME", sort=True)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.resample("ME", kind="period")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.resample("ME", include_groups=True)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        assert_type(GB_DF.resample("ME").interpolate(), Never)


def test_series_groupby_resample() -> None:
    check(
        assert_type(
            GB_S.resample("ME", "left", "right", None, None, "start_day", None, True),
            "ResamplerGroupBy[Series[float, DtypeObj]]",
        ),
        DatetimeIndexResamplerGroupBy,
    )
    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing additional keyword arguments",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check(
            assert_type(
                GB_S.resample("ME", obj=S), "ResamplerGroupBy[Series[float, DtypeObj]]"
            ),
            DatetimeIndexResamplerGroupBy,
        )

    # basic
    check(
        assert_type(GB_S.resample("ME"), "ResamplerGroupBy[Series[float, DtypeObj]]"),
        DatetimeIndexResamplerGroupBy,
        Series,
    )

    # agg funcs
    check_series(
        assert_type(GB_S.resample("ME").sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").prod(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").min(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").max(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").first(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").last(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").mean(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").median(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(assert_type(GB_S.resample("ME").ohlc(), DataFrame), DataFrame)
    check_series(
        assert_type(GB_S.resample("ME").nunique(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # quantile
    check_series(
        assert_type(GB_S.resample("ME").quantile(0.5), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(
            GB_S.resample("ME").quantile([0.5, 0.7]), "Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(
            GB_S.resample("ME").quantile(np.array([0.5, 0.7])),
            "Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
    )

    # std / var
    check_series(
        assert_type(GB_S.resample("ME").std(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").var(2), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # size / count
    check_series(
        assert_type(GB_S.resample("ME").size(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(GB_S.resample("ME").count(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )

    # filling
    check_series(
        assert_type(GB_S.resample("ME").ffill(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").nearest(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.resample("ME").bfill(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # fillna (deprecated)
    if TYPE_CHECKING_INVALID_USAGE:
        GB_S.resample("ME").fillna("ffill")  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]

    # aggregate
    check_series(
        assert_type(GB_S.resample("ME").aggregate(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.resample("ME").agg(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.resample("ME").apply(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(
            GB_S.resample("ME").aggregate([np.sum, np.mean]),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            GB_S.resample("ME").aggregate(["sum", np.mean]),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            GB_S.resample("ME").aggregate({"col1": "sum", "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )

    check_series(
        assert_type(GB_S.resample("ME").aggregate(s2scalar), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    # asfreq
    check_series(
        assert_type(GB_S.resample("ME").asfreq(-1.0), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    check_series(
        assert_type(
            GB_S.apply(lambda x: x.resample("ME").interpolate()),
            "Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(
            GB_S.apply(lambda x: x.resample("ME").interpolate(), include_groups=False),
            "Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.apply("sum"), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # pipe
    def g(val: Resampler[Series]) -> float:
        assert isinstance(val, Resampler)
        return float(val.mean().mean())

    check(assert_type(GB_S.resample("ME").pipe(g), float), float)

    # transform
    def h(val: Series) -> Series:
        return -1 * val

    check_series(
        assert_type(GB_S.resample("ME").transform(h), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    # aggregate combinations
    def s2series(val: Series) -> Series:
        return Series(val)

    check_series(
        assert_type(GB_S.resample("ME").aggregate(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(GB_S.resample("ME").aggregate([np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_S.resample("ME").aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_S.resample("ME").aggregate({"sum": np.sum}), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            GB_S.resample("ME").aggregate({"sum": np.sum, "mean": np.mean}), DataFrame
        ),
        DataFrame,
    )
    check_series(
        assert_type(GB_S.resample("ME").aggregate("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.resample("ME").aggregate(s2series), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.resample("ME").aggregate(s2scalar), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        GB_S.resample("ME", axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_S.apply(lambda x: x.resample("ME").interpolate(), include_groups=True)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_frame_groupby_rolling() -> None:
    check(
        assert_type(
            GB_DF.rolling(2, 1, False, None, None, None, "single"),
            "RollingGroupBy[DataFrame]",
        ),
        RollingGroupBy,
    )

    # basic
    check(
        assert_type(GB_DF.rolling(1), "RollingGroupBy[DataFrame]"),
        RollingGroupBy,
        DataFrame,
    )

    # props
    check(assert_type(GB_DF.rolling(1).on, str | Index | None), type(None))
    check(assert_type(GB_DF.rolling(1).method, Literal["single", "table"]), str)

    # agg funcs
    check(assert_type(GB_DF.rolling(1).sum(), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).min(), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).max(), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).mean(), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).sum(), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).median(), DataFrame), DataFrame)

    # quantile / std / var / count
    check(assert_type(GB_DF.rolling(1).quantile(0.5), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).std(), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).var(2), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).count(), DataFrame), DataFrame)

    # aggregate / apply
    check(assert_type(GB_DF.rolling(1).aggregate(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).agg(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).apply(np.sum), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.rolling(1).aggregate([np.sum, np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_DF.rolling(1).aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            GB_DF.rolling(1).aggregate({"col1": "sum", "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            GB_DF.rolling(1).aggregate({"col1": ["sum", np.mean], "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )

    def f(val: DataFrame) -> Series:
        return val.mean()

    check(assert_type(GB_DF.rolling(1).aggregate(f), DataFrame), DataFrame)

    # aggregate combinations
    def df2series(val: DataFrame) -> Series:
        return val.mean()

    def df2scalar(val: DataFrame) -> float:
        return float(val.mean().mean())

    check(assert_type(GB_DF.rolling(1).aggregate(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).aggregate([np.mean]), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.rolling(1).aggregate(["sum", np.mean]), DataFrame), DataFrame
    )
    check(
        assert_type(GB_DF.rolling(1).aggregate({"col1": np.sum}), DataFrame), DataFrame
    )
    check(
        GB_DF.rolling(1).aggregate({"col1": np.sum, "col2": np.mean}),
        DataFrame,
    )
    check(
        GB_DF.rolling(1).aggregate({"col1": [np.sum], "col2": ["sum", np.mean]}),
        DataFrame,
    )
    check(
        GB_DF.rolling(1).aggregate({"col1": np.sum, "col2": ["sum", np.mean]}),
        DataFrame,
    )
    check(
        GB_DF.rolling(1).aggregate({"col1": "sum", "col2": [np.mean]}),
        DataFrame,
    )
    check(assert_type(GB_DF.rolling(1).aggregate("sum"), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).aggregate(df2series), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).aggregate(df2scalar), DataFrame), DataFrame)

    def s_add(val: Series, x: int) -> float:
        return float(val.sum()) + x

    check(assert_type(GB_DF.rolling(1).aggregate(s_add, 1), DataFrame), DataFrame)
    check(assert_type(GB_DF.rolling(1).aggregate(s_add, x=1), DataFrame), DataFrame)

    # getattr
    check(
        assert_type(GB_DF.rolling(1).col1, "RollingGroupBy[DataFrame]"),
        RollingGroupBy,
    )

    # getitem
    check(
        assert_type(GB_DF.rolling(1)["col1"], "RollingGroupBy[DataFrame]"),
        RollingGroupBy,
    )
    check(
        assert_type(GB_DF.rolling(1)[["col1", "col2"]], "RollingGroupBy[DataFrame]"),
        RollingGroupBy,
    )

    # iter
    iterator = iter(GB_DF.rolling(1))
    check(assert_type(iterator, Iterator[DataFrame]), Iterator)
    check(assert_type(next(iterator), DataFrame), DataFrame)
    check(assert_type(list(GB_DF.rolling(1)), list[DataFrame]), list, DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.rolling()  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[missing-argument] # ty: ignore[missing-argument]
        GB_DF.rolling(2, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.rolling(2, selection="col1")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_series_groupby_rolling() -> None:
    # basic
    check(
        assert_type(GB_S.rolling(1), "RollingGroupBy[Series[float, DtypeObj]]"),
        RollingGroupBy,
        Series,
    )

    # agg funcs
    check_series(
        assert_type(GB_S.rolling(1).sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).min(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).max(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).mean(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).median(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # quantile / std / var / count
    check_series(
        assert_type(GB_S.rolling(1).quantile(0.5), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).std(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).var(2), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.rolling(1).count(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # aggregate
    check_series(
        assert_type(GB_S.rolling(1).aggregate("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.rolling(1).aggregate(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.rolling(1).agg(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.rolling(1).apply(np.sum), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(
        assert_type(GB_S.rolling(1).aggregate([np.sum, np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_S.rolling(1).aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            GB_S.rolling(1).aggregate({"col1": "sum", "col2": np.mean}), DataFrame
        ),
        DataFrame,
    )

    check_series(
        assert_type(GB_S.rolling(1).aggregate(s2scalar), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    # iter
    iterator = iter(GB_S.rolling(1))
    check(assert_type(iterator, "Iterator[Series[float, DtypeObj]]"), Iterator)
    check_series(
        assert_type(next(iterator), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(
        assert_type(list(GB_S.rolling(1)), "list[Series[float, DtypeObj]]"),
        list,
        Series,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        GB_S.rolling()  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[missing-argument] # ty: ignore[missing-argument]
        GB_S.rolling(2, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_S.rolling(2, selection="col1")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_frame_groupby_expanding() -> None:
    check(
        assert_type(GB_DF.expanding(1, "single"), "ExpandingGroupBy[DataFrame]"),
        ExpandingGroupBy,
    )

    # basic
    check(
        assert_type(GB_DF.expanding(1), "ExpandingGroupBy[DataFrame]"),
        ExpandingGroupBy,
        DataFrame,
    )

    # props
    check(assert_type(GB_DF.expanding(1).on, str | Index | None), type(None))
    check(assert_type(GB_DF.expanding(1).method, Literal["single", "table"]), str)

    # agg funcs
    check(assert_type(GB_DF.expanding(1).sum(), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).min(), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).max(), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).mean(), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).sum(), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).median(), DataFrame), DataFrame)

    # quantile / std / var / count
    check(assert_type(GB_DF.expanding(1).quantile(0.5), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).std(), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).var(2), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).count(), DataFrame), DataFrame)

    # aggregate / apply
    check(assert_type(GB_DF.expanding(1).aggregate(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).agg(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).apply(np.sum), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.expanding(1).aggregate([np.sum, np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_DF.expanding(1).aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            GB_DF.expanding(1).aggregate({"col1": "sum", "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            GB_DF.expanding(1).aggregate({"col1": ["sum", np.mean], "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )

    def f(val: DataFrame) -> Series:
        return val.mean()

    check(assert_type(GB_DF.expanding(1).aggregate(f), DataFrame), DataFrame)

    # aggregate combinations
    def df2series(val: DataFrame) -> Series:
        return val.mean()

    def df2scalar(val: DataFrame) -> float:
        return float(val.mean().mean())

    check(assert_type(GB_DF.expanding(1).aggregate(np.sum), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).aggregate([np.mean]), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.expanding(1).aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_DF.expanding(1).aggregate({"col1": np.sum}), DataFrame),
        DataFrame,
    )
    check(
        GB_DF.expanding(1).aggregate({"col1": np.sum, "col2": np.mean}),
        DataFrame,
    )
    check(
        GB_DF.expanding(1).aggregate({"col1": [np.sum], "col2": ["sum", np.mean]}),
        DataFrame,
    )
    check(
        GB_DF.expanding(1).aggregate({"col1": np.sum, "col2": ["sum", np.mean]}),
        DataFrame,
    )
    check(
        GB_DF.expanding(1).aggregate({"col1": "sum", "col2": [np.mean]}),
        DataFrame,
    )
    check(assert_type(GB_DF.expanding(1).aggregate("sum"), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).aggregate(df2series), DataFrame), DataFrame)
    check(assert_type(GB_DF.expanding(1).aggregate(df2scalar), DataFrame), DataFrame)

    # getattr
    check(
        assert_type(GB_DF.expanding(1).col1, "ExpandingGroupBy[DataFrame]"),
        ExpandingGroupBy,
    )

    # getitem
    check(
        assert_type(GB_DF.expanding(1)["col1"], "ExpandingGroupBy[DataFrame]"),
        ExpandingGroupBy,
    )
    check(
        assert_type(
            GB_DF.expanding(1)[["col1", "col2"]], "ExpandingGroupBy[DataFrame]"
        ),
        ExpandingGroupBy,
    )

    # iter
    iterator = iter(GB_DF.expanding(1))
    check(assert_type(iterator, Iterator[DataFrame]), Iterator)
    check(assert_type(next(iterator), DataFrame), DataFrame)
    check(assert_type(list(GB_DF.expanding(1)), list[DataFrame]), list, DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.expanding(axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.expanding(selection="col1")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_series_groupby_expanding() -> None:
    # basic
    check(
        assert_type(GB_S.expanding(1), "ExpandingGroupBy[Series[float, DtypeObj]]"),
        ExpandingGroupBy,
        Series,
    )

    # agg funcs
    check_series(
        assert_type(GB_S.expanding(1).sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).min(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).max(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).mean(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).median(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # quantile / std / var / count
    check_series(
        assert_type(GB_S.expanding(1).quantile(0.5), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).std(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).var(2), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.expanding(1).count(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # aggregate
    check_series(
        assert_type(GB_S.expanding(1).aggregate("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.expanding(1).aggregate(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.expanding(1).agg(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.expanding(1).apply(np.sum), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(
        assert_type(GB_S.expanding(1).aggregate([np.sum, np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_S.expanding(1).aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            GB_S.expanding(1).aggregate({"col1": "sum", "col2": np.mean}), DataFrame
        ),
        DataFrame,
    )

    check_series(
        assert_type(GB_S.expanding(1).aggregate(s2scalar), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    # iter
    iterator = iter(GB_S.expanding(1))
    check(assert_type(iterator, "Iterator[Series[float, DtypeObj]]"), Iterator)
    check_series(
        assert_type(next(iterator), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(
        assert_type(list(GB_S.expanding(1)), "list[Series[float, DtypeObj]]"),
        list,
        Series,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        GB_S.expanding(axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_S.expanding(selection="col1")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_frame_groupby_ewm() -> None:
    check(
        assert_type(
            GB_DF.ewm(1, None, None, None, 0, True, False, None, "single"),
            "ExponentialMovingWindowGroupBy[DataFrame]",
        ),
        ExponentialMovingWindowGroupBy,
    )
    check(
        assert_type(
            GB_DF.ewm(halflife="1D", times=Series(DR)),
            "ExponentialMovingWindowGroupBy[DataFrame]",
        ),
        ExponentialMovingWindowGroupBy,
    )

    # basic
    check(
        assert_type(GB_DF.ewm(1), "ExponentialMovingWindowGroupBy[DataFrame]"),
        ExponentialMovingWindowGroupBy,
        DataFrame,
    )

    # props
    check(assert_type(GB_DF.ewm(1).on, str | Index | None), type(None))
    check(assert_type(GB_DF.ewm(1).method, Literal["single", "table"]), str)

    # agg funcs
    check(assert_type(GB_DF.ewm(1).sum(), DataFrame), DataFrame)
    check(assert_type(GB_DF.ewm(1).mean(), DataFrame), DataFrame)
    check(assert_type(GB_DF.ewm(1).sum(), DataFrame), DataFrame)

    # std / var
    check(assert_type(GB_DF.ewm(1).std(), DataFrame), DataFrame)
    check(assert_type(GB_DF.ewm(1).var(), DataFrame), DataFrame)

    check(assert_type(GB_DF.ewm(1).aggregate("sum"), DataFrame), DataFrame)

    # getattr
    check(
        assert_type(GB_DF.ewm(1).col1, "ExponentialMovingWindowGroupBy[DataFrame]"),
        ExponentialMovingWindowGroupBy,
    )

    # getitem
    check(
        assert_type(GB_DF.ewm(1)["col1"], "ExponentialMovingWindowGroupBy[DataFrame]"),
        ExponentialMovingWindowGroupBy,
    )
    check(
        assert_type(
            GB_DF.ewm(1)[["col1", "col2"]], "ExponentialMovingWindowGroupBy[DataFrame]"
        ),
        ExponentialMovingWindowGroupBy,
    )

    # iter
    iterator = iter(GB_DF.ewm(1))
    check(assert_type(iterator, Iterator[DataFrame]), Iterator)
    check(assert_type(next(iterator), DataFrame), DataFrame)
    check(assert_type(list(GB_DF.ewm(1)), list[DataFrame]), list, DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.ewm(com=1, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.ewm(com=1, selection="col1")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.ewm(halflife="1D", times="col1")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        GB_DF.ewm(halflife="1D", times=np.timedelta64(1, "D"))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        GB_DF.ewm(1).aggregate(np.sum)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).agg(np.sum)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate([np.sum, np.mean])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate(["sum", np.mean])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate({"col1": "sum", "col2": np.mean})  # type: ignore[dict-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate({"col1": ["sum", np.mean], "col2": np.mean})  # type: ignore[list-item,dict-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

        # aggregate combinations
        GB_DF.ewm(1).aggregate(np.sum)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate([np.mean])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate(["sum", np.mean])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate({"col1": np.sum})  # type: ignore[dict-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate({"col1": np.sum, "col2": np.mean})  # type: ignore[dict-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate({"col1": [np.sum], "col2": ["sum", np.mean]})  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate({"col1": np.sum, "col2": ["sum", np.mean]})  # type: ignore[dict-item,list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).aggregate({"col1": "sum", "col2": [np.mean]})  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_series_groupby_ewm() -> None:
    # basic
    check(
        assert_type(
            GB_S.ewm(1), "ExponentialMovingWindowGroupBy[Series[float, DtypeObj]]"
        ),
        ExponentialMovingWindowGroupBy,
        Series,
    )

    # agg funcs
    check_series(
        assert_type(GB_S.ewm(1).sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.ewm(1).mean(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.ewm(1).sum(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # std / var
    check_series(
        assert_type(GB_S.ewm(1).std(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.ewm(1).var(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    # iter
    iterator = iter(GB_S.ewm(1))
    check(assert_type(iterator, "Iterator[Series[float, DtypeObj]]"), Iterator)
    check_series(
        assert_type(next(iterator), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(assert_type(list(GB_S.ewm(1)), "list[Series[float, DtypeObj]]"), list, Series)

    if TYPE_CHECKING_INVALID_USAGE:
        GB_S.ewm(com=1, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_S.ewm(com=1, selection="col1")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.ewm(1).agg(np.mean)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.ewm(1).agg(s2scalar)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_engine() -> None:
    if TYPE_CHECKING_INVALID_USAGE:
        # See issue #810
        DataFrameGroupBy().aggregate("size", "some", "args", engine=0, engine_kwargs="not valid", other_kwarg="")  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    check_series(
        assert_type(
            GB_DF.aggregate("size", engine="cython", engine_kwargs={}),
            "Series[Any, DtypeObj]",
        ),
        np.dtypes.Int64DType,
    )


def test_groupby_getitem() -> None:
    df = DataFrame(np.random.random((3, 4)), columns=["a", "b", "c", "d"])
    check_series(
        assert_type(df.groupby("a")["b"].sum(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check(assert_type(df.groupby("a")[["b", "c"]].sum(), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        df.groupby("a")[("b", "c")]  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[bad-index] # ty: ignore[invalid-argument-type]


def test_series_value_counts() -> None:
    df = DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    check_series(
        assert_type(df.groupby("a")["b"].value_counts(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int64,
    )
    check_series(
        assert_type(
            df.groupby("a")["b"].value_counts(bins=[3, 5, 7]), "Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.int64,
    )
    check_series(
        assert_type(
            df.groupby("a")["b"].value_counts(normalize=True), "Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(
            df.groupby("a")["b"].value_counts(bins=(3, 5, 7), normalize=True),
            "Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        np.float64,
    )


def test_dataframe_value_counts() -> None:
    df = DataFrame({"a": [1, 1, 2], "b": [4, 5, 6], "c": [5, 5, 2]})
    check_series(
        assert_type(
            df.groupby("a")[["b", "c"]].value_counts(), "Series[int, DtypeObj]"
        ),
        np.dtypes.Int64DType,
        np.int64,
    )
    # GH 1999
    check_series(
        assert_type(
            df.groupby("a")[["b", "c"]].value_counts(normalize=True),
            "Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(
            df.groupby("a").value_counts(normalize=True), "Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(
            df.groupby("a").value_counts(subset=["b"], normalize=True),
            "Series[float, DtypeObj]",
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    check(
        assert_type(
            df.groupby("a", as_index=False).value_counts(normalize=True), DataFrame
        ),
        DataFrame,
    )
    # normalize can also be passed positionally
    check_series(
        assert_type(
            df.groupby("a").value_counts(None, True), "Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(
            df.groupby("a").value_counts(None, True, False), "Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.float64,
    )
    check_series(
        assert_type(df.groupby("a").value_counts(None, False), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.int64,
    )
    check(
        assert_type(
            df.groupby("a", as_index=False).value_counts(None, True), DataFrame
        ),
        DataFrame,
    )


def test_dataframe_apply_kwargs() -> None:
    # GH 1266
    df = DataFrame({"group": ["A", "A", "B", "B", "C"], "value": [10, 15, 10, 25, 30]})

    def add_constant_to_mean(group: DataFrame, constant: int) -> DataFrame:
        mean_val = group["value"].mean()
        group["adjusted"] = mean_val + constant
        return group

    check(
        assert_type(
            df.groupby("group", group_keys=False)[["group", "value"]].apply(
                add_constant_to_mean, constant=5
            ),
            DataFrame,
        ),
        DataFrame,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        df.groupby("group", group_keys=False)[["group", "value"]].apply(add_constant_to_mean, constant="5")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_frame_groupby_aggregate() -> None:
    """Test DataFrame.groupby.aggregate (GH1339)."""
    df = DataFrame(
        {
            "a": [1, 2, 3],
            "b": [4, 5, 6],
            "c": [7, 8, 9],
        }
    )

    dico = {"a": ("a", "mean")}

    check(assert_type(df.groupby("b").agg(a=("a", "mean")), DataFrame), DataFrame)
    check(assert_type(df.groupby("b").agg(**dico), DataFrame), DataFrame)


def test_frame_groupby_transform_reduction_kernels() -> None:
    """Test DataFrameGroupBy.transform with ReductionKernelType literals."""
    check(assert_type(GB_DF.transform("all"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("any"), DataFrame), DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning, "corrwith is deprecated", lower="3.0.0", upper="4.0.0"
    ):
        check(assert_type(GB_DF.transform("corrwith", other=DF), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("count"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("first"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("idxmax"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("idxmin"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("last"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("max"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("mean"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("median"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("min"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("nunique"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("prod"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("quantile"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("sem"), DataFrame), DataFrame)
    # TODO: pandas-dev/pandas-stubs#1671, size, cumcount, ngroup return Series at runtime on DataFrameGroupBy
    check(assert_type(GB_DF.transform("skew"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("std"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("sum"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("var"), DataFrame), DataFrame)


def test_frame_groupby_transform_transformation_kernels() -> None:
    """Test DataFrameGroupBy.transform with TransformationKernelType literals."""
    check(assert_type(GB_DF.transform("bfill"), DataFrame), DataFrame)
    # TODO: pandas-dev/pandas-stubs#1671, cumcount and ngroup return Series at runtime on DataFrameGroupBy
    check(assert_type(GB_DF.transform("cummax"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("cummin"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("cumprod"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("cumsum"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("diff"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("ffill"), DataFrame), DataFrame)
    # TODO: pandas-dev/pandas-stubs#1671, fillna is not a valid function name for transform(name) at runtime
    check(assert_type(GB_DF.transform("pct_change"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("rank"), DataFrame), DataFrame)
    check(assert_type(GB_DF.transform("shift"), DataFrame), DataFrame)


def test_series_groupby_transform_reduction_kernels() -> None:
    """Test SeriesGroupBy.transform with ReductionKernelType literals."""
    check_series(
        assert_type(GB_S.transform("all"), "Series[Any, DtypeObj]"), np.dtypes.BoolDType
    )
    check_series(
        assert_type(GB_S.transform("any"), "Series[Any, DtypeObj]"), np.dtypes.BoolDType
    )
    # TODO: pandas-dev/pandas-stubs#1671, corrwith does not exist on SeriesGroupBy
    check_series(
        assert_type(GB_S.transform("count"), "Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(GB_S.transform("first"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("idxmax"), "Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
    )
    check_series(
        assert_type(GB_S.transform("idxmin"), "Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
    )
    check_series(
        assert_type(GB_S.transform("last"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("max"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("mean"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("median"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("min"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("nunique"), "Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(GB_S.transform("prod"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("quantile"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("sem"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("size"), "Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(GB_S.transform("skew"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("std"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("var"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_series_groupby_transform_transformation_kernels() -> None:
    """Test SeriesGroupBy.transform with TransformationKernelType literals."""
    check_series(
        assert_type(GB_S.transform("bfill"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("cumcount"), "Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(GB_S.transform("cummax"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("cummin"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("cumprod"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("cumsum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("diff"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("ffill"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    # TODO: pandas-dev/pandas-stubs#1671, fillna is not a valid function name for transform(name) at runtime
    check_series(
        assert_type(GB_S.transform("ngroup"), "Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(GB_S.transform("pct_change"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("rank"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.transform("shift"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_frame_groupby_agg_reduction_kernels() -> None:
    """Test DataFrameGroupBy.agg with ReductionKernelType literals."""
    check(assert_type(GB_DF.agg("all"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("any"), DataFrame), DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning, "corrwith is deprecated", lower="3.0.0", upper="4.0.0"
    ):
        check(assert_type(GB_DF.agg("corrwith", other=DF), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("count"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("first"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("idxmax"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("idxmin"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("last"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("max"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("mean"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("median"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("min"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("nunique"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("prod"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("quantile"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("sem"), DataFrame), DataFrame)
    check_series(
        assert_type(GB_DF.aggregate("size"), "Series[Any, DtypeObj]"),
        np.dtypes.Int64DType,
    )
    check(assert_type(GB_DF.agg("skew"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("std"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("sum"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("var"), DataFrame), DataFrame)


def test_frame_groupby_agg_transformation_kernels() -> None:
    """Test DataFrameGroupBy.agg with TransformationKernelType literals."""
    check(assert_type(GB_DF.agg("bfill"), DataFrame), DataFrame)
    # TODO: pandas-dev/pandas-stubs#1671, cumcount and ngroup return Series at runtime on DataFrameGroupBy
    check(assert_type(GB_DF.agg("cummax"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("cummin"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("cumprod"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("cumsum"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("diff"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("ffill"), DataFrame), DataFrame)
    # TODO: pandas-dev/pandas-stubs#1671, fillna is not a valid function for DataFrameGroupBy at runtime
    check(assert_type(GB_DF.agg("pct_change"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("rank"), DataFrame), DataFrame)
    check(assert_type(GB_DF.agg("shift"), DataFrame), DataFrame)


def test_series_groupby_agg_reduction_kernels() -> None:
    """Test SeriesGroupBy.agg with ReductionKernelType literals."""
    check_series(
        assert_type(GB_S.agg("all"), "Series[Any, DtypeObj]"), np.dtypes.BoolDType
    )
    check_series(
        assert_type(GB_S.agg("any"), "Series[Any, DtypeObj]"), np.dtypes.BoolDType
    )
    # TODO: pandas-dev/pandas-stubs#1671, corrwith does not exist on SeriesGroupBy
    check_series(
        assert_type(GB_S.agg("count"), "Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(GB_S.agg("first"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("idxmax"), "Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
    )
    check_series(
        assert_type(GB_S.agg("idxmin"), "Series[Any, DtypeObj]"),
        np.dtypes.DateTime64DType,
    )
    check_series(
        assert_type(GB_S.agg("last"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("max"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("mean"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("median"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("min"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("nunique"), "Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(GB_S.agg("prod"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("quantile"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.agg("sem"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("size"), "Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(GB_S.agg("skew"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("std"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("sum"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("var"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )


def test_series_groupby_agg_transformation_kernels() -> None:
    """Test SeriesGroupBy.agg with TransformationKernelType literals."""
    check_series(
        assert_type(GB_S.agg("bfill"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("cumcount"), "Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(GB_S.agg("cummax"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("cummin"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("cumprod"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.agg("cumsum"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("diff"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("ffill"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    # TODO: pandas-dev/pandas-stubs#1671, fillna does not exist on SeriesGroupBy at runtime
    check_series(
        assert_type(GB_S.agg("ngroup"), "Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(GB_S.agg("pct_change"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(GB_S.agg("rank"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(GB_S.agg("shift"), "Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )


def test_groupby_shift() -> None:
    """Test shift method on GroupBy."""
    check(assert_type(GB_DF.shift(freq=None, fill_value=None), DataFrame), DataFrame)
    check(assert_type(GB_DF.shift(1, "D"), DataFrame), DataFrame)
    check(assert_type(GB_DF.shift(1, None, 4), DataFrame), DataFrame)
    check(assert_type(GB_DF.shift([1, 2], "D", suffix="lag"), DataFrame), DataFrame)
    periods = np.array([1, 2], dtype=np.int64)
    check(assert_type(GB_DF.shift(periods), DataFrame), DataFrame)
    check(assert_type(GB_S.shift(periods), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.shift(freq="1D", fill_value=4)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[invalid-argument-type]
        GB_DF.shift(1, "D", "x")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_S.shift(1, "D", 0)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.shift(axis=0)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_DF.shift(1, suffix="lag")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        GB_S.shift(1, suffix="lag")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        arr_2d = np.zeros((2, 2), dtype=np.int64)
        GB_DF.shift(arr_2d)  # type: ignore[arg-type] # pyright: ignore[reportCallIssue,reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_dataframe_groupby_dtypes() -> None:
    """Test that the dtypes property has been removed in 3.0."""
    if TYPE_CHECKING_INVALID_USAGE:

        def _0() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(GB_DF.dtypes, Never)


def test_groupby_rank_diff() -> None:
    check(assert_type(GB_DF.rank(), DataFrame), DataFrame)
    if not PD_LT_32:
        check(assert_type(GB_DF.rank(numeric_only=True), DataFrame), DataFrame)
    check(assert_type(GB_DF.diff(), DataFrame), DataFrame)
    check_series(
        assert_type(GB_S.rank(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )
    check_series(
        assert_type(GB_S.diff(), "Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        float,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.rank(axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.diff(axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_groupby_cumulative() -> None:
    check(assert_type(GB_DF.cumsum(False, False), DataFrame), DataFrame)
    check(assert_type(GB_DF.cumprod(False, False), DataFrame), DataFrame)
    check(assert_type(GB_DF.cummin(False, False), DataFrame), DataFrame)
    check(assert_type(GB_DF.cummax(False, False), DataFrame), DataFrame)
    check(
        assert_type(GB_DF.cumsum(numeric_only=True, skipna=False), DataFrame),
        DataFrame,
    )
    check(
        assert_type(GB_DF.cumprod(numeric_only=True, skipna=False), DataFrame),
        DataFrame,
    )

    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing additional arguments to GroupBy.cummin",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(GB_DF.cummin(axis=0), DataFrame), DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing additional arguments to GroupBy.cummax",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check(assert_type(GB_DF.cummax(axis=0), DataFrame), DataFrame)
    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing additional arguments to GroupBy.cummin",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check_series(
            assert_type(GB_S.cummin(axis=0), "Series[float, DtypeObj]"),
            np.dtypes.Float64DType,
            float,
        )
    with pytest_warns_bounded(
        Pandas4Warning,
        "Passing additional arguments to GroupBy.cummax",
        lower="3.1.0",
        upper="4.0.0",
    ):
        check_series(
            assert_type(GB_S.cummax(axis=0), "Series[float, DtypeObj]"),
            np.dtypes.Float64DType,
            float,
        )

    if TYPE_CHECKING_INVALID_USAGE:
        GB_DF.cumsum(axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_DF.cumprod(axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]
        GB_S.cumsum(False, True, 0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[bad-argument-count] # ty: ignore[too-many-positional-arguments]
        GB_DF.cummin(0)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]
        GB_DF.cummax(0)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[bad-argument-type] # ty: ignore[invalid-argument-type]


def test_groupby_indices() -> None:
    df = DataFrame({"a": [1, 1, 2], "b": [3, 4, 5]})
    indices = check(
        assert_type(
            df.groupby("a").indices,
            dict[Hashable, Index | np_1darray_int64 | list[int]],
        ),
        dict,
    )
    for positions in indices.values():
        check(
            assert_type(positions, Index | np_1darray_int64 | list[int]),
            np_1darray_int64,
        )
