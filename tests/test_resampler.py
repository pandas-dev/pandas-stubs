# mypy: disable-error-code=type-arg
# pyright: reportMissingTypeArgument=false
# ty ignore missing-type-argument is unnecessary with dist, but necessary with src
# ty: ignore[missing-type-argument,unused-ignore-comment,unused-ignore-comment]
from __future__ import annotations

from collections.abc import (
    Hashable,
    Iterator,
)
from typing import (
    Never,
    assert_type,
)
from typing import Any  # noqa: F401

import numpy as np
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.core.frame import DataFrame
from pandas.core.groupby.generic import (
    DataFrameGroupBy,
    SeriesGroupBy,
)
from pandas.core.indexes.datetimes import date_range
from pandas.core.resample import DatetimeIndexResampler
from pandas.core.series import Series

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)

DR = date_range("1999-1-1", periods=365, freq="D")
DF_ = DataFrame(np.random.standard_normal((365, 1)), index=DR)
S = DF_.iloc[:, 0]
DF = DataFrame({"col1": S, "col2": S})


def s2scalar(val: Series) -> float:
    # TODO: remove ty ignore astral-sh/ty#4360 astral-sh/ty#4135
    return val.mean()  # ty: ignore[unsound-return]


def test_iter() -> None:
    assert_type(iter(DF.resample("ME")), Iterator[tuple[Hashable, DataFrame]])
    for v in DF.resample("ME"):
        check(assert_type(v, tuple[Hashable, DataFrame]), tuple)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.resample("ME", axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_agg_funcs() -> None:
    check(assert_type(DF.resample("ME").sum(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").prod(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").min(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").max(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").first(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").first(min_count=0), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").first(skipna=False), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").last(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").last(min_count=0), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").last(skipna=False), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").mean(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").sum(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").median(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").ohlc(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").nunique(), DataFrame), DataFrame)


def test_quantile() -> None:
    check(assert_type(DF.resample("ME").quantile(0.5), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").quantile([0.5, 0.7]), DataFrame), DataFrame)
    check(
        assert_type(DF.resample("ME").quantile(np.array([0.5, 0.7])), DataFrame),
        DataFrame,
    )


def test_std_var() -> None:
    check(assert_type(DF.resample("ME").std(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").var(2), DataFrame), DataFrame)


def test_size_count() -> None:
    check_series(
        assert_type(DF.resample("ME").size(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check(assert_type(DF.resample("ME").count(), DataFrame), DataFrame)


def test_filling() -> None:
    check(assert_type(DF.resample("ME").ffill(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").nearest(), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").bfill(), DataFrame), DataFrame)


def test_fillna() -> None:
    # deprecated (and removed from stub)
    if TYPE_CHECKING_INVALID_USAGE:
        DF.resample("ME").fillna("pad")  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]


def test_aggregate() -> None:
    check(assert_type(DF.resample("ME").aggregate(np.sum), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").agg(np.sum), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").apply(np.sum), DataFrame), DataFrame)
    check(
        assert_type(DF.resample("ME").aggregate([np.sum, np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(DF.resample("ME").aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            DF.resample("ME").aggregate({"col1": "sum", "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )
    # GH 1844
    resample_agg = {"col1": "sum", "col2": "mean"}
    check(
        assert_type(DF.resample("ME").aggregate(resample_agg), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            DF.resample("ME").aggregate({"col1": ["sum", np.mean], "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )

    def f(val: DataFrame) -> Series:
        return val.mean()

    check(assert_type(DF.resample("ME").aggregate(f), DataFrame), DataFrame)


def test_asfreq() -> None:
    check(assert_type(DF.resample("ME").asfreq(-1.0), DataFrame), DataFrame)


def test_getattr() -> None:
    check(assert_type(DF.resample("ME").col1, SeriesGroupBy), SeriesGroupBy)


def test_interpolate() -> None:
    check(assert_type(DF.resample("ME").interpolate(), DataFrame), DataFrame)
    check(
        assert_type(DF.resample("ME").interpolate(method="time"), DataFrame),
        DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        assert_type(DF.resample("ME").interpolate(inplace=True), Never)


def test_pipe() -> None:
    def f(val: DatetimeIndexResampler[DataFrame]) -> DataFrame:
        return DataFrame(val)

    check(assert_type(DF.resample("ME").pipe(f), DataFrame), DataFrame)

    def g(val: DatetimeIndexResampler[DataFrame]) -> DataFrame:
        return val.mean()

    check(assert_type(DF.resample("ME").pipe(g), DataFrame), DataFrame)

    def h(val: DatetimeIndexResampler[DataFrame]) -> Series:
        return val.mean().mean()

    check_series(
        assert_type(DF.resample("ME").pipe(h), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    def i(val: DatetimeIndexResampler[DataFrame]) -> float:
        return float(val.mean().mean().mean())

    check(assert_type(DF.resample("ME").pipe(i), float), float)

    def j(
        res: DatetimeIndexResampler[DataFrame],
        pos: int,
        /,
        arg1: list[float],
        arg2: str,
        *,
        kw: tuple[int],
    ) -> DataFrame:
        return DataFrame({"a": [1, 2, 3]})

    check(
        assert_type(DF.resample("ME").pipe(j, 1, [1.0], arg2="hi", kw=(1,)), DataFrame),
        DataFrame,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        DF.resample("ME").pipe(j, "a", [1.0, 2.0], arg2="hi", kw=(1,))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.resample("ME").pipe(j, 1, [1.0, "b"], arg2="hi", kw=(1,))  # type: ignore[list-item] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.resample("ME").pipe(j, 1, [1.0], arg2=11, kw=(1,))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.resample("ME").pipe(j, 1, [1.0], arg2="hi", kw=(1, 2))  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.resample("ME").pipe(j, 1, [1.0], arg3="hi", kw=(1,))  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.resample("ME").pipe(j, 1, [1.0], 11, (1,))  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.resample("ME").pipe(j, pos=1, arg1=[1.0], arg2=11, kw=(1,))  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]

    def k(x: int, t: DatetimeIndexResampler[DataFrame]) -> DataFrame:
        assert isinstance(x, int)
        return DataFrame({"a": [1, 2, 3]})

    check(assert_type(DF.resample("ME").pipe((k, "t"), 1), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.resample("ME").pipe((k, 1), 1)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_transform() -> None:
    def f(val: Series) -> Series:
        return -1 * val

    check(assert_type(DF.resample("ME").transform(f), DataFrame), DataFrame)


def test_iter_series() -> None:
    for v in S.resample("ME"):
        check(assert_type(v, "tuple[Hashable, Series[Any, DtypeObj]]"), tuple)

    if TYPE_CHECKING_INVALID_USAGE:
        S.resample("ME", axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_agg_funcs_series() -> None:
    check_series(
        assert_type(S.resample("ME").sum(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").prod(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").min(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").max(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").first(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").last(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").mean(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").sum(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").median(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(assert_type(S.resample("ME").ohlc(), DataFrame), DataFrame)
    check_series(
        assert_type(S.resample("ME").nunique(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_quantile_series() -> None:
    check_series(
        assert_type(S.resample("ME").quantile(0.5), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").quantile([0.5, 0.7]), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            S.resample("ME").quantile(np.array([0.5, 0.7])), "Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_std_var_series() -> None:
    check_series(
        assert_type(S.resample("ME").std(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").var(2), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_size_count_series() -> None:
    check_series(
        assert_type(S.resample("ME").size(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )
    check_series(
        assert_type(S.resample("ME").count(), "Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_filling_series() -> None:
    check_series(
        assert_type(S.resample("ME").ffill(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").nearest(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").bfill(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_fillna_series() -> None:
    # deprecated (and removed from stub)
    if TYPE_CHECKING_INVALID_USAGE:
        S.resample("ME").fillna("pad")  # type: ignore[operator] # pyright: ignore[reportCallIssue] # pyrefly: ignore[not-callable] # ty: ignore[not-callable]


def test_aggregate_series() -> None:
    check_series(
        assert_type(S.resample("ME").aggregate(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").agg(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").apply(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(S.resample("ME").aggregate([np.sum, np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(S.resample("ME").aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            S.resample("ME").aggregate({"col1": "sum", "col2": np.mean}),
            DataFrame,
        ),
        DataFrame,
    )

    check_series(
        assert_type(S.resample("ME").aggregate(s2scalar), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(S.resample("ME").aggregate(lo="min", mean=s2scalar), DataFrame),
        DataFrame,
    )
    check(assert_type(S.resample("ME").agg(lo="min", hi=np.max), DataFrame), DataFrame)
    check(assert_type(S.resample("ME").apply(lo="min", hi="max"), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        S.resample("ME").agg(lo=("col1", "min"))  # type: ignore[call-overload] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_asfreq_series() -> None:
    check_series(
        assert_type(S.resample("ME").asfreq(-1.0), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_interpolate_series() -> None:
    check_series(
        assert_type(S.resample("ME").interpolate(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            S.resample("ME").interpolate(method="time"), "Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_pipe_series() -> None:
    def f(val: DatetimeIndexResampler[Series]) -> Series:
        return Series(val)

    check_series(
        assert_type(S.resample("ME").pipe(f), "Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
    )

    def g(val: DatetimeIndexResampler[Series]) -> float:
        return float(val.mean().mean())

    check(assert_type(S.resample("ME").pipe(g), float), float)

    def h(val: DatetimeIndexResampler[Series]) -> DataFrame:
        return DataFrame({0: val, 1: val})

    check(assert_type(S.resample("ME").pipe(h), DataFrame), DataFrame)


def test_transform_series() -> None:
    def f(val: Series) -> Series:
        return -1 * val

    check_series(
        assert_type(S.resample("ME").transform(f), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_aggregate_series_combinations() -> None:
    def s2series(val: Series) -> Series:
        return Series(val)

    check_series(
        assert_type(S.resample("ME").aggregate(np.sum), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(S.resample("ME").aggregate([np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(S.resample("ME").aggregate(["sum", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(S.resample("ME").aggregate({"sum": np.sum}), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            S.resample("ME").aggregate({"sum": np.sum, "mean": np.mean}), DataFrame
        ),
        DataFrame,
    )
    check_series(
        assert_type(S.resample("ME").aggregate("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").aggregate(s2series), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.resample("ME").aggregate(s2scalar), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_aggregate_frame_combinations() -> None:
    def df2frame(val: DataFrame) -> DataFrame:
        return DataFrame(val)

    def df2series(val: DataFrame) -> Series:
        return val.mean()

    def df2scalar(val: DataFrame) -> float:
        return float(val.mean().mean())

    check(assert_type(DF.resample("ME").aggregate(np.sum), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").aggregate([np.mean]), DataFrame), DataFrame)
    check(
        assert_type(DF.resample("ME").aggregate(["sum", np.mean]), DataFrame), DataFrame
    )
    check(
        assert_type(DF.resample("ME").aggregate({"col1": np.sum}), DataFrame), DataFrame
    )
    check(
        assert_type(
            DF.resample("ME").aggregate({"col1": np.sum, "col2": np.mean}), DataFrame
        ),
        DataFrame,
    )
    check(
        assert_type(
            DF.resample("ME").aggregate({"col1": [np.sum], "col2": ["sum", np.mean]}),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            DF.resample("ME").aggregate({"col1": np.sum, "col2": ["sum", np.mean]}),
            DataFrame,
        ),
        DataFrame,
    )
    check(
        assert_type(
            DF.resample("ME").aggregate({"col1": "sum", "col2": [np.mean]}), DataFrame
        ),
        DataFrame,
    )

    check(assert_type(DF.resample("ME").aggregate("sum"), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").aggregate(df2frame), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").aggregate(df2series), DataFrame), DataFrame)
    check(assert_type(DF.resample("ME").aggregate(df2scalar), DataFrame), DataFrame)


def test_getitem() -> None:
    check(assert_type(DF.resample("ME")["col1"], SeriesGroupBy), SeriesGroupBy)
    check(
        assert_type(DF.resample("ME")[["col1", "col2"]], DataFrameGroupBy),
        DataFrameGroupBy,
    )
