# pyright: reportMissingTypeArgument=false
from __future__ import annotations

import datetime as dt
import sys
from typing import Any  # noqa: F401
from typing import assert_type

import numpy as np
import pandas as pd
from pandas import (
    DataFrame,
    Series,
    Timedelta,
    date_range,
)
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.core.indexers.objects import (
    FixedForwardWindowIndexer,
    VariableOffsetWindowIndexer,
)
from pandas.core.window import (
    ExponentialMovingWindow,
    Rolling,
    Window,
)

from pandas._libs.tslibs.offsets import BaseOffset

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)
from tests._typing import (
    np_1darray_intp,
    np_ndarray,
)

from pandas.tseries.frequencies import to_offset

IDX = date_range("1/1/2000", periods=700, freq="D")
S = Series(np.random.standard_normal(700))
DF = DataFrame({"col1": S, "col2": S})
S_DTI = Series(data=np.random.standard_normal(700), index=IDX)
DF_DTI = DataFrame(data=np.random.standard_normal(700), index=IDX)


def _s_mean(s: Series) -> float:
    # TODO: remove ty ignore astral-sh/ty#4360 astral-sh/ty#4135
    return s.mean()  # ty: ignore[unsound-return]


def _np_mean_s_0(s: Series) -> np_ndarray:
    # numpy >= 2.5 has eliminated the type checking errors
    if sys.version_info >= (3, 12):
        return np.mean(s, axis=0)
    else:  # noqa: RET505
        return np.mean(s, axis=0)  # type: ignore[no-any-return]


def _s_add(s: Series, x: int) -> float:
    return float(s.sum()) + x


def _df_mean(df: DataFrame) -> Series:
    return df.mean()


def _np_mean_df(df: DataFrame) -> float:
    return float(np.mean(df))


def _np_mean_df_0(df: DataFrame) -> np_ndarray:
    # numpy >= 2.5 has eliminated the type checking errors
    if sys.version_info >= (3, 12):
        return np.mean(df, axis=0)
    else:  # noqa: RET505
        return np.mean(df, axis=0)  # type: ignore[no-any-return]


def test_rolling_basic() -> None:
    check(assert_type(DF.rolling(10, win_type="gaussian"), "Window[DataFrame]"), Window)
    check(assert_type(DF.rolling(10, min_periods=10), "Rolling[DataFrame]"), Rolling)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.rolling(10, axis=0)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_rolling_basic_math() -> None:
    check(assert_type(DF.rolling(10, min_periods=10).count(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).sum(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).mean(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).median(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).var(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).std(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).min(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).max(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).corr(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).cov(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).skew(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).kurt(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10, min_periods=10).sem(), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).quantile(0.5), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).rank("average"), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).rank("min"), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).rank("max"), DataFrame), DataFrame)


def test_rolling_datetime_index() -> None:
    offset_1d = to_offset("1D")
    check(assert_type(offset_1d, BaseOffset), BaseOffset)

    check(assert_type(DF_DTI.rolling("1D"), "Rolling[DataFrame]"), Rolling, DataFrame)
    check(
        assert_type(DF_DTI.rolling(offset_1d), "Rolling[DataFrame]"), Rolling, DataFrame
    )
    check(
        assert_type(S_DTI.rolling("1D"), "Rolling[Series[Any, DtypeObj]]"),
        Rolling,
        Series,
    )
    check(
        assert_type(S_DTI.rolling(offset_1d), "Rolling[Series[Any, DtypeObj]]"),
        Rolling,
        Series,
    )

    td = Timedelta("1D")
    check(assert_type(DF_DTI.rolling(td), "Rolling[DataFrame]"), Rolling, DataFrame)
    check(
        assert_type(S_DTI.rolling(td), "Rolling[Series[Any, DtypeObj]]"),
        Rolling,
        Series,
    )

    dttd = dt.timedelta(days=1)
    check(assert_type(DF_DTI.rolling(dttd), "Rolling[DataFrame]"), Rolling, DataFrame)
    check(
        assert_type(S_DTI.rolling(dttd), "Rolling[Series[Any, DtypeObj]]"),
        Rolling,
        Series,
    )


def test_rolling_apply() -> None:
    check(assert_type(DF.rolling(10).apply(np.mean), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).apply(_df_mean), DataFrame), DataFrame)
    check(
        assert_type(DF.rolling(10).apply(_np_mean_df_0, raw=True), DataFrame), DataFrame
    )
    check(
        assert_type(DF.rolling(10).apply(_np_mean_df, raw=True), DataFrame), DataFrame
    )


def test_rolling_aggregate() -> None:
    check(assert_type(DF.rolling(10).aggregate(np.mean), DataFrame), DataFrame)
    check(
        assert_type(DF.rolling(10).aggregate(["mean", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            DF.rolling(10).aggregate({"col1": "mean", "col2": np.mean}), DataFrame
        ),
        DataFrame,
    )
    check(assert_type(DF.rolling(10).agg("sum"), DataFrame), DataFrame)

    check(assert_type(DF.rolling(10).aggregate("mean"), DataFrame), DataFrame)

    check(assert_type(DF.rolling(10).aggregate(_df_mean), DataFrame), DataFrame)

    check(assert_type(DF.rolling(10).aggregate([np.mean]), DataFrame), DataFrame)
    check(
        assert_type(DF.rolling(10).aggregate([np.mean, "mean"]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            DF.rolling(10).aggregate({"col1": np.mean, "col2": "mean"}), DataFrame
        ),
        DataFrame,
    )
    check(
        assert_type(
            DF.rolling(10).aggregate({"col1": [np.mean, "mean"], "col2": "mean"}),
            DataFrame,
        ),
        DataFrame,
    )

    # Scalar names are the closed EWMAggName | RollingOnlyAggName Literal; list and
    # dict elements stay open `str`.
    check(assert_type(DF.rolling(10).agg("median"), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).agg("quantile", 0.5), DataFrame), DataFrame)

    funcs = ["sum", "mean"]
    funcs_dict = {"col1": "sum", "col2": "mean"}
    check(assert_type(DF.rolling(10).aggregate(funcs), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).aggregate(funcs_dict), DataFrame), DataFrame)

    # A callable gets a Series and the forwarded arguments, bound by its signature.
    check(assert_type(DF.rolling(10).agg(_s_add, 1), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).agg(_s_add, x=1), DataFrame), DataFrame)
    check(assert_type(DF.rolling(10).agg(lambda s: s.sum()), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.rolling(10).agg(_s_add)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.rolling(10).agg(_s_add, 1, z=1)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.rolling(10).agg("size")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.rolling(10).agg("prod")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.rolling(10).aggregate("random_func")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        S.rolling(10).agg("random_func")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.expanding().agg("random_func")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        S.expanding(10).agg("random_func")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_rolling_basic_math_series() -> None:
    check_series(
        assert_type(S.rolling(10, min_periods=10).count(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).sum(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).mean(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).median(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).var(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).std(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).min(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).max(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).corr(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).cov(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).skew(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).kurt(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10, min_periods=10).sem(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).quantile(0.5), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).rank("average"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).rank("min"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).rank("max"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )


def test_rolling_apply_series() -> None:
    check_series(
        assert_type(S.rolling(10).apply(np.mean), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).apply(_s_mean), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            S.rolling(10).apply(_np_mean_s_0, raw=True), "Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_rolling_aggregate_series() -> None:
    check_series(
        assert_type(S.rolling(10).aggregate("mean"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    check_series(
        assert_type(S.rolling(10).aggregate(_s_mean), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    check_series(
        assert_type(S.rolling(10).aggregate(np.mean), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    check(assert_type(S.rolling(10).aggregate([np.mean]), DataFrame), DataFrame)
    check(
        assert_type(S.rolling(10).aggregate([np.mean, "mean"]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            S.rolling(10).aggregate({"col1": np.mean, "col2": "mean", "col3": _s_mean}),
            DataFrame,
        ),
        DataFrame,
    )
    check_series(
        assert_type(S.rolling(10).agg("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).agg("nunique"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).agg("quantile", 0.5), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).agg(_s_add, 1), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).agg(_s_add, x=1), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.rolling(10).agg(lambda s: s.sum()), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        S.rolling(10).agg(_s_add)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        S.rolling(10).agg(_s_add, 1, z=1)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_expanding_basic_math() -> None:
    check(assert_type(DF.expanding(10).count(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).sum(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).mean(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).median(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).var(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).std(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).min(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).max(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).corr(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).cov(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).skew(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).kurt(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).sem(), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).quantile(0.5), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).rank("average"), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).rank("min"), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).rank("max"), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.expanding(10, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_expanding_apply() -> None:
    check(assert_type(DF.expanding(10).apply(np.mean), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).apply(_df_mean), DataFrame), DataFrame)
    check(
        assert_type(DF.expanding(10).apply(_np_mean_df_0, raw=True), DataFrame),
        DataFrame,
    )
    check(
        assert_type(DF.expanding(10).apply(_np_mean_df, raw=True), DataFrame), DataFrame
    )


def test_expanding_aggregate() -> None:
    check(assert_type(DF.expanding(10).aggregate(np.mean), DataFrame), DataFrame)
    check(
        assert_type(DF.expanding(10).aggregate(["mean", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            DF.expanding(10).aggregate({"col1": "mean", "col2": np.mean}), DataFrame
        ),
        DataFrame,
    )
    check(assert_type(DF.expanding(10).agg("sum"), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).agg(_s_add, 1), DataFrame), DataFrame)
    check(assert_type(DF.expanding(10).agg(_s_add, x=1), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.expanding(10).agg(_s_add)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.expanding(10).agg(_s_add, 1, z=1)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_expanding_basic_math_series() -> None:
    check_series(
        assert_type(S.expanding(10, "single").sum(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).count(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).sum(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).mean(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).median(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).var(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).std(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).min(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).max(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).corr(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).cov(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).skew(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).kurt(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).sem(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).quantile(0.5), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).rank("average"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).rank("min"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).rank("max"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        S.expanding(10, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_expanding_apply_series() -> None:
    check_series(
        assert_type(S.expanding(10).apply(np.mean), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).apply(_s_mean), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(
            S.expanding(10).apply(_np_mean_s_0, raw=True), "Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_expanding_aggregate_series() -> None:
    check_series(
        assert_type(S.expanding(10).aggregate(np.mean), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(S.expanding(10).aggregate(["mean", np.mean]), DataFrame),
        DataFrame,
    )
    check(
        assert_type(
            S.expanding(10).aggregate({"col1": "mean", "col2": np.mean}), DataFrame
        ),
        DataFrame,
    )
    check_series(
        assert_type(S.expanding(10).agg("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).agg(_s_add, 1), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.expanding(10).agg(_s_add, x=1), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    if TYPE_CHECKING_INVALID_USAGE:
        S.expanding(10).agg(_s_add)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        S.expanding(10).agg(_s_add, 1, z=1)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_ewm_basic_math() -> None:
    check(assert_type(DF.ewm(span=10).sum(), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).mean(), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).var(), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).std(), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).corr(), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).cov(), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        DF.ewm(span=10, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_ewm_times_method() -> None:
    times = Series(IDX)
    check(
        assert_type(
            DF.ewm(halflife="4D", times=times), "ExponentialMovingWindow[DataFrame]"
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            DF.ewm(halflife="4D", times=IDX.values),
            "ExponentialMovingWindow[DataFrame]",
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            DF.ewm(span=10, method="table"),
            "ExponentialMovingWindow[DataFrame]",
        ),
        ExponentialMovingWindow,
    )
    check(
        assert_type(
            DF.ewm(span=10, method="single"),
            "ExponentialMovingWindow[DataFrame]",
        ),
        ExponentialMovingWindow,
    )


def test_ewm_aggregate() -> None:
    check(assert_type(DF.ewm(span=10).agg("sum"), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).aggregate("mean"), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).aggregate(["mean", "std"]), DataFrame), DataFrame)
    check(
        assert_type(
            DF.ewm(span=10).aggregate({"col1": "mean", "col2": ["mean", "std"]}),
            DataFrame,
        ),
        DataFrame,
    )
    funcs = ["mean", "std"]
    funcs_dict = {"col1": "mean", "col2": "std"}
    check(assert_type(DF.ewm(span=10).aggregate(funcs), DataFrame), DataFrame)
    check(assert_type(DF.ewm(span=10).aggregate(funcs_dict), DataFrame), DataFrame)

    # TODO: pandas-dev/pandas#63855, see if ewm.aggregate(any callable) is implemented
    if TYPE_CHECKING_INVALID_USAGE:
        DF.ewm(span=10).aggregate(np.mean)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.ewm(span=10).aggregate(["mean", np.mean])  # type: ignore[list-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.ewm(span=10).aggregate({"col1": "mean", "col2": np.mean})  # type: ignore[dict-item] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        DF.ewm(span=10).agg("median")  # type: ignore[arg-type] # pyright: ignore[reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_ewm_basic_math_series() -> None:
    check_series(
        assert_type(S.ewm(span=10).sum(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.ewm(span=10).mean(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.ewm(span=10).var(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.ewm(span=10).std(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.ewm(span=10).corr(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.ewm(span=10).cov(), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )

    check_series(
        assert_type(
            S.ewm(10, None, None, None, 0, True, False, None, "single").mean(),
            "Series[Any, DtypeObj]",
        ),
        np.dtypes.Float64DType,
    )
    if TYPE_CHECKING_INVALID_USAGE:
        S.ewm(span=10, axis=0)  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[unknown-argument]


def test_ewm_aggregate_series() -> None:
    # TODO: pandas-dev/pandas#63855, only str function names are possible, not callable, add tests
    check_series(
        assert_type(S.ewm(span=10).agg("sum"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(S.ewm(span=10).aggregate("mean"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(assert_type(S.ewm(span=10).aggregate(["mean", "std"]), DataFrame), DataFrame)
    check(
        assert_type(
            S.ewm(span=10).aggregate({"col1": "mean", "col2": "std"}), DataFrame
        ),
        DataFrame,
    )
    funcs = ["mean", "std"]
    check(assert_type(S.ewm(span=10).aggregate(funcs), DataFrame), DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        S.ewm(span=10).aggregate(np.mean)  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        S.ewm(span=10).aggregate("random_func")  # type: ignore[call-overload] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        S.ewm(span=10).aggregate(["mean", np.mean])  # type: ignore[list-item] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]
        S.ewm(span=10).aggregate({"col1": "mean", "col2": np.mean})  # type: ignore[dict-item] # pyright: ignore[reportCallIssue, reportArgumentType] # pyrefly: ignore[no-matching-overload] # ty: ignore[no-matching-overload]


def test_rolling_step_method() -> None:
    check(
        assert_type(DF.rolling(10, step=5, method="single"), "Rolling[DataFrame]"),
        Rolling,
    )
    check(assert_type(DF.rolling(10, method="table"), "Rolling[DataFrame]"), Rolling)


def test_rolling_window() -> None:
    df_time = pd.DataFrame(
        {"B": [0, 1, 2, np.nan, 4]},
        index=[
            pd.Timestamp("20130101 09:00:00"),
            pd.Timestamp("20130101 09:00:02"),
            pd.Timestamp("20130101 09:00:03"),
            pd.Timestamp("20130101 09:00:05"),
            pd.Timestamp("20130101 09:00:06"),
        ],
    )

    indexer = FixedForwardWindowIndexer(window_size=2)
    check(
        assert_type(df_time.rolling(window=indexer, min_periods=1).sum(), DataFrame),
        DataFrame,
    )
    s = df_time.iloc[:, 0]
    check_series(
        assert_type(
            s.rolling(window=indexer, min_periods=1).sum(), "Series[Any, DtypeObj]"
        ),
        np.dtypes.Float64DType,
    )


def test_indexer_variable_offset() -> None:
    indexer = VariableOffsetWindowIndexer(index=IDX, offset=pd.offsets.BDay(1))
    bounds = check(
        assert_type(
            indexer.get_window_bounds(2, None, None),
            tuple[np_1darray_intp, np_1darray_intp],
        ),
        tuple,
    )
    for bound in bounds:
        check(assert_type(bound, np_1darray_intp), np_1darray_intp)

    bounds = check(
        assert_type(
            indexer.get_window_bounds(), tuple[np_1darray_intp, np_1darray_intp]
        ),
        tuple,
    )
    for bound in bounds:
        check(assert_type(bound, np_1darray_intp), np_1darray_intp)


def test_indexer_fixed_forward() -> None:
    indexer = FixedForwardWindowIndexer([1, float("nan")], 2)
    bounds = check(
        assert_type(
            indexer.get_window_bounds(2, None, None),
            tuple[np_1darray_intp, np_1darray_intp],
        ),
        tuple,
    )
    for bound in bounds:
        check(assert_type(bound, np_1darray_intp), np_1darray_intp)

    bounds = check(
        assert_type(
            indexer.get_window_bounds(), tuple[np_1darray_intp, np_1darray_intp]
        ),
        tuple,
    )
    for bound in bounds:
        check(assert_type(bound, np_1darray_intp), np_1darray_intp)


def test_groupby_kurt() -> None:
    """Test groupby.transform/agg with `kurt`."""
    check(
        assert_type(DF.groupby("col1").transform("kurt"), DataFrame),
        DataFrame,
    )
    check_series(
        assert_type(S.groupby(S).transform("kurt"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
    check(
        assert_type(DF.groupby("col1").agg("kurt"), DataFrame),
        DataFrame,
    )
    check_series(
        assert_type(S.groupby(S).agg("kurt"), "Series[Any, DtypeObj]"),
        np.dtypes.Float64DType,
    )
