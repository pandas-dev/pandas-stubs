from __future__ import annotations

import datetime as dt
from typing import (
    assert_type,
    cast,
)

import numpy as np
import numpy.typing as npt
import pandas as pd

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)


def test_types_element_wise_arithmetic() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    df2 = pd.DataFrame(data={"col1": [10, 20], "col3": [3, 4]})

    check(assert_type(df + df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.add(df2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df - df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.sub(df2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df * df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mul(df2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df / df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.div(df2, fill_value=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df / [2, 2], pd.DataFrame), pd.DataFrame)
    check(assert_type(df.div([2, 2], fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df // df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.floordiv(df2, fill_value=0), pd.DataFrame), pd.DataFrame)
    check(assert_type(df // [2, 2], pd.DataFrame), pd.DataFrame)
    check(assert_type(df.floordiv([2, 2], fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df % df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mod(df2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df2**df, pd.DataFrame), pd.DataFrame)
    check(assert_type(df2.pow(df, fill_value=0), pd.DataFrame), pd.DataFrame)

    # divmod operation was added in 1.2.0 https://pandas.pydata.org/docs/whatsnew/v1.2.0.html
    check(
        assert_type(divmod(df, df2), tuple[pd.DataFrame, pd.DataFrame]),
        tuple,
        pd.DataFrame,
    )
    check(
        assert_type(df.__divmod__(df2), tuple[pd.DataFrame, pd.DataFrame]),
        tuple,
        pd.DataFrame,
    )
    check(
        assert_type(df.__rdivmod__(df2), tuple[pd.DataFrame, pd.DataFrame]),
        tuple,
        pd.DataFrame,
    )


def test_types_scalar_arithmetic() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})

    check(assert_type(df + 1, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.add(1, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df - 1, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.sub(1, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df * 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mul(2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df / 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.div(2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df // 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.floordiv(2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df % 2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mod(2, fill_value=0), pd.DataFrame), pd.DataFrame)

    check(assert_type(df**2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df**0, pd.DataFrame), pd.DataFrame)
    check(assert_type(df**0.213, pd.DataFrame), pd.DataFrame)
    check(assert_type(df.pow(0.5), pd.DataFrame), pd.DataFrame)


def test_types_array_division() -> None:
    df = pd.DataFrame(data={"col1": [2, 1], "col2": [3, 4]})
    arr = np.array([1, 2], np.int64)
    idx = pd.Index([1, 2])

    check(assert_type(df / arr, pd.DataFrame), pd.DataFrame)
    check(assert_type(df // arr, pd.DataFrame), pd.DataFrame)
    check(assert_type(df / idx, pd.DataFrame), pd.DataFrame)
    check(assert_type(df // idx, pd.DataFrame), pd.DataFrame)
    check(assert_type(idx / df, pd.DataFrame), pd.DataFrame)
    check(assert_type(idx // df, pd.DataFrame), pd.DataFrame)
    check(assert_type(df / 1j, pd.DataFrame), pd.DataFrame)
    check(assert_type(1j / df, pd.DataFrame), pd.DataFrame)

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = df // ["a", "b"]  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = df // 1j  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_types_timedelta_division() -> None:
    df = pd.DataFrame(data={"col1": pd.to_timedelta(["1h", "2h"])})
    td = pd.Timedelta("1h")
    pytd = dt.timedelta(hours=1)
    nptd = np.timedelta64(1, "h")

    check(assert_type(df / td, pd.DataFrame), pd.DataFrame)
    check(assert_type(td / df, pd.DataFrame), pd.DataFrame)
    check(assert_type(df // td, pd.DataFrame), pd.DataFrame)
    check(assert_type(td // df, pd.DataFrame), pd.DataFrame)

    check(assert_type(df / pytd, pd.DataFrame), pd.DataFrame)
    check(assert_type(pytd / df, pd.DataFrame), pd.DataFrame)
    check(assert_type(df // pytd, pd.DataFrame), pd.DataFrame)
    check(assert_type(pytd // df, pd.DataFrame), pd.DataFrame)

    check(assert_type(df / nptd, pd.DataFrame), pd.DataFrame)
    check(assert_type(nptd / df, pd.DataFrame), pd.DataFrame)
    check(assert_type(df // nptd, pd.DataFrame), pd.DataFrame)
    check(assert_type(nptd // df, pd.DataFrame), pd.DataFrame)

    check(assert_type(df.div(td), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.div(pytd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.div(nptd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rdiv(td), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rdiv(pytd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rdiv(nptd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.floordiv(td), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.floordiv(pytd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.floordiv(nptd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rfloordiv(td), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rfloordiv(pytd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rfloordiv(nptd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mod(td), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mod(pytd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.mod(nptd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rmod(td), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rmod(pytd), pd.DataFrame), pd.DataFrame)
    check(assert_type(df.rmod(nptd), pd.DataFrame), pd.DataFrame)


def test_types_dot() -> None:
    df1 = pd.DataFrame([[0, 1, -2, -1], [1, 1, 1, 1]])
    df2 = pd.DataFrame([[0, 1], [1, 2], [-1, -1], [2, 0]])
    s1 = pd.Series([1, 1, 2, 1])
    # erased shape types
    n1_nd = cast("npt.NDArray[np.float64]", np.ones((4, 2)))  # noqa: TID251
    n2_nd = cast("npt.NDArray[np.float64]", np.ones(4))  # noqa: TID251
    n3_nd = cast("npt.NDArray[np.float64]", np.ones(2))  # noqa: TID251

    check(assert_type(df1 @ df2, pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.dot(df2), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1 @ np.eye(4), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1 @ np.ones(4), pd.Series), pd.Series)
    check(assert_type(df1.dot(np.eye(4)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.dot(np.ones(4)), pd.Series), pd.Series)
    check(assert_type(df1.dot(pd.array([1, 3, 3, 7])), pd.Series), pd.Series)
    check(assert_type(df1 @ s1, pd.Series), pd.Series)
    check(assert_type(s1 @ df2, pd.Series), pd.Series)
    check(
        assert_type(df1 @ [[0, 0], [0, 1], [1, 0], [1, 1]], pd.DataFrame), pd.DataFrame
    )
    check(assert_type(df1 @ [1, 2, 3, 4], pd.Series), pd.Series)
    check(assert_type([[1, 0], [0, 1]] @ df1, pd.DataFrame), pd.DataFrame)
    check(assert_type([1, 2] @ df1, pd.Series), pd.Series)
    check(assert_type(df1.__rmatmul__(np.eye(2)), pd.DataFrame), pd.DataFrame)
    check(assert_type(df1.__rmatmul__(np.ones(2)), pd.Series), pd.Series)
    check(assert_type(df1.__rmatmul__(s1[:2]), pd.Series), pd.Series)
    check(assert_type(df1.dot(s1), pd.Series), pd.Series)

    # pyrefly / ty infer `Unknown` and zuban infers `Any` (pyrefly-org/pyrefly#4910, astral-sh/ty#665)
    # mypy / pyright use the 1st overload (python/mypy#15630, microsoft/pyright#10232)
    check(
        # pyrefly:ignore[assert-type]
        assert_type(  # zuban: ignore[assert-type]
            df1 @ n1_nd, pd.DataFrame | pd.Series
        ),  # ty:ignore[type-assertion-failure]
        pd.DataFrame,
    )
    check(
        # pyrefly:ignore[assert-type]
        assert_type(  # zuban: ignore[assert-type]
            df1.dot(n1_nd), pd.DataFrame | pd.Series
        ),  # ty:ignore[type-assertion-failure]
        pd.DataFrame,
    )
    check(
        # pyrefly:ignore[assert-type]
        assert_type(  # zuban: ignore[assert-type]
            df1.__rmatmul__(n1_nd), pd.DataFrame | pd.Series
        ),  # ty:ignore[type-assertion-failure]
        pd.DataFrame,
    )
    check(
        # pyrefly:ignore[assert-type]
        assert_type(  # zuban: ignore[assert-type]
            df1 @ n2_nd, pd.DataFrame | pd.Series
        ),  # ty:ignore[type-assertion-failure]
        pd.Series,
    )
    check(
        # pyrefly:ignore[assert-type]
        assert_type(  # zuban: ignore[assert-type]
            df1.dot(n2_nd), pd.DataFrame | pd.Series
        ),  # ty:ignore[type-assertion-failure]
        pd.Series,
    )
    check(
        # pyrefly:ignore[assert-type]
        assert_type(  # zuban: ignore[assert-type]
            df1.__rmatmul__(n3_nd), pd.DataFrame | pd.Series
        ),  # ty:ignore[type-assertion-failure]
        pd.Series,
    )

    list_like = [[0, 1], [1, 2], [-1, -1], [2, 0]]
    check(assert_type(df1.dot(list_like), pd.DataFrame), pd.DataFrame)
    time = pd.DataFrame({"HH": [1, 2, 3], "MM": [4, 5, 6]})
    seconds = time.dot([3600, 60])
    check(assert_type(seconds, pd.Series), pd.Series)
