from typing import (
    Any,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check_series,
    check_series_elements,
)


@pytest.fixture
def left_i() -> pd.Series:
    """Left operand"""
    lo = pd.DataFrame({"a": [1, 2, 3]})["a"]
    return check_series(
        assert_type(lo, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )


def test_mul_py_scalar(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j

    check_series(
        assert_type(left_i * b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i * c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(b * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(left_i.mul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.mul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.rmul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rmul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_mul_py_sequence(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * Python native sequences"""
    b, i, f, c = [True, False, True], [2, 3, 5], [1.0, 2.0, 3.0], [1j, 1j, 4j]

    check_series(
        assert_type(left_i * b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i * c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(b * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(left_i.mul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.mul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.rmul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rmul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_mul_numpy_array(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)

    check_series(
        assert_type(left_i * b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i * c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__rmul__` cannot override. At runtime, they return
    # `Series`.
    # microsoft/pyright#10924
    # https://github.com/pandas-dev/pandas-stubs/issues/1781
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            b * left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            i * left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            f * left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            c * left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.mul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.mul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.rmul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rmul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_mul_numpy_scalar(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * numpy scalars"""
    b, i, f, c = np.bool_(True), np.int64(2), np.float64(1.5), np.complex128(1j)

    check_series(
        assert_type(left_i * b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i * c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(b * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(left_i.mul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.mul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.rmul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rmul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_mul_numpy_sequence(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * sequences of numpy scalars"""
    b = [np.bool_(True), np.bool_(False), np.bool_(True)]
    i = [np.int64(2), np.int64(3), np.int64(5)]
    f = [np.float64(1.0), np.float64(2.0), np.float64(3.0)]
    c = [np.complex128(1j), np.complex128(1j), np.complex128(4j)]

    check_series(
        assert_type(left_i * b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i * c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(b * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(left_i.mul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.mul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.rmul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rmul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_mul_pd_index(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * pandas Indexes"""
    a = pd.MultiIndex.from_tuples([(1,), (2,), (3,)]).levels[0]
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])

    assert_type(
        check_series_elements(left_i * a, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i * b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i * c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(a * left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(b * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c * left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(left_i.mul(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.mul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.mul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    assert_type(
        check_series_elements(left_i.rmul(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.rmul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rmul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_mul_pd_series(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * pandas Series"""
    a = pd.DataFrame({"a": [1, 2, 3]})["a"]
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])

    assert_type(
        check_series_elements(left_i * a, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i * b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i * f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i * c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(a * left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(b * left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(i * left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(f * left_i, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(c * left_i, np.dtypes.Complex128DType),
        "pd.Series[Any, DtypeObj]",
    )

    assert_type(
        check_series_elements(left_i.mul(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.mul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.mul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.mul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    assert_type(
        check_series_elements(left_i.rmul(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.rmul(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.rmul(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.rmul(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_mul_str_py_str(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * Python str"""
    s = "abc"

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left_i * s  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _1 = s * left_i  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        left_i.mul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rmul(s)  # type: ignore[arg-type] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]


def test_mul_py_dict(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) * Python dict"""
    d = {"a": np.array([1, 2, 3])}

    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left_i * d  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        _1 = d * left_i  # type: ignore[operator] # pyright:ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation]
        left_i.mul(d)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
        left_i.rmul(d)  # type: ignore[call-overload] # pyright: ignore[reportArgumentType,reportCallIssue] # pyrefly: ignore[no-matching-overload]
