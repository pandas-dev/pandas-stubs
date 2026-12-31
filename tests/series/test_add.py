from typing import (
    Any,
    assert_type,
    cast,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import (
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


def test_add_i_py_scalar(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) + Python native scalars"""
    b, i, f, c = True, 1, 1.0, 1j

    check_series(
        assert_type(left_i + b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i + c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(b + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    check_series(
        assert_type(left_i.add(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.add(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.radd(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.radd(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_add_i_py_sequence(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) + Python native sequences"""
    # mypy believe it is already list[Any], whereas pyright gives list[bool | int | complex]
    a = cast(list[Any], [True, 3, 5j])  # type: ignore[redundant-cast]
    b = [True, False, True]
    i = [2, 3, 5]
    f = [1.0, 2.0, 3.0]
    c = [1j, 1j, 4j]

    assert_type(
        check_series_elements(left_i + a, np.dtypes.ObjectDType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i + b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i + c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(a + left_i, np.dtypes.ObjectDType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(b + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(left_i.add(a), np.dtypes.ObjectDType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.add(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.add(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    assert_type(
        check_series_elements(left_i.radd(a), np.dtypes.ObjectDType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.radd(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.radd(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_add_i_numpy_array(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) + numpy arrays"""
    b = np.array([True, False, True], np.bool_)
    i = np.array([2, 3, 5], np.int64)
    f = np.array([1.0, 2.0, 3.0], np.float64)
    c = np.array([1.1j, 2.2j, 4.1j], np.complex128)

    check_series(
        assert_type(left_i + b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i + c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    # `numpy` typing gives the corresponding `ndarray`s in the static type
    # checking, where our `__radd__` cannot override. At runtime, they return
    # `Series`.
    # microsoft/pyright#10924
    # https://github.com/pandas-dev/pandas-stubs/issues/1781
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            b + left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            i + left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Int64DType,
    )
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            f + left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Float64DType,
    )
    check_series(
        assert_type(  # pyrefly: ignore[assert-type]
            c + left_i, Any  # pyright: ignore[reportAssertTypeFailure]
        ),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.add(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.add(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    check_series(
        assert_type(left_i.radd(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.radd(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_add_i_pd_index(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) + pandas Indexes"""
    a = pd.MultiIndex.from_tuples([(1,), (2,), (3,)]).levels[0]
    b = pd.Index([True, False, True])
    i = pd.Index([2, 3, 5])
    f = pd.Index([1.0, 2.0, 3.0])
    c = pd.Index([1.1j, 2.2j, 4.1j])

    assert_type(
        check_series_elements(left_i + a, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i + b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i + c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(a + left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(b + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(i + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(f + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(c + left_i, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(left_i.add(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.add(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.add(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    assert_type(
        check_series_elements(left_i.radd(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.radd(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.radd(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_add_i_pd_series(left_i: pd.Series) -> None:
    """Test pd.Series[Any] (int) + pandas Series"""
    a = pd.DataFrame({"a": [1, 2, 3]})["a"]
    b = pd.Series([True, False, True])
    i = pd.Series([2, 3, 5])
    f = pd.Series([1.0, 2.0, 3.0])
    c = pd.Series([1.1j, 2.2j, 4.1j])

    assert_type(
        check_series_elements(left_i + a, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i + b, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + i, "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i + f, "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i + c, "pd.Series[Any, DtypeObj]"), np.dtypes.Complex128DType
    )

    assert_type(
        check_series_elements(a + left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(b + left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(i + left_i, np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(f + left_i, np.dtypes.Float64DType),
        "pd.Series[Any, DtypeObj]",
    )
    assert_type(
        check_series_elements(c + left_i, np.dtypes.Complex128DType),
        "pd.Series[Any, DtypeObj]",
    )

    assert_type(
        check_series_elements(left_i.add(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.add(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.add(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.add(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )

    assert_type(
        check_series_elements(left_i.radd(a), np.dtypes.Int64DType),
        "pd.Series[Any, DtypeObj]",
    )
    check_series(
        assert_type(left_i.radd(b), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(i), "pd.Series[Any, DtypeObj]"), np.dtypes.Int64DType
    )
    check_series(
        assert_type(left_i.radd(f), "pd.Series[Any, DtypeObj]"), np.dtypes.Float64DType
    )
    check_series(
        assert_type(left_i.radd(c), "pd.Series[Any, DtypeObj]"),
        np.dtypes.Complex128DType,
    )


def test_series_add_str() -> None:
    """Test Series.__add__ with Series[Any]."""
    df = pd.DataFrame({0: ["a", "b"]})
    sr = df[0]

    check_series(
        assert_type(sr + "c1", "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check_series(
        assert_type("c1" + sr, "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check_series(
        assert_type(sr.add("c1"), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
    check_series(
        assert_type(sr.radd("c1"), "pd.Series[str, DtypeObj]"), pd.StringDtype, str
    )
