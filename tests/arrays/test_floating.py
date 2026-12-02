from collections import UserList
from collections.abc import (
    Callable,
    Iterator,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    Any,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.core.arrays.floating import (
    FloatingArray,
    FloatingDtype,
)
import pytest

from pandas._libs.missing import NAType

from tests import (
    check,
    exception_on_platform,
)
from tests._typing import (
    PandasFloatDtypeArg,
    np_1darray,
)
from tests.dtypes import PANDAS_FLOAT_ARGS
from tests.utils import powerset


@pytest.mark.parametrize("typ", [list, tuple, UserList])
@pytest.mark.parametrize("data", list(powerset([1.15, np.float32(-2.3)], 1)))
@pytest.mark.parametrize("missing_values", list(powerset([np.nan, None, pd.NA])))
def test_construction_sequence(
    data: tuple[float | np.floating, ...],
    missing_values: tuple[Any, ...],
    typ: Callable[[Sequence[Any]], Sequence[Any]],
) -> None:
    check(pd.array(typ([*data, *missing_values])), FloatingArray)
    check(pd.array(typ([-3.2, *data, *missing_values])), FloatingArray)
    check(pd.array(typ([np.float16(-2e-4), *data, *missing_values])), FloatingArray)

    if TYPE_CHECKING:
        assert_type(pd.array([0.1, 1.2]), FloatingArray)
        assert_type(pd.array([np.float64(0.1), np.float64(1.2)]), FloatingArray)

        assert_type(pd.array([1.1, np.float16(2.3)]), FloatingArray)

        assert_type(pd.array([5.8, np.float32(9.8), np.nan]), FloatingArray)
        assert_type(pd.array([7.6, np.float64(5.4), None]), FloatingArray)
        assert_type(pd.array([3.2, -np.float16(0.1), pd.NA]), FloatingArray)

        assert_type(pd.array([-2.3, np.float32(4.5), None, pd.NA]), FloatingArray)
        assert_type(pd.array([6.7, -np.float64(8.9), np.nan, pd.NA]), FloatingArray)
        assert_type(pd.array([-0.1, -np.float16(2.3), np.nan, None]), FloatingArray)

        assert_type(pd.array([4.5, np.float32(0), np.nan, None, pd.NA]), FloatingArray)

        assert_type(pd.array((0.0, np.float64(2.3e10))), FloatingArray)
        assert_type(pd.array((-3.5e64, np.float64(7.2), pd.NA)), FloatingArray)

        assert_type(pd.array(UserList([8.1, np.float32(9.2)])), FloatingArray)


@pytest.mark.parametrize("typ", [list, tuple, UserList])
@pytest.mark.parametrize("data", [(), (np.nan,)])
def test_construction_sequence_nan(
    data: tuple[Any, ...], typ: Callable[[Sequence[Any]], Sequence[Any]]
) -> None:
    # can't use assert_type as mypy sees the result as Any while pyright matches to FloatingArray
    # TODO: zubanls/zuban#695
    check(assert_type(pd.array(typ(data)), FloatingArray), FloatingArray)  # type: ignore[assert-type] # pyrefly: ignore[assert-type] # zuban: ignore[misc]

    if TYPE_CHECKING:
        assert_type(pd.array([]), FloatingArray)
        assert_type(pd.array([np.nan]), FloatingArray)

        assert_type(pd.array(()), FloatingArray)
        assert_type(pd.array((np.nan,)), FloatingArray)

        assert_type(pd.array(UserList()), FloatingArray)
        assert_type(pd.array(UserList([np.nan])), FloatingArray)


def test_construction_array_like() -> None:
    np_arr = np.array([1.0, np.float16(1)], np.float32)
    check(assert_type(pd.array(np_arr), FloatingArray), FloatingArray)

    check(
        assert_type(pd.array(pd.array([1.0, np.float32(1)])), FloatingArray),
        FloatingArray,
    )


@pytest.mark.parametrize(("dtype", "target_dtype"), PANDAS_FLOAT_ARGS.items(), ids=repr)
def test_construction_dtype(dtype: PandasFloatDtypeArg, target_dtype: type) -> None:
    exc = exception_on_platform(dtype)
    if exc:
        with pytest.raises(exc, match=rf"data type {dtype!r} not understood"):
            assert_type(pd.array([1.0], dtype), FloatingArray)
    else:
        check(
            assert_type(pd.array([1.0], dtype), FloatingArray),
            FloatingArray,
            target_dtype,
        )

    if TYPE_CHECKING:
        # pandas Float32
        assert_type(pd.array([1.0], pd.Float32Dtype()), FloatingArray)
        assert_type(pd.array([1.0], "Float32"), FloatingArray)
        # pandas Float64
        assert_type(pd.array([1.0], pd.Float64Dtype()), FloatingArray)
        assert_type(pd.array([1.0], "Float64"), FloatingArray)


def test_dtype() -> None:
    check(assert_type(pd.array([1.0]).dtype, FloatingDtype), pd.Float64Dtype)

    check(assert_type(pd.array([1.0], "Float32").dtype, FloatingDtype), pd.Float32Dtype)
    check(assert_type(pd.array([1.0], "Float64").dtype, FloatingDtype), pd.Float64Dtype)


def test_dunder_methods() -> None:
    arr = pd.array([1.1])
    check(assert_type(arr.__iter__(), Iterator[float]), Iterator)
    check(assert_type(next(iter(arr)), float), float)


def test_construct_array_type() -> None:
    """Test the constructor_array_type method."""
    assert (
        assert_type(
            pd.array([-1.0453]).dtype.construct_array_type(), type[FloatingArray]
        )
        is FloatingArray
    )


def test_item() -> None:
    check(assert_type(pd.array([1.0]).item(), np.floating | NAType), np.float64)
    check(
        assert_type(pd.array([1.0], "Float32").item(0), np.floating | NAType),
        np.float32,
    )
    check(assert_type(pd.array([None], "Float64").item(), np.floating | NAType), NAType)


def test_floating_array() -> None:
    """Test __array__ method for FloatingArray."""
    arr = FloatingArray(np.array([1.0, 2.0]), np.array([False, False]))
    check(assert_type(arr.__array__(), np_1darray), np_1darray, np.float64)
    check(
        assert_type(arr.__array__(dtype=np.float64), np_1darray), np_1darray, np.float64
    )
