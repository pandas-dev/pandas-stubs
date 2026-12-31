from typing import (
    TYPE_CHECKING,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import (
    check,
    check_series,
    exception_on_platform,
)
from tests._typing import FloatDtypeArg
from tests.dtypes import ASTYPE_FLOAT_ARGS


def test_nullable_float_scalar_arithmetic() -> None:
    s = pd.Series([2.0, None], dtype="Float32")
    check(assert_type((s + 0.5).dtype, pd.Float32Dtype), pd.Float32Dtype)
    check(assert_type((1 - s).dtype, pd.Float32Dtype), pd.Float32Dtype)
    check(assert_type(s.mul(2).dtype, pd.Float32Dtype), pd.Float32Dtype)
    check(assert_type((s / 2).dtype, pd.Float32Dtype), pd.Float32Dtype)
    check(assert_type((0.5 / s).dtype, pd.Float32Dtype), pd.Float32Dtype)


def test_constructor() -> None:
    check_series(
        assert_type(pd.Series([1.0]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(pd.Series([1.0, np.float64(1)]), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(
            pd.Series(np.array([1.0], np.float64)), "pd.Series[float, DtypeObj]"
        ),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(pd.Series(pd.array([1.0])), "pd.Series[float, DtypeObj]"),
        pd.Float64Dtype,
        np.floating,
    )
    check_series(
        assert_type(pd.Series(pd.Index([1.0])), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )
    check_series(
        assert_type(pd.Series(pd.Series([1.0])), "pd.Series[float, DtypeObj]"),
        np.dtypes.Float64DType,
        np.floating,
    )


@pytest.mark.parametrize(("dtype", "target_dtype"), ASTYPE_FLOAT_ARGS.items())
def test_constructor_dtype(dtype: FloatDtypeArg, target_dtype: type) -> None:
    exc = exception_on_platform(dtype)
    if exc:
        with pytest.raises(exc, match=rf"data type {dtype!r} not understood"):
            assert_type(pd.Series([1.0], dtype=dtype), "pd.Series[float, DtypeObj]")
    else:
        check_series(
            pd.Series([1.0], dtype=dtype),
            pd.api.types.pandas_dtype(dtype),
            target_dtype,
        )

    if TYPE_CHECKING:
        # python float
        assert_type(pd.Series([1.0], dtype=float), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="float"), "pd.Series[float, DtypeObj]")
        # pandas Float32
        assert_type(pd.Series([1.0], dtype=pd.Float32Dtype()).dtype, pd.Float32Dtype)
        assert_type(pd.Series([1.0], dtype="Float32").dtype, pd.Float32Dtype)
        # pandas Float64
        assert_type(pd.Series([1.0], dtype=pd.Float64Dtype()).dtype, pd.Float64Dtype)
        assert_type(pd.Series([1.0], dtype="Float64").dtype, pd.Float64Dtype)
        # numpy float16
        assert_type(pd.Series([1.0], dtype=np.half), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="half"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="float16"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="e"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="f2"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="<f2"), "pd.Series[float, DtypeObj]")
        # numpy float32
        assert_type(pd.Series([1.0], dtype=np.single), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="single"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="float32"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="f"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="f4"), "pd.Series[float, DtypeObj]")
        # numpy float64
        assert_type(pd.Series([1.0], dtype=np.double), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="double"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="float64"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="d"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="f8"), "pd.Series[float, DtypeObj]")
        # numpy float128
        assert_type(pd.Series([1.0], dtype=np.longdouble), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="longdouble"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="float128"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="g"), "pd.Series[float, DtypeObj]")
        assert_type(pd.Series([1.0], dtype="f16"), "pd.Series[float, DtypeObj]")
        # pyarrow float16
        assert_type(
            pd.Series([1.0], dtype="float16[pyarrow]"), "pd.Series[float, DtypeObj]"
        )
        # pyarrow float32
        assert_type(
            pd.Series([1.0], dtype="float32[pyarrow]"), "pd.Series[float, DtypeObj]"
        )
        assert_type(
            pd.Series([1.0], dtype="float[pyarrow]"), "pd.Series[float, DtypeObj]"
        )
        # pyarrow float64
        assert_type(
            pd.Series([1.0], dtype="float64[pyarrow]"), "pd.Series[float, DtypeObj]"
        )
        assert_type(
            pd.Series([1.0], dtype="double[pyarrow]"), "pd.Series[float, DtypeObj]"
        )


@pytest.mark.parametrize(
    ("cast_arg", "target_type"), ASTYPE_FLOAT_ARGS.items(), ids=repr
)
def test_astype_float(cast_arg: FloatDtypeArg, target_type: type) -> None:
    s = pd.Series([1, 2, 3])

    if exception_on_platform(cast_arg):
        with pytest.raises(TypeError, match=rf"data type {cast_arg!r} not understood"):
            assert_type(s.astype(cast_arg), "pd.Series[float, DtypeObj]")
    else:
        check_series(
            s.astype(cast_arg), pd.api.types.pandas_dtype(cast_arg), target_type
        )

    if TYPE_CHECKING:
        # python float
        assert_type(s.astype(float), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("float"), "pd.Series[float, DtypeObj]")
        # pandas Float32
        assert_type(s.astype(pd.Float32Dtype()).dtype, pd.Float32Dtype)
        assert_type(s.astype("Float32").dtype, pd.Float32Dtype)
        # pandas Float64
        assert_type(s.astype(pd.Float64Dtype()).dtype, pd.Float64Dtype)
        assert_type(s.astype("Float64").dtype, pd.Float64Dtype)
        # numpy float16
        assert_type(s.astype(np.half), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("half"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("float16"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("e"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("f2"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("<f2"), "pd.Series[float, DtypeObj]")
        # numpy float32
        assert_type(s.astype(np.single), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("single"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("float32"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("f"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("f4"), "pd.Series[float, DtypeObj]")
        # numpy float64
        assert_type(s.astype(np.double), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("double"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("float64"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("d"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("f8"), "pd.Series[float, DtypeObj]")
        # numpy float128
        assert_type(s.astype(np.longdouble), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("longdouble"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("float128"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("g"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("f16"), "pd.Series[float, DtypeObj]")
        # pyarrow float16
        assert_type(s.astype("float16[pyarrow]"), "pd.Series[float, DtypeObj]")
        # pyarrow float32
        assert_type(s.astype("float32[pyarrow]"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("float[pyarrow]"), "pd.Series[float, DtypeObj]")
        # pyarrow float64
        assert_type(s.astype("float64[pyarrow]"), "pd.Series[float, DtypeObj]")
        assert_type(s.astype("double[pyarrow]"), "pd.Series[float, DtypeObj]")
