from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    assert_type,
)

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import (
    LINUX,
    MAC,
    check,
    check_series,
)
from tests._typing import IntDtypeArg
from tests.dtypes import (
    ASTYPE_INT_ARGS,
    ASTYPE_UINT_ARGS,
)


def test_nullable_int_with_plain_series() -> None:
    s = pd.Series([1, None], dtype="Int64")
    other = pd.Series([2, 3])
    cond = s.notna()
    check(assert_type(s.where(cond, other).dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(s.mask(cond, lambda _: other).iloc[0], int), np.int64)
    check(assert_type(s.replace(other).dtype, pd.Int64Dtype), pd.Int64Dtype)


def test_nullable_int() -> None:
    nullable = pd.Series([1, pd.NA], dtype="Int64")
    check_series(
        assert_type(nullable, "pd.Series[int, pd.Int64Dtype]"), pd.Int64Dtype, np.int64
    )
    check(assert_type(nullable.dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type((nullable / 2).dtype, pd.Float64Dtype), pd.Float64Dtype)
    check(assert_type(nullable.iloc[0], int), np.int64)
    plain = pd.Series([1, 2], dtype="int64")
    check_series(
        assert_type(plain, "pd.Series[int, DtypeObj]"), np.dtypes.Int64DType, np.int64
    )
    check(assert_type(plain.astype("Int64").dtypes, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(pd.Series(["1"], dtype="Int64").iloc[0], int), np.int64)
    check(assert_type(pd.Series(dtype="Int64").dtype, pd.Int64Dtype), pd.Int64Dtype)
    check_series(
        assert_type(plain.astype("Int64", errors="ignore"), "pd.Series[int, DtypeObj]"),
        pd.Int64Dtype,
    )

    if TYPE_CHECKING:
        assert_type(pd.Series([1], dtype="Int8").dtype, pd.Int8Dtype)
        assert_type(pd.Series([1], None, pd.Int8Dtype()).dtype, pd.Int8Dtype)
        assert_type(pd.Series([1], dtype="Int16").dtype, pd.Int16Dtype)
        assert_type(pd.Series([1], None, pd.Int16Dtype()).dtype, pd.Int16Dtype)
        assert_type(pd.Series([1], dtype="Int32").dtype, pd.Int32Dtype)
        assert_type(pd.Series([1], None, pd.Int32Dtype()).dtype, pd.Int32Dtype)
        assert_type(pd.Series([1], None, pd.Int64Dtype()).dtype, pd.Int64Dtype)
        assert_type(pd.Series([1], dtype="UInt8").dtype, pd.UInt8Dtype)
        assert_type(pd.Series([1], None, pd.UInt8Dtype()).dtype, pd.UInt8Dtype)
        assert_type(pd.Series([1], dtype="UInt16").dtype, pd.UInt16Dtype)
        assert_type(pd.Series([1], None, pd.UInt16Dtype()).dtype, pd.UInt16Dtype)
        assert_type(pd.Series([1], dtype="UInt32").dtype, pd.UInt32Dtype)
        assert_type(pd.Series([1], None, pd.UInt32Dtype()).dtype, pd.UInt32Dtype)
        assert_type(pd.Series([1], dtype="UInt64").dtype, pd.UInt64Dtype)
        assert_type(pd.Series([1], None, pd.UInt64Dtype()).dtype, pd.UInt64Dtype)


def test_nullable_int_scalar_arithmetic() -> None:
    signed = pd.Series([2, None], dtype="Int8")
    check(assert_type((signed + 1).dtype, pd.Int8Dtype), pd.Int8Dtype)
    check(assert_type((4 - signed).dtype, pd.Int8Dtype), pd.Int8Dtype)
    check(assert_type(signed.sub(1).dtype, pd.Int8Dtype), pd.Int8Dtype)
    check(assert_type((signed * 2).dtype, pd.Int8Dtype), pd.Int8Dtype)

    check(assert_type((signed & 1).dtype, pd.Int8Dtype), pd.Int8Dtype)
    check(assert_type((~signed).dtype, pd.Int8Dtype), pd.Int8Dtype)
    check(assert_type((signed + 0.5).dtype, pd.Float64Dtype), pd.Float64Dtype)
    check(assert_type((signed % 1.5).dtype, pd.Float64Dtype), pd.Float64Dtype)
    check(assert_type((2.5**signed).dtype, pd.Float64Dtype), pd.Float64Dtype)
    check(assert_type(signed.floordiv(1.5).dtype, pd.Float64Dtype), pd.Float64Dtype)

    unsigned = signed.astype("UInt16")
    check(assert_type((2 * unsigned).dtype, pd.UInt16Dtype), pd.UInt16Dtype)
    check(assert_type((unsigned // 2).dtype, pd.UInt16Dtype), pd.UInt16Dtype)
    check(assert_type((4 // unsigned).dtype, pd.UInt16Dtype), pd.UInt16Dtype)


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_INT_ARGS.items(), ids=repr)
def test_astype_int(cast_arg: IntDtypeArg, target_type: type) -> None:
    s = pd.Series([1, 2, 3])

    s_astype = s.astype(cast_arg)
    if (LINUX or MAC) and cast_arg in {np.longlong, "longlong", "q"}:
        # TODO: pandas-dev/pandas#54252 longlong is bugged on Linux and Mac
        msg = rf"Expected type '{target_type}' but got '{type(s_astype.iloc[0])}'"
        with pytest.raises(RuntimeError, match=msg):
            check_series(s_astype, pd.api.types.pandas_dtype(cast_arg), target_type)
    else:
        check_series(s_astype, pd.api.types.pandas_dtype(cast_arg), target_type)

    if TYPE_CHECKING:
        # python int
        assert_type(s.astype(int), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int"), "pd.Series[int, DtypeObj]")
        # pandas Int8
        assert_type(s.astype(pd.Int8Dtype()).dtype, pd.Int8Dtype)
        assert_type(s.astype("Int8").dtype, pd.Int8Dtype)
        # pandas Int16
        assert_type(s.astype(pd.Int16Dtype()).dtype, pd.Int16Dtype)
        assert_type(s.astype("Int16").dtype, pd.Int16Dtype)
        # pandas Int32
        assert_type(s.astype(pd.Int32Dtype()).dtype, pd.Int32Dtype)
        assert_type(s.astype("Int32").dtype, pd.Int32Dtype)
        # pandas Int64
        assert_type(s.astype(pd.Int64Dtype()).dtype, pd.Int64Dtype)
        assert_type(s.astype("Int64").dtype, pd.Int64Dtype)
        # numpy int8
        assert_type(s.astype(np.byte), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("byte"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int8"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("b"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("i1"), "pd.Series[int, DtypeObj]")
        # numpy int16
        assert_type(s.astype(np.short), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("short"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int16"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("h"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("i2"), "pd.Series[int, DtypeObj]")
        # numpy int32
        assert_type(s.astype(np.intc), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("intc"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int32"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("i"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("i4"), "pd.Series[int, DtypeObj]")
        # numpy int64
        assert_type(s.astype(np.int_), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int_"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int64"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("long"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("l"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("i8"), "pd.Series[int, DtypeObj]")
        # numpy signed pointer
        assert_type(s.astype(np.intp), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("intp"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("p"), "pd.Series[int, DtypeObj]")
        # pyarrow integer types
        assert_type(s.astype("int8[pyarrow]"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int16[pyarrow]"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int32[pyarrow]"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("int64[pyarrow]"), "pd.Series[int, DtypeObj]")


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_UINT_ARGS.items(), ids=repr)
def test_astype_uint(cast_arg: IntDtypeArg, target_type: type) -> None:
    s = pd.Series([1, 2, 3])
    check_series(s.astype(cast_arg), pd.api.types.pandas_dtype(cast_arg), target_type)

    if TYPE_CHECKING:
        # pandas UInt8
        assert_type(s.astype(pd.UInt8Dtype()).dtype, pd.UInt8Dtype)
        assert_type(s.astype("UInt8").dtype, pd.UInt8Dtype)
        # pandas UInt16
        assert_type(s.astype(pd.UInt16Dtype()).dtype, pd.UInt16Dtype)
        assert_type(s.astype("UInt16").dtype, pd.UInt16Dtype)
        # pandas UInt32
        assert_type(s.astype(pd.UInt32Dtype()).dtype, pd.UInt32Dtype)
        assert_type(s.astype("UInt32").dtype, pd.UInt32Dtype)
        # pandas UInt64
        assert_type(s.astype(pd.UInt64Dtype()).dtype, pd.UInt64Dtype)
        assert_type(s.astype("UInt64").dtype, pd.UInt64Dtype)
        # numpy uint8
        assert_type(s.astype(np.ubyte), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("ubyte"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint8"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("B"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("u1"), "pd.Series[int, DtypeObj]")
        # numpy uint16
        assert_type(s.astype(np.ushort), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("ushort"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint16"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("H"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("u2"), "pd.Series[int, DtypeObj]")
        # numpy uint32
        assert_type(s.astype(np.uintc), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uintc"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint32"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("I"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("u4"), "pd.Series[int, DtypeObj]")
        # numpy uint64
        assert_type(s.astype(np.uint), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint64"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("ulong"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("L"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("u8"), "pd.Series[int, DtypeObj]")
        # numpy unsigned pointer
        assert_type(s.astype(np.uintp), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uintp"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("P"), "pd.Series[int, DtypeObj]")
        # pyarrow unsigned integer types
        assert_type(s.astype("uint8[pyarrow]"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint16[pyarrow]"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint32[pyarrow]"), "pd.Series[int, DtypeObj]")
        assert_type(s.astype("uint64[pyarrow]"), "pd.Series[int, DtypeObj]")
