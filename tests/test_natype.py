# TODO: It cannot be moved under scalars because of a pyright bug microsoft/pyright#11644 microsoft/pyright#10607
from typing import (
    Literal,
    assert_type,
)
from typing import Any  # noqa: F401

import numpy as np
import pandas as pd
from pandas.api.typing import NAType
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
from pandas.core.arrays.boolean import BooleanArray

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
    check_series,
)


def test_dunder_methods() -> None:
    check(assert_type(pd.NA.__format__(""), str), str)
    check(assert_type(pd.NA.__hash__(), int), int)
    assert assert_type(pd.NA.__reduce__(), Literal["NA"]) == "NA"

    if TYPE_CHECKING_INVALID_USAGE:
        # pandas may have implemented keyword arguments, which is incorrect
        pd.NA.__format__(format_spec="")  # type: ignore[call-arg] # pyright: ignore[reportCallIssue] # pyrefly: ignore[unexpected-keyword] # ty: ignore[positional-only-parameter-as-kwarg]


def test_arithmetic() -> None:
    na = pd.NA

    plain = pd.Series([1, 2, 3])
    s_int = pd.Series([1, 2, 3], dtype="Int64")
    idx_int: pd.Index[int] = pd.Index([1, 2, 3], dtype="Int64")

    # __add__
    check_series(assert_type(na + s_int, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(na + idx_int, pd.Index), pd.Index)
    check(assert_type(na + 1, NAType), NAType)

    # __radd__
    check_series(
        assert_type(plain + na, "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )
    check_series(assert_type(s_int + na, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(idx_int + na, pd.Index), pd.Index)
    check(assert_type(1 + na, NAType), NAType)

    # __sub__
    check_series(assert_type(na - s_int, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(na - idx_int, pd.Index), pd.Index)
    check(assert_type(na - 1, NAType), NAType)

    # __rsub__
    check_series(assert_type(s_int - na, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(idx_int - na, pd.Index), pd.Index)
    check(assert_type(1 - na, NAType), NAType)

    # __mul__
    check_series(assert_type(na * s_int, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(na * idx_int, pd.Index), pd.Index)
    check(assert_type(na * 1, NAType), NAType)

    # __rmul__
    check_series(
        assert_type(plain * na, "pd.Series[Any, DtypeObj]"), np.dtypes.ObjectDType
    )
    check_series(assert_type(s_int * na, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(idx_int * na, pd.Index), pd.Index)
    check(assert_type(1 * na, NAType), NAType)

    # __matmul__
    check(assert_type(na @ 1, NAType), NAType)

    # __rmatmul__
    check(assert_type(1 @ na, NAType), NAType)

    # __truediv__
    check_series(assert_type(na / s_int, "pd.Series[Any, DtypeObj]"), pd.Float64Dtype)
    check(assert_type(na / idx_int, pd.Index), pd.Index)
    check(assert_type(na / 1, NAType), NAType)

    # __rtruediv__
    check_series(assert_type(s_int / na, "pd.Series[Any, DtypeObj]"), pd.Float64Dtype)
    check(assert_type(idx_int / na, pd.Index), pd.Index)
    check(assert_type(1 / na, NAType), NAType)

    # __floordiv__
    check_series(assert_type(na // s_int, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(na // idx_int, pd.Index), pd.Index)
    check(assert_type(na // 1, NAType), NAType)

    # __rfloordiv__
    check_series(assert_type(s_int // na, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(idx_int // na, pd.Index), pd.Index)
    check(assert_type(1 // na, NAType), NAType)

    # __mod__
    check_series(assert_type(na % s_int, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(na % idx_int, pd.Index), pd.Index)
    check(assert_type(na % 1, NAType), NAType)

    # __rmod__
    check_series(assert_type(s_int % na, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(idx_int % na, "pd.Index[int]"), pd.Index)
    check(assert_type(1 % na, NAType), NAType)

    # __divmod__
    check(
        assert_type(
            divmod(na, s_int),
            "tuple[pd.Series[Any, DtypeObj], pd.Series[Any, DtypeObj]]",
        ),
        tuple,
        pd.Series,
    )
    # TODO: facebook/pyrefly#3822
    check(
        # pyrefly: ignore[assert-type]
        assert_type(divmod(na, idx_int), tuple[pd.Index, pd.Index]),
        tuple,
        pd.Index,
    )
    # TODO: microsoft/pyright#10899 facebook/pyrefly#3822
    check(
        assert_type(  # pyrefly: ignore[assert-type]
            divmod(  # pyright: ignore[reportCallIssue,reportAssertTypeFailure] # pyrefly: ignore[no-matching-overload]
                na, 1  # pyright: ignore[reportArgumentType]
            ),
            tuple[NAType, NAType],
        ),
        tuple,
    )

    # __rdivmod__
    quotient, remainder = check(divmod(s_int, na), tuple, pd.Series)
    check(assert_type(quotient.dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(assert_type(remainder.dtype, pd.Int64Dtype), pd.Int64Dtype)
    check(
        assert_type(divmod(idx_int, na), "tuple[pd.Index[int], pd.Index[int]]"),
        tuple,
        pd.Index,
    )
    check(assert_type(divmod(1, na), tuple[NAType, NAType]), tuple)

    # __eq__
    check_series(assert_type(na == s_int, "pd.Series[bool, DtypeObj]"), pd.BooleanDtype)
    check(assert_type(na == idx_int, BooleanArray), BooleanArray)
    check(assert_type(na == 1, NAType), NAType)
    check(assert_type(na == na, NAType), NAType)

    # __ne__
    check_series(assert_type(na != s_int, "pd.Series[bool, DtypeObj]"), pd.BooleanDtype)
    check(assert_type(na != idx_int, BooleanArray), BooleanArray)
    check(assert_type(na != 1, NAType), NAType)
    check(assert_type(na != na, NAType), NAType)

    # __le__
    check_series(assert_type(na <= s_int, "pd.Series[bool, DtypeObj]"), pd.BooleanDtype)
    check(assert_type(na <= idx_int, BooleanArray), BooleanArray)
    check(assert_type(na <= 1, NAType), NAType)

    # __lt__
    check_series(assert_type(na < s_int, "pd.Series[bool, DtypeObj]"), pd.BooleanDtype)
    check(assert_type(na < idx_int, BooleanArray), BooleanArray)
    check(assert_type(na < 1, NAType), NAType)

    # __gt__
    check_series(assert_type(na > s_int, "pd.Series[bool, DtypeObj]"), pd.BooleanDtype)
    check(assert_type(na > idx_int, BooleanArray), BooleanArray)
    check(assert_type(na > 1, NAType), NAType)

    # __ge__
    check_series(assert_type(na >= s_int, "pd.Series[bool, DtypeObj]"), pd.BooleanDtype)
    check(assert_type(na >= idx_int, BooleanArray), BooleanArray)
    check(assert_type(na >= 1, NAType), NAType)

    # __pow__
    check_series(assert_type(na**s_int, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(na**idx_int, pd.Index), pd.Index)
    check(assert_type(na**2, NAType), NAType)

    # __rpow__
    check_series(assert_type(s_int**na, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(idx_int**na, "pd.Index[int]"), pd.Index)
    check(assert_type(2**na, NAType), NAType)

    # __and__
    check(assert_type(na & False, Literal[False]), bool)
    check(assert_type(na & True, NAType), NAType)
    check(assert_type(na & na, NAType), NAType)

    # __rand__
    check(assert_type(False & na, Literal[False]), bool)
    check(assert_type(True & na, NAType), NAType)

    # __or__
    check(assert_type(na | False, NAType), NAType)
    check(assert_type(na | True, Literal[True]), bool)

    # __ror__
    check(assert_type(False | na, NAType), NAType)
    check(assert_type(True | na, Literal[True]), bool)

    # __xor__
    check_series(assert_type(na ^ s_int, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(na ^ idx_int, pd.Index), pd.Index)

    # rxor
    check_series(assert_type(s_int ^ na, "pd.Series[Any, DtypeObj]"), pd.Int64Dtype)
    check(assert_type(idx_int ^ na, pd.Index), pd.Index)
