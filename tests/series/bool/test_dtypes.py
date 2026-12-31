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
    check,
    check_series,
)
from tests._typing import BooleanDtypeArg
from tests.dtypes import ASTYPE_BOOL_ARGS


def test_nullable_bool() -> None:
    mask = pd.Series([True, None], dtype="boolean")
    check(assert_type(mask.dtype, pd.BooleanDtype), pd.BooleanDtype)
    check(assert_type(mask.iloc[0], bool), np.bool_)
    check(
        assert_type(pd.Series([True], None, pd.BooleanDtype()).dtypes, pd.BooleanDtype),
        pd.BooleanDtype,
    )
    check_series(
        assert_type(pd.Series([True], dtype="bool"), "pd.Series[bool, DtypeObj]"),
        np.dtypes.BoolDType,
        np.bool_,
    )
    check_series(
        assert_type(pd.Series([1, 2])[mask], "pd.Series[int, DtypeObj]"),
        np.dtypes.Int64DType,
        np.integer,
    )


def test_nullable_bool_operators() -> None:
    s = pd.Series([True, None], dtype="boolean")
    check(assert_type((s + True).dtype, pd.BooleanDtype), pd.BooleanDtype)
    check(assert_type((s & True).dtype, pd.BooleanDtype), pd.BooleanDtype)
    check(assert_type((False | s).dtype, pd.BooleanDtype), pd.BooleanDtype)
    check(assert_type((s ^ True).dtype, pd.BooleanDtype), pd.BooleanDtype)
    check(assert_type((~s).dtype, pd.BooleanDtype), pd.BooleanDtype)


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_BOOL_ARGS.items(), ids=repr)
def test_astype_bool(cast_arg: BooleanDtypeArg, target_type: type) -> None:
    s = pd.Series([0, 1])
    check_series(s.astype(cast_arg), pd.api.types.pandas_dtype(cast_arg), target_type)

    if TYPE_CHECKING:
        # python boolean
        assert_type(s.astype(bool), "pd.Series[bool, DtypeObj]")
        assert_type(s.astype("bool"), "pd.Series[bool, DtypeObj]")
        # pandas boolean
        assert_type(s.astype(pd.BooleanDtype()).dtype, pd.BooleanDtype)
        assert_type(s.astype("boolean").dtype, pd.BooleanDtype)
        # numpy boolean type
        assert_type(s.astype(np.bool_), "pd.Series[bool, DtypeObj]")
        assert_type(s.astype("bool_"), "pd.Series[bool, DtypeObj]")
        assert_type(s.astype("?"), "pd.Series[bool, DtypeObj]")
        # pyarrow boolean type
        assert_type(s.astype("bool[pyarrow]"), "pd.Series[bool, DtypeObj]")
        assert_type(s.astype("boolean[pyarrow]"), "pd.Series[bool, DtypeObj]")
