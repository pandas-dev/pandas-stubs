from typing import assert_type

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import check_series


def test_check_series_dtype() -> None:
    plain = pd.Series([1], dtype="int64")
    nullable = pd.Series([1], dtype="Int64")
    assert_type(
        check_series(plain, np.dtypes.Int64DType, np.int64), "pd.Series[int, DtypeObj]"
    )
    assert_type(
        check_series(nullable, pd.Int64Dtype, np.int64), "pd.Series[int, pd.Int64Dtype]"
    )

    # The scalars have the same type even though the Series dtypes differ.
    with pytest.raises(RuntimeError, match="Expected Series dtype"):
        check_series(plain, pd.Int64Dtype, np.int64)
    with pytest.raises(RuntimeError, match="Expected Series dtype"):
        check_series(nullable, np.dtypes.Int64DType, np.int64)


def test_check_series_scalar_position() -> None:
    values = pd.Series([None, 1], dtype="Int64")
    check_series(values, pd.Int64Dtype(), np.int64, index_to_check_for_type=-1)
    with pytest.raises(RuntimeError, match="Expected type"):
        check_series(values, pd.Int64Dtype(), np.int64)


def test_check_series_empty() -> None:
    values = pd.Series(dtype="int64")
    check_series(values, (np.dtypes.Int32DType, np.dtypes.Int64DType))
    check_series(values, np.dtype("int64"))
    with pytest.raises(RuntimeError, match="Expected Series dtype"):
        check_series(values, np.dtype("int32"))
