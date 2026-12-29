from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    assert_type,
)
from typing import Any  # noqa: F401

import numpy as np
import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from pandas.errors import Pandas4Warning

from tests import (
    check_series,
    pytest_warns_bounded,
)
from tests._typing import VoidDtypeArg
from tests.dtypes import ASTYPE_VOID_ARGS


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_VOID_ARGS.items(), ids=repr)
def test_astype_void(cast_arg: VoidDtypeArg, target_type: type) -> None:
    s = pd.Series([1, 2, 3])
    with pytest_warns_bounded(
        Pandas4Warning,
        r"astype to a compound \(structured or void\) dtype is deprecated",
        lower="3.2.0",
        upper="4.0.0",
    ):
        check_series(
            assert_type(s.astype(cast_arg), "pd.Series[Any, DtypeObj]"),
            np.dtypes.VoidDType,
            target_type,
        )

    if TYPE_CHECKING:
        # numpy void
        assert_type(s.astype(np.void), "pd.Series[Any, DtypeObj]")
        assert_type(s.astype("void"), "pd.Series[Any, DtypeObj]")
        assert_type(s.astype("V"), "pd.Series[Any, DtypeObj]")
