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

from tests import check_series
from tests._typing import ObjectDtypeArg
from tests.dtypes import ASTYPE_OBJECT_ARGS


@pytest.mark.parametrize("cast_arg, target_type", ASTYPE_OBJECT_ARGS.items(), ids=repr)
def test_astype_object(cast_arg: ObjectDtypeArg, target_type: type) -> None:
    s = pd.Series([object(), 2, 3])
    check_series(
        assert_type(s.astype(cast_arg), "pd.Series[Any, DtypeObj]"),
        np.dtypes.ObjectDType,
        target_type,
    )

    if TYPE_CHECKING:
        # python object
        assert_type(s.astype(object), "pd.Series[Any, DtypeObj]")
        assert_type(s.astype("object"), "pd.Series[Any, DtypeObj]")
        # numpy object
        assert_type(s.astype(np.object_), "pd.Series[Any, DtypeObj]")
        # assert_type(s.astype("object_"), pd.Series)  # NOTE: not assigned
        # assert_type(s.astype("object0"), pd.Series)  # NOTE: not assigned
        assert_type(s.astype("O"), "pd.Series[Any, DtypeObj]")
