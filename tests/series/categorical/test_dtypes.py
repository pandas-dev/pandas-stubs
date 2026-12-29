from __future__ import annotations

from typing import assert_type

import pandas as pd
from pandas.api.typing.aliases import DtypeObj  # noqa: F401
import pytest

from tests import check_series
from tests._typing import CategoryDtypeArg
from tests.dtypes import ASTYPE_CATEGORICAL_ARGS


@pytest.mark.parametrize(
    "cast_arg, target_type", ASTYPE_CATEGORICAL_ARGS.items(), ids=repr
)
def test_astype_categorical(cast_arg: CategoryDtypeArg, target_type: type) -> None:
    s = pd.Series(["a", "b"])
    check_series(s.astype(cast_arg), pd.CategoricalDtype, target_type)

    check_series(
        assert_type(
            s.astype(pd.CategoricalDtype()),
            "pd.Series[pd.CategoricalDtype[str], DtypeObj]",
        ),
        pd.CategoricalDtype,
        str,
    )
    check_series(
        assert_type(
            s.astype(cast_arg), "pd.Series[pd.CategoricalDtype[str], DtypeObj]"
        ),
        pd.CategoricalDtype,
        str,
    )
