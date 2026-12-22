from typing import assert_type

import pandas as pd
import pyarrow as pa

from tests import check


def test_list_accessor() -> None:
    series = pd.Series([[1, 2, 3], [4, 5]], dtype=pd.ArrowDtype(pa.list_(pa.int64())))

    lengths = check(assert_type(series.list.len(), "pd.Series[int]"), pd.Series, int)
    assert lengths.tolist() == [3, 2]

    flattened = check(assert_type(series.list.flatten(), pd.Series), pd.Series)
    assert flattened.tolist() == [1, 2, 3, 4, 5]

    first = check(assert_type(series.list[0], pd.Series), pd.Series)
    assert first.tolist() == [1, 4]

    sliced = check(assert_type(series.list[1:], pd.Series), pd.Series)
    assert sliced.tolist() == [[2, 3], [5]]
