from collections.abc import Sequence
from typing import (
    Literal,
    overload,
)

import numpy as np
from pandas import (
    Categorical,
    CategoricalDtype,
    DatetimeIndex,
    Index,
    Interval,
    IntervalIndex,
    Timestamp,
)
from pandas.core.series import Series

from pandas._typing import (
    IntervalT,
    Label,
    np_1darray_anyint,
    np_1darray_bool,
    np_1darray_dt,
    np_1darray_float,
    np_1darray_intp,
)

@overload
def cut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    bins: int | Index[int] | Index[float] | Sequence[float] | Series,
    right: bool = True,
    *,
    labels: Literal[False],
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[np_1darray_intp, np_1darray_float]: ...
@overload
def cut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    bins: IntervalIndex[IntervalT],
    right: bool = True,
    *,
    labels: Literal[False],
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[np_1darray_intp, IntervalIndex[IntervalT]]: ...
@overload
def cut(  # pyright: ignore[reportOverlappingOverload]
    x: Series[Timestamp],
    bins: int | Series[Timestamp] | DatetimeIndex | Sequence[np.datetime64 | Timestamp],
    right: bool = True,
    labels: Literal[False] | Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[Series, DatetimeIndex]: ...
@overload
def cut(
    x: Series[Timestamp],
    bins: IntervalIndex[Interval[Timestamp]],
    right: bool = True,
    labels: Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[Series, DatetimeIndex]: ...
@overload
def cut(
    x: Series,
    bins: int | Index[int] | Index[float] | Sequence[float] | Series,
    right: bool = True,
    labels: Literal[False] | Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[Series, np_1darray_float]: ...
@overload
def cut(
    x: Series,
    bins: IntervalIndex[Interval[int]] | IntervalIndex[Interval[float]],
    right: bool = True,
    labels: Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[Series, IntervalIndex]: ...
@overload
def cut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    bins: int | Index[int] | Index[float] | Sequence[float] | Series,
    right: bool = True,
    labels: Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[Categorical, np_1darray_float]: ...
@overload
def cut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    bins: IntervalIndex[IntervalT],
    right: bool = True,
    labels: Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> tuple[Categorical, IntervalIndex[IntervalT]]: ...
@overload
def cut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    bins: int | Sequence[float] | Index[int] | Index[float] | IntervalIndex | Series,
    right: bool = True,
    *,
    labels: Literal[False],
    retbins: Literal[False] = False,
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> np_1darray_intp: ...
@overload
def cut(
    x: Series[Timestamp],
    bins: (
        int
        | Sequence[np.datetime64 | Timestamp]
        | IntervalIndex[Interval[Timestamp]]
        | DatetimeIndex
        | Series[Timestamp]
    ),
    right: bool = True,
    labels: Literal[False] | Sequence[Label] | None = None,
    retbins: Literal[False] = False,
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> Series[CategoricalDtype]: ...
@overload
def cut(
    x: Series,
    bins: int | Sequence[float] | Index[int] | Index[float] | IntervalIndex | Series,
    right: bool = True,
    labels: Literal[False] | Sequence[Label] | None = None,
    retbins: Literal[False] = False,
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> Series: ...
@overload
def cut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    bins: int | Sequence[float] | Index[int] | Index[float] | IntervalIndex | Series,
    right: bool = True,
    labels: Sequence[Label] | None = None,
    retbins: Literal[False] = False,
    precision: int = 3,
    include_lowest: bool = False,
    duplicates: Literal["raise", "drop"] = "raise",
    ordered: bool = True,
) -> Categorical: ...
@overload
def qcut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    q: (
        int
        | Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | Index[float]
        | Series[float]
    ),
    labels: Literal[False],
    retbins: Literal[False] = False,
    precision: int = 3,
    duplicates: Literal["raise", "drop"] = "raise",
) -> np_1darray_intp: ...
@overload
def qcut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index
    ),
    q: (
        int
        | Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | Index[float]
        | Series[float]
    ),
    labels: Sequence[Label] | None = None,
    retbins: Literal[False] = False,
    precision: int = 3,
    duplicates: Literal["raise", "drop"] = "raise",
) -> Categorical: ...
@overload
def qcut(
    x: Series,
    q: (
        int
        | Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | Index[float]
        | Series[float]
    ),
    labels: Literal[False] | Sequence[Label] | None = None,
    retbins: Literal[False] = False,
    precision: int = 3,
    duplicates: Literal["raise", "drop"] = "raise",
) -> Series: ...
@overload
def qcut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index[int]
        | Index[float]
    ),
    q: (
        int
        | Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | Index[float]
        | Series[float]
    ),
    labels: Literal[False],
    retbins: Literal[True],
    precision: int = 3,
    duplicates: Literal["raise", "drop"] = "raise",
    # float when there are nan's
) -> tuple[np_1darray_intp | np_1darray_float, np_1darray_float]: ...
@overload
def qcut(
    x: Series[int] | Series[float],
    q: (
        int
        | Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | Index[float]
        | Series[float]
    ),
    labels: Literal[False] | Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    duplicates: Literal["raise", "drop"] = "raise",
) -> tuple[Series, np_1darray_float]: ...
@overload
def qcut(
    x: (
        Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | np_1darray_bool
        | np_1darray_dt
        | Index[int]
        | Index[float]
    ),
    q: (
        int
        | Sequence[float]
        | np_1darray_anyint
        | np_1darray_float
        | Index[float]
        | Series[float]
    ),
    labels: Sequence[Label] | None = None,
    *,
    retbins: Literal[True],
    precision: int = 3,
    duplicates: Literal["raise", "drop"] = "raise",
) -> tuple[Categorical, np_1darray_float]: ...
