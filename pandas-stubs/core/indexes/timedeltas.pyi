from collections.abc import (
    Hashable,
    Sequence,
)
from datetime import timedelta
from typing import (
    Any,
    Literal,
    Never,
    Self,
    TypeAlias,
    final,
    overload,
)

import numpy as np
from pandas._stubs_only import (
    ScalarArrayIndexDatetime,
    ScalarArrayIndexTimedelta,
)
from pandas.core.indexes.accessors import TimedeltaIndexProperties
from pandas.core.indexes.base import Index
from pandas.core.indexes.datetimelike import DatetimeTimedeltaMixin
from pandas.core.indexes.datetimes import DatetimeIndex
from pandas.core.indexes.period import PeriodIndex
from pandas.core.series import Series
from typing_extensions import override

from pandas._libs import Timedelta
from pandas._libs.lib import NoDefault
from pandas._libs.tslibs.period import Period
from pandas._typing import (
    AxesData,
    DTypeLike,
    Frequency,
    GenericT,
    Just,
    NumpyTimedeltaDtypeArg,
    Scalar,
    SupportsDType,
    TimedeltaConvertibleTypes,
    np_1darray,
    np_1darray_td,
    np_ndarray_anyint,
    np_ndarray_bool,
    np_ndarray_complex,
    np_ndarray_dt,
    np_ndarray_float,
    np_ndarray_num,
    np_ndarray_td,
)

_NUM_FACTOR: TypeAlias = Just[int] | Just[float] | np.integer | np.floating
_NUM_FACTOR_SEQ: TypeAlias = (
    _NUM_FACTOR
    | Sequence[_NUM_FACTOR]
    | np_ndarray_anyint
    | np_ndarray_float
    | Index[int]
    | Index[float]
)
_DT_FACTOR: TypeAlias = timedelta | np.timedelta64 | Timedelta
_DT_FACTOR_SEQ: TypeAlias = _DT_FACTOR | Sequence[_DT_FACTOR] | np_ndarray_td

class TimedeltaIndex(
    DatetimeTimedeltaMixin[Timedelta, np.timedelta64], TimedeltaIndexProperties
):
    def __new__(
        cls,
        data: (
            Sequence[timedelta | Timedelta | np.timedelta64 | float] | AxesData | None
        ),
        freq: Frequency | NoDefault = ...,
        dtype: Literal["<m8[ns]"] | None = None,
        copy: bool | None = None,
        name: str | None = None,
    ) -> Self: ...
    # various ignores needed for mypy, as we do want to restrict what can be used in
    # arithmetic for these types
    @overload  # type: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def __add__(self, other: Period, /) -> PeriodIndex: ...
    @overload
    def __add__(self, other: ScalarArrayIndexDatetime, /) -> DatetimeIndex: ...
    @overload
    def __add__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self, other: ScalarArrayIndexTimedelta, /
    ) -> Self: ...
    @overload  # type: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def __radd__(self, other: Period, /) -> PeriodIndex: ...
    @overload
    def __radd__(self, other: ScalarArrayIndexDatetime, /) -> DatetimeIndex: ...
    @overload
    def __radd__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self, other: ScalarArrayIndexTimedelta, /
    ) -> Self: ...
    @overload  # type: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def __sub__(self, other: ScalarArrayIndexTimedelta, /) -> Self: ...
    @overload
    def __sub__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self, other: ScalarArrayIndexDatetime, /
    ) -> Never: ...
    @overload  # type: ignore[override]
    @override
    # pyrefly: ignore[bad-override]
    def __rsub__(self, other: ScalarArrayIndexDatetime, /) -> DatetimeIndex: ...
    @overload
    def __rsub__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self, other: ScalarArrayIndexTimedelta, /
    ) -> Self: ...
    @overload  # type: ignore[override]
    @override
    def __mul__(self, other: np_ndarray_bool | np_ndarray_complex, /) -> Never: ...
    @overload
    def __mul__(self, other: _NUM_FACTOR_SEQ, /) -> Self: ...
    @overload  # type: ignore[override]
    @override
    def __rmul__(self, other: np_ndarray_bool | np_ndarray_complex, /) -> Never: ...
    @overload
    def __rmul__(self, other: _NUM_FACTOR_SEQ, /) -> Self: ...
    @overload  # type: ignore[override]
    @override
    def __truediv__(self, other: Index[Never], /) -> Index: ...  # type: ignore[overload-overlap]
    @overload
    def __truediv__(
        self, other: np_ndarray_bool | np_ndarray_complex | np_ndarray_dt, /
    ) -> Never: ...
    @overload
    def __truediv__(self, other: _NUM_FACTOR_SEQ, /) -> Self: ...
    @overload
    def __truediv__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, other: _DT_FACTOR_SEQ | Self, /
    ) -> Index[float]: ...
    @overload  # type: ignore[override]
    @override
    def __rtruediv__(
        self, other: np_ndarray_bool | np_ndarray_complex | np_ndarray_dt, /
    ) -> Never: ...
    @overload
    def __rtruediv__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, other: _DT_FACTOR_SEQ | Self, /
    ) -> Index[float]: ...
    @overload  # type: ignore[override]
    @override
    def __floordiv__(
        self, other: np_ndarray_bool | np_ndarray_complex | np_ndarray_dt, /
    ) -> Never: ...
    @overload
    def __floordiv__(self, other: _NUM_FACTOR_SEQ, /) -> Self: ...
    @overload
    def __floordiv__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, other: _DT_FACTOR_SEQ | Self, /
    ) -> Index[int]: ...
    @overload
    @override
    def __rfloordiv__(self, other: np_ndarray_num | np_ndarray_dt, /) -> Never: ...
    @overload
    def __rfloordiv__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, other: _DT_FACTOR_SEQ | Self, /
    ) -> Index[int]: ...
    @final
    @override
    def to_series(
        self, index: Index | None = None, name: Hashable | None = None
    ) -> Series[Timedelta]: ...
    def shift(
        self, periods: int = 1, freq: Frequency | timedelta | None = None
    ) -> Self: ...
    @override
    def diff(self, periods: int = 1) -> Self: ...
    @overload  # type: ignore[override]
    @override
    def to_numpy(
        self,
        dtype: type[np.timedelta64] | NumpyTimedeltaDtypeArg | None = None,
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray_td: ...
    @overload
    def to_numpy(
        self,
        dtype: np.dtype[GenericT] | SupportsDType[GenericT] | type[GenericT],
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT]: ...
    @overload
    def to_numpy(
        self,
        dtype: DTypeLike,
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray: ...

@overload
def timedelta_range(
    start: TimedeltaConvertibleTypes,
    end: TimedeltaConvertibleTypes,
    *,
    freq: Frequency | Timedelta | timedelta | None = None,
    name: Hashable | None = None,
    closed: Literal["left", "right"] | None = None,
    unit: str | None = None,
) -> TimedeltaIndex: ...
@overload
def timedelta_range(
    *,
    end: TimedeltaConvertibleTypes,
    periods: int,
    freq: Frequency | Timedelta | timedelta | None = None,
    name: Hashable | None = None,
    closed: Literal["left", "right"] | None = None,
    unit: str | None = None,
) -> TimedeltaIndex: ...
@overload
def timedelta_range(
    start: TimedeltaConvertibleTypes,
    *,
    periods: int,
    freq: Frequency | Timedelta | timedelta | None = None,
    name: Hashable | None = None,
    closed: Literal["left", "right"] | None = None,
    unit: str | None = None,
) -> TimedeltaIndex: ...
@overload
def timedelta_range(
    start: TimedeltaConvertibleTypes,
    end: TimedeltaConvertibleTypes,
    periods: int,
    *,
    name: Hashable | None = None,
    closed: Literal["left", "right"] | None = None,
    unit: str | None = None,
) -> TimedeltaIndex: ...
