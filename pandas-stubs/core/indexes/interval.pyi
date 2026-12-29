from collections.abc import (
    Hashable,
    Sequence,
)
import datetime as dt
from typing import (
    Any,
    Literal,
    Never,
    TypeAlias,
    TypeVar,
    overload,
    type_check_only,
)

import numpy as np
import pandas as pd
from pandas import Index
from pandas._stubs_only import (
    OrderableScalarT,
    OrderableT,
    OrderableTimesT,
)
from pandas.core.arrays.boolean import BooleanArray
from pandas.core.arrays.datetimes import DatetimeArray
from pandas.core.arrays.floating import FloatingArray
from pandas.core.arrays.integer import IntegerArray
from pandas.core.arrays.interval import IntervalArrayIndexMixin
from pandas.core.arrays.timedeltas import TimedeltaArray
from pandas.core.base import T_INTERVAL_NP
from pandas.core.indexes.extension import ExtensionIndex
from typing_extensions import override

from pandas._libs.interval import (
    Interval as Interval,
)
from pandas._libs.lib import NoDefault
from pandas._libs.tslibs.nattype import NaTType
from pandas._libs.tslibs.timedeltas import Timedelta
from pandas._typing import (
    DatetimeLike,
    DtypeArg,
    DTypeLike,
    Frequency,
    GenericT,
    IntervalClosedType,
    IntervalT,
    MaskType,
    Scalar,
    SupportsDType,
    np_1darray,
    np_1darray_anyint,
    np_1darray_bool,
    np_1darray_dt,
    np_1darray_float,
    np_1darray_int32,
    np_1darray_int64,
    np_1darray_intp,
    np_1darray_object,
    np_1darray_td,
    np_ndarray_anyint,
    np_ndarray_bool,
)

from pandas.core.dtypes.dtypes import IntervalDtype as IntervalDtype

_EdgesInt: TypeAlias = (
    Sequence[int]
    | np_1darray_int64
    | np_1darray_int32
    | np_1darray_intp
    | pd.Series[int]
    | Index[int]
)
_EdgesFloat: TypeAlias = (
    Sequence[float] | np_1darray_float | pd.Series[float] | Index[float]
)
_EdgesTimestamp: TypeAlias = (
    Sequence[DatetimeLike] | np_1darray_dt | pd.Series[pd.Timestamp] | pd.DatetimeIndex
)
_EdgesTimedelta: TypeAlias = (
    Sequence[pd.Timedelta] | np_1darray_td | pd.Series[pd.Timedelta] | pd.TimedeltaIndex
)
_TimestampLike: TypeAlias = pd.Timestamp | np.datetime64 | dt.datetime
_TimedeltaLike: TypeAlias = pd.Timedelta | np.timedelta64 | dt.timedelta
_IntOrFloatT = TypeVar("_IntOrFloatT", int, float)

@type_check_only
class _LengthDescriptor:
    @overload
    def __get__(
        self,
        instance: IntervalIndex[Interval[OrderableScalarT]],
        owner: type[IntervalIndex],
        /,
    ) -> Index[OrderableScalarT]: ...
    @overload
    def __get__(
        self,
        instance: IntervalIndex[Interval[OrderableTimesT]],
        owner: type[IntervalIndex],
        /,
    ) -> Index[Timedelta]: ...

@type_check_only
class _MidDescriptor:
    @overload
    def __get__(
        self, instance: IntervalIndex[Interval[int]], owner: type[IntervalIndex], /
    ) -> Index[float]: ...
    @overload
    def __get__(
        self,
        instance: IntervalIndex[Interval[OrderableT]],
        owner: type[IntervalIndex],
        /,
    ) -> Index[OrderableT]: ...

class IntervalIndex(ExtensionIndex[IntervalT, np.object_], IntervalArrayIndexMixin):
    @override
    def any(
        self, axis: None = None, out: None = None, keepdims: Literal[False] = False
    ) -> Never: ...
    @override
    def all(
        self, axis: None = None, out: None = None, keepdims: Literal[False] = False
    ) -> Never: ...
    def __new__(
        cls,
        data: Sequence[IntervalT],
        closed: IntervalClosedType | None = None,
        dtype: IntervalDtype | None = None,
        copy: bool = False,
        name: Hashable = None,
        verify_integrity: bool = True,
    ) -> IntervalIndex[IntervalT]: ...
    @overload
    @classmethod
    def from_breaks(  # pyright: ignore[reportOverlappingOverload]
        cls,
        breaks: _EdgesInt,
        closed: IntervalClosedType | None = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[int]]: ...
    @overload
    @classmethod
    def from_breaks(
        cls,
        breaks: _EdgesFloat,
        closed: IntervalClosedType | None = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[float]]: ...
    @overload
    @classmethod
    def from_breaks(
        cls,
        breaks: _EdgesTimestamp,
        closed: IntervalClosedType | None = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[pd.Timestamp]]: ...
    @overload
    @classmethod
    def from_breaks(
        cls,
        breaks: _EdgesTimedelta,
        closed: IntervalClosedType | None = None,
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[pd.Timedelta]]: ...
    @overload
    @classmethod
    def from_arrays(  # pyright: ignore[reportOverlappingOverload]
        cls,
        left: _EdgesInt,
        right: _EdgesInt,
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[int]]: ...
    @overload
    @classmethod
    def from_arrays(
        cls,
        left: _EdgesFloat,
        right: _EdgesFloat,
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[float]]: ...
    @overload
    @classmethod
    def from_arrays(
        cls,
        left: _EdgesTimestamp,
        right: _EdgesTimestamp,
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[pd.Timestamp]]: ...
    @overload
    @classmethod
    def from_arrays(
        cls,
        left: _EdgesTimedelta,
        right: _EdgesTimedelta,
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[Interval[pd.Timedelta]]: ...
    @overload
    @classmethod
    def from_tuples(  # pyright: ignore[reportOverlappingOverload]
        cls,
        data: Sequence[tuple[int, int]],
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[pd.Interval[int]]: ...
    # Ignore misc here due to intentional overlap between int and float
    @overload
    @classmethod
    def from_tuples(
        cls,
        data: Sequence[tuple[float, float]],
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[pd.Interval[float]]: ...
    @overload
    @classmethod
    def from_tuples(
        cls,
        data: Sequence[
            tuple[pd.Timestamp, pd.Timestamp]
            | tuple[dt.datetime, dt.datetime]
            | tuple[np.datetime64, np.datetime64]
        ],
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[pd.Interval[pd.Timestamp]]: ...
    @overload
    @classmethod
    def from_tuples(
        cls,
        data: Sequence[
            tuple[pd.Timedelta, pd.Timedelta]
            | tuple[dt.timedelta, dt.timedelta]
            | tuple[np.timedelta64, np.timedelta64]
        ],
        closed: IntervalClosedType = "right",
        name: Hashable = None,
        copy: bool = False,
        dtype: IntervalDtype | None = None,
    ) -> IntervalIndex[pd.Interval[pd.Timedelta]]: ...
    def to_tuples(self, na_tuple: bool = True) -> pd.Index: ...
    @overload
    @override
    def __contains__(self, key: IntervalT, /) -> bool: ...  # type: ignore[overload-overlap]
    @overload
    def __contains__(  # pyright: ignore[reportOverlappingOverload]
        self, key: object, /
    ) -> Literal[False]: ...
    @override
    def astype(self, dtype: DtypeArg, copy: bool = True) -> IntervalIndex: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @overload
    def contains(
        self: IntervalIndex[Interval[int]] | IntervalIndex[Interval[float]],
        other: pd.Series[int] | pd.Series[float],
    ) -> pd.Series[bool]: ...
    @overload
    def contains(
        self: IntervalIndex[Interval[int]] | IntervalIndex[Interval[float]],
        other: BooleanArray | IntegerArray | FloatingArray,
    ) -> BooleanArray: ...
    @overload
    def contains(
        self: IntervalIndex[Interval[int]] | IntervalIndex[Interval[float]],
        other: (
            float
            | Sequence[float]
            | Index[int]
            | Index[float]
            | np_1darray_anyint
            | np_1darray_float
        ),
    ) -> np_1darray_bool: ...
    @overload
    def contains(
        self: IntervalIndex[Interval[pd.Timestamp]],
        other: pd.Series[pd.Timestamp],
    ) -> pd.Series[bool]: ...
    @overload
    def contains(
        self: IntervalIndex[Interval[pd.Timestamp]],
        other: (
            _TimestampLike
            | NaTType
            | Sequence[_TimestampLike]
            | DatetimeArray
            | pd.DatetimeIndex
            | np_1darray_dt
        ),
    ) -> np_1darray_bool: ...
    @overload
    def contains(
        self: IntervalIndex[Interval[pd.Timedelta]],
        other: pd.Series[pd.Timedelta],
    ) -> pd.Series[bool]: ...
    @overload
    def contains(
        self: IntervalIndex[Interval[pd.Timedelta]],
        other: (
            _TimedeltaLike
            | NaTType
            | Sequence[_TimedeltaLike]
            | TimedeltaArray
            | pd.TimedeltaIndex
            | np_1darray_td
        ),
    ) -> np_1darray_bool: ...
    @property
    def is_overlapping(self) -> bool: ...
    @property
    def left(self: IntervalIndex[Interval[OrderableT]]) -> Index[OrderableT]: ...
    @property
    def right(self: IntervalIndex[Interval[OrderableT]]) -> Index[OrderableT]: ...
    mid = _MidDescriptor()
    length = _LengthDescriptor()
    @overload  # type: ignore[override]
    @override
    def __getitem__(  # pyrefly: ignore[bad-override]
        self,
        idx: (
            slice
            | np_ndarray_anyint
            | Sequence[int]
            | Index
            | MaskType
            | np_ndarray_bool
        ),
        /,
    ) -> IntervalIndex[IntervalT]: ...
    @overload
    def __getitem__(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self, idx: int, /
    ) -> IntervalT: ...
    @override
    def __gt__(self, other: IntervalT | Index[IntervalT], /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __ge__(self, other: IntervalT | Index[IntervalT], /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __le__(self, other: IntervalT | Index[IntervalT], /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def __lt__(self, other: IntervalT | Index[IntervalT], /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride]
    @overload  # type: ignore[override]
    @override
    def __eq__(self, other: IntervalT | IntervalIndex[IntervalT], /) -> np_1darray_bool: ...  # type: ignore[overload-overlap] # pyrefly: ignore[bad-override]
    @overload
    def __eq__(self, other: pd.Series[IntervalT], /) -> pd.Series[bool]: ...  # type: ignore[overload-overlap]
    @overload
    def __eq__(  # pyright: ignore[reportIncompatibleMethodOverride,reportOverlappingOverload] # ty: ignore[incompatible-method-override]
        self, other: object, /
    ) -> Literal[False]: ...
    @overload  # type: ignore[override]
    @override
    def __ne__(self, other: IntervalT | IntervalIndex[IntervalT], /) -> np_1darray_bool: ...  # type: ignore[overload-overlap] # pyrefly: ignore[bad-override]
    @overload
    def __ne__(self, other: pd.Series[IntervalT], /) -> pd.Series[bool]: ...  # type: ignore[overload-overlap]
    @overload
    def __ne__(  # pyright: ignore[reportIncompatibleMethodOverride,reportOverlappingOverload] # ty: ignore[incompatible-method-override]
        self, other: object, /
    ) -> Literal[True]: ...
    @override
    def diff(self, periods: int = 1) -> Never: ...
    @overload  # type: ignore[override]
    @override
    def to_numpy(
        self,
        dtype: type[np.object_] | None = None,
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray_object: ...
    @overload
    def to_numpy(
        self,
        dtype: type[T_INTERVAL_NP],
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
    @overload
    def to_numpy(
        self,
        dtype: np.dtype[GenericT] | SupportsDType[GenericT] | type[GenericT],
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT]: ...
    @overload
    def to_numpy(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        dtype: DTypeLike,
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray: ...

@overload
def interval_range(
    start: _IntOrFloatT | None = None,
    end: _IntOrFloatT | None = None,
    periods: int | None = None,
    freq: _IntOrFloatT | None = None,
    name: Hashable = None,
    closed: IntervalClosedType = "right",
) -> IntervalIndex[Interval[_IntOrFloatT]]: ...
@overload
def interval_range(
    start: _TimestampLike,
    end: _TimestampLike | None = None,
    periods: int | None = None,
    freq: Frequency | dt.timedelta | None = None,
    name: Hashable = None,
    closed: IntervalClosedType = "right",
) -> IntervalIndex[Interval[pd.Timestamp]]: ...
@overload
def interval_range(
    start: None = None,
    *,
    end: _TimestampLike,
    periods: int | None = None,
    freq: Frequency | dt.timedelta | None = None,
    name: Hashable = None,
    closed: IntervalClosedType = "right",
) -> IntervalIndex[Interval[pd.Timestamp]]: ...
@overload
def interval_range(
    start: None,
    end: _TimestampLike,
    periods: int,
    freq: Frequency | dt.timedelta,
    name: Hashable = None,
    closed: IntervalClosedType = "right",
) -> IntervalIndex[Interval[pd.Timestamp]]: ...
@overload
def interval_range(
    start: _TimedeltaLike,
    end: _TimedeltaLike | None = None,
    periods: int | None = None,
    freq: Frequency | dt.timedelta | None = None,
    name: Hashable = None,
    closed: IntervalClosedType = "right",
) -> IntervalIndex[Interval[pd.Timedelta]]: ...
@overload
def interval_range(
    start: None,
    end: _TimedeltaLike,
    periods: int,
    freq: Frequency | dt.timedelta,
    name: Hashable = None,
    closed: IntervalClosedType = "right",
) -> IntervalIndex[Interval[pd.Timedelta]]: ...
@overload
def interval_range(
    start: None = None,
    *,
    end: _TimedeltaLike,
    periods: int | None = None,
    freq: Frequency | dt.timedelta | None = None,
    name: Hashable = None,
    closed: IntervalClosedType = "right",
) -> IntervalIndex[Interval[pd.Timedelta]]: ...
