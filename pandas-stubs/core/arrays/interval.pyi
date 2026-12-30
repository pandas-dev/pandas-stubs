from collections.abc import Sequence
from typing import (
    Any,
    Self,
    TypeAlias,
    overload,
    type_check_only,
)

from pandas._stubs_only import (
    Orderables,
    OrderableT,
)
from pandas.core.arrays.base import ExtensionArray as ExtensionArray
from pandas.core.arrays.boolean import BooleanArray
from pandas.core.arrays.datetimes import DatetimeArray
from pandas.core.arrays.floating import FloatingArray
from pandas.core.arrays.integer import IntegerArray
from pandas.core.arrays.timedeltas import TimedeltaArray
from pandas.core.indexes.base import Index
from pandas.core.series import Series
import pyarrow as pa
from typing_extensions import override

from pandas._libs.interval import (
    Interval as Interval,
    IntervalMixin as IntervalMixin,
)
from pandas._libs.tslibs.nattype import NaTType
from pandas._typing import (
    AnyArrayLike,
    DtypeArg,
    IntervalClosedType,
    NpDtype,
    ScalarIndexer,
    SequenceIndexer,
    TakeIndexer,
    np_1darray_bool,
    np_1darray_object,
    np_ndarray,
)

from pandas.core.dtypes.dtypes import IntervalDtype

IntervalOrNA: TypeAlias = Interval | float

# Members with the same signature in IntervalArray and IntervalIndex, which passes
# them through to its IntervalArray.
@type_check_only
class IntervalArrayIndexMixin(IntervalMixin):
    @property
    def closed(self) -> IntervalClosedType: ...
    @property
    def is_non_overlapping_monotonic(self) -> bool: ...
    @property
    @override
    def is_empty(self) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    def set_closed(self, closed: IntervalClosedType) -> Self: ...
    def overlaps(self, other: Interval) -> np_1darray_bool: ...

class IntervalArray(IntervalArrayIndexMixin, ExtensionArray):
    can_hold_na: bool = True
    def __new__(
        cls,
        data: Sequence[Interval[OrderableT]] | AnyArrayLike,
        closed: IntervalClosedType | None = None,
        dtype: DtypeArg | None = None,
        copy: bool = False,
        verify_integrity: bool = True,
    ) -> Self: ...
    @classmethod
    def from_breaks(
        cls,
        breaks: (
            Sequence[OrderableT]
            | np_ndarray
            | ExtensionArray
            | Index[OrderableT]
            | Series[OrderableT]
        ),
        closed: str = "right",
        copy: bool = False,
        dtype: DtypeArg | None = None,
    ) -> Self: ...
    @classmethod
    def from_arrays(
        cls,
        left: (
            Sequence[OrderableT]
            | np_ndarray
            | ExtensionArray
            | Index[OrderableT]
            | Series[OrderableT]
        ),
        right: (
            Sequence[OrderableT]
            | np_ndarray
            | ExtensionArray
            | Index[OrderableT]
            | Series[OrderableT]
        ),
        closed: IntervalClosedType = "right",
        copy: bool = False,
        dtype: DtypeArg | None = None,
    ) -> Self: ...
    @classmethod
    def from_tuples(
        cls,
        data: Sequence[tuple[OrderableT, OrderableT]] | np_ndarray,
        closed: IntervalClosedType = "right",
        copy: bool = False,
        dtype: DtypeArg | None = None,
    ) -> Self: ...
    def __array__(
        self, dtype: NpDtype | None = None, copy: bool | None = None
    ) -> np_1darray_object: ...
    @overload
    @override
    def __getitem__(self, item: ScalarIndexer, /) -> IntervalOrNA: ...
    @overload
    def __getitem__(self, item: SequenceIndexer, /) -> Self: ...
    @override
    def item(self, index: int | None = None) -> IntervalOrNA: ...
    @override
    def __eq__(self, other: object, /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def __ne__(self, other: object, /) -> np_1darray_bool: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @property
    @override
    def dtype(self) -> IntervalDtype: ...
    @override
    def shift(self, periods: int = 1, fill_value: object = ...) -> IntervalArray: ...
    @override
    def take(  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-param-name-override] # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        indices: TakeIndexer,
        *,
        allow_fill: bool = False,
        fill_value: Interval | None = None,
        axis: None = None,  # only for compatibility, does nothing
        **kwargs: Any,
    ) -> Self: ...
    @property
    def left(self) -> Index: ...
    @property
    def right(self) -> Index: ...
    @property
    def length(self) -> Index: ...
    @property
    def mid(self) -> Index: ...
    def __arrow_array__(
        self, type: DtypeArg | None = None
    ) -> pa.ExtensionArray[Any]: ...
    @overload
    def contains(self, other: Series) -> Series[bool]: ...
    @overload
    def contains(
        self, other: BooleanArray | IntegerArray | FloatingArray
    ) -> BooleanArray: ...
    @overload
    def contains(
        self,
        other: (
            Orderables
            | NaTType
            | Sequence[Orderables]
            | DatetimeArray
            | TimedeltaArray
            | Index
            | np_ndarray
        ),
    ) -> np_1darray_bool: ...
    def to_tuples(self, na_tuple: bool = True) -> np_1darray_object: ...
