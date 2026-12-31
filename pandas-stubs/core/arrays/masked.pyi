from typing import (
    Any,
    Literal,
    Self,
    overload,
)

from numpy import typing as npt
from pandas.core.arrays import ExtensionArray as ExtensionArray
from pandas.core.series import Series
from typing_extensions import override

from pandas._libs.missing import NAType
from pandas._typing import (
    AxisInt,
    DtypeArg,
    NpDtype,
    Scalar,
    ScalarIndexer,
    SequenceIndexer,
    TakeIndexer,
    np_1darray,
)

class BaseMaskedArray(ExtensionArray):
    @overload
    @override
    def __getitem__(self, item: ScalarIndexer, /) -> Any: ...
    @overload
    def __getitem__(self, item: SequenceIndexer, /) -> Self: ...
    def __invert__(self) -> Self: ...
    @override
    def to_numpy(
        self,
        dtype: npt.DTypeLike | None = None,
        copy: bool = False,
        na_value: Scalar = ...,
    ) -> np_1darray: ...
    __array_priority__: int = 1000
    @override
    def take(  # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-param-name-override] # ty: ignore[lost-keyword-for-regular-parameter]
        self,
        indexer: TakeIndexer,
        *,
        allow_fill: bool = False,
        fill_value: Scalar | None = None,
        axis: AxisInt = 0,
    ) -> Self: ...
    def __array__(
        self, dtype: NpDtype | None = None, copy: bool | None = None
    ) -> np_1darray: ...
    def __arrow_array__(self, type: DtypeArg | None = None) -> Any: ...
    def value_counts(self, dropna: bool = True) -> Series[int]: ...
    @overload
    def any(
        self, *, skipna: Literal[True] = True, axis: AxisInt | None = 0, **kwargs: Any
    ) -> bool: ...
    @overload
    def any(
        self, *, skipna: bool, axis: AxisInt | None = 0, **kwargs: Any
    ) -> bool | NAType: ...
    @overload
    def all(
        self, *, skipna: Literal[True] = True, axis: AxisInt | None = 0, **kwargs: Any
    ) -> bool: ...
    @overload
    def all(
        self, *, skipna: bool, axis: AxisInt | None = 0, **kwargs: Any
    ) -> bool | NAType: ...
