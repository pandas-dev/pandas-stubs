from typing import (
    Any,
    Self,
)

from pandas.core.arrays.base import ExtensionArray
from pandas.core.series import Series
from typing_extensions import override

from pandas._libs.arrays import NDArrayBacked
from pandas._typing import (
    AxisInt,
    Scalar,
    TakeIndexer,
)

class NDArrayBackedExtensionArray(NDArrayBacked, ExtensionArray):
    @property
    @override
    def shape(self) -> tuple[int]: ...
    def argmin(self, axis: AxisInt = 0, skipna: bool = True) -> int: ...
    def argmax(self, axis: AxisInt = 0, skipna: bool = True) -> int: ...
    @override
    def take(
        self,
        indices: TakeIndexer,
        *,
        allow_fill: bool = False,
        fill_value: Any = None,
        axis: AxisInt = 0,
    ) -> Self: ...
    def insert(self, loc: int, item: Scalar) -> Self: ...
    def value_counts(self, dropna: bool = True) -> Series[int]: ...
