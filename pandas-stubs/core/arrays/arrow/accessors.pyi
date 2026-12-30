from abc import ABCMeta
from typing import (
    overload,
    type_check_only,
)

from pandas.core.arrays.arrow.dtype import ArrowDtype
from pandas.core.frame import DataFrame
from pandas.core.series import Series
from pyarrow.compute import Expression

class ListAccessor(metaclass=ABCMeta):
    def __init__(self, data: Series | None = None) -> None: ...
    def len(self) -> Series[int]: ...
    def flatten(self) -> Series: ...
    def __getitem__(self, key: int | slice, /) -> Series: ...
    def __iter__(self) -> None: ...

@type_check_only
class ListDescriptor:
    @overload
    def __get__(self, instance: Series, owner: type[Series], /) -> ListAccessor: ...
    @overload
    def __get__(self, instance: None, owner: type[Series], /) -> type[ListAccessor]: ...

class StructAccessor(metaclass=ABCMeta):
    def __init__(self, data: Series | None = None) -> None: ...
    @property
    def dtypes(self) -> Series[ArrowDtype]: ...
    @overload
    def field(
        self,
        name_or_index: (
            str | bytes | int | Expression | list[str] | list[bytes] | list[int]
        ),
    ) -> Series: ...
    @overload
    def field(
        self, name_or_index: list[str | bytes | int] | tuple[str | bytes | int, ...]
    ) -> Series: ...
    def explode(self) -> DataFrame: ...

@type_check_only
class StructDescriptor:
    @overload
    def __get__(self, instance: Series, owner: type[Series], /) -> StructAccessor: ...
    @overload
    def __get__(
        self, instance: None, owner: type[Series], /
    ) -> type[StructAccessor]: ...
