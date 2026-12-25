from typing import (
    Any,
    Generic,
    overload,
)

import numpy as np
from pandas.core.indexes.base import Index
from typing_extensions import override

from pandas._libs.lib import NoDefault
from pandas._typing import (
    S1,
    DTypeLike,
    GenericT,
    GenericT_co,
    Scalar,
    SupportsDType,
    np_1darray,
)

class ExtensionIndex(Index[S1], Generic[S1, GenericT_co]):
    @overload  # type: ignore[override]
    @override
    def to_numpy(  # pyrefly: ignore[bad-override]
        self,
        dtype: None = None,
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT_co]: ...
    @overload
    def to_numpy(
        self,
        dtype: np.dtype[GenericT] | SupportsDType[GenericT] | type[GenericT],
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray[GenericT]: ...
    @overload
    def to_numpy(  # pyright: ignore[reportIncompatibleMethodOverride] # ty: ignore[incompatible-method-override]
        self,
        dtype: DTypeLike,
        copy: bool = False,
        na_value: Scalar | NoDefault = ...,
        **kwargs: Any,
    ) -> np_1darray: ...
