from typing import (
    Any,
    overload,
)

from pandas import (
    DataFrame,
    Series,
)
from pandas.core.window.rolling import (
    BaseWindow,
    BaseWindowGroupBy,
)
from typing_extensions import override

from pandas._typing import (
    EWMAggFuncTypeFrame,
    EWMAggFuncTypeSeriesToFrame,
    EWMAggName,
    NDFrameT,
    WindowingEngine,
    WindowingEngineKwargs,
)

class ExponentialMovingWindow(BaseWindow[NDFrameT]):
    def mean(
        self,
        numeric_only: bool = False,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
    ) -> NDFrameT: ...
    def sum(
        self,
        numeric_only: bool = False,
        engine: WindowingEngine = None,
        engine_kwargs: WindowingEngineKwargs = None,
    ) -> NDFrameT: ...
    def std(self, bias: bool = False, numeric_only: bool = False) -> NDFrameT: ...
    def var(self, bias: bool = False, numeric_only: bool = False) -> NDFrameT: ...
    def cov(
        self,
        other: DataFrame | Series | None = None,
        pairwise: bool | None = None,
        bias: bool = False,
        numeric_only: bool = False,
    ) -> NDFrameT: ...
    def corr(
        self,
        other: DataFrame | Series | None = None,
        pairwise: bool | None = None,
        numeric_only: bool = False,
    ) -> NDFrameT: ...
    @overload  # type: ignore[override]
    @override
    def aggregate(
        self: BaseWindow[Series],
        func: EWMAggName,
        *args: Any,
        **kwargs: Any,
    ) -> Series: ...
    @overload
    def aggregate(
        self: BaseWindow[Series],
        func: EWMAggFuncTypeSeriesToFrame[Any],
        *args: Any,
        **kwargs: Any,
    ) -> DataFrame: ...
    @overload
    def aggregate(  # pyright: ignore[reportIncompatibleMethodOverride]
        self: BaseWindow[DataFrame],
        func: EWMAggFuncTypeFrame[Any],
        *args: Any,
        **kwargs: Any,
    ) -> DataFrame: ...
    agg = aggregate  # type: ignore[assignment]

class ExponentialMovingWindowGroupBy(
    BaseWindowGroupBy[NDFrameT], ExponentialMovingWindow[NDFrameT]
): ...
