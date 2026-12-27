from datetime import (
    date as _date,
    datetime,
    timedelta,
    tzinfo as _tzinfo,
)
from typing import (
    Literal,
    Never,
    Self,
    TypeAlias,
    final,
    overload,
)

import numpy as np
from typing_extensions import override

from pandas._libs.missing import NAType
from pandas._libs.tslibs.period import Period
from pandas._typing import (
    Frequency,
    NpDtype,
    TimestampNonexistent,
    TimeUnit,
)

NaT: NaTType
iNaT: int
nat_strings: set[str]

_NaTComparisonTypes: TypeAlias = (
    datetime | timedelta | Period | np.datetime64 | np.timedelta64
)

@final
class NaTType(datetime):
    @property
    def value(self) -> int: ...
    @override
    def __hash__(self) -> int: ...
    @property
    def asm8(self) -> np.datetime64: ...
    def to_datetime64(self) -> np.datetime64: ...
    def to_numpy(
        self, dtype: NpDtype | None = None, copy: bool = False
    ) -> np.datetime64 | np.timedelta64: ...
    @property
    def is_leap_year(self) -> bool: ...
    @property
    def is_month_start(self) -> bool: ...
    @property
    def is_quarter_start(self) -> bool: ...
    @property
    def is_year_start(self) -> bool: ...
    @property
    def is_month_end(self) -> bool: ...
    @property
    def is_quarter_end(self) -> bool: ...
    @property
    def is_year_end(self) -> bool: ...
    @property
    def day_of_year(self) -> float: ...
    # TODO: remove dayofyear once pandas removes it; use day_of_year (pandas-dev/pandas#64729)
    @property
    def dayofyear(self) -> float: ...
    @property
    def days_in_month(self) -> float: ...
    # TODO: remove daysinmonth once pandas removes it; use days_in_month (pandas-dev/pandas#64729)
    @property
    def daysinmonth(self) -> float: ...
    @property
    def day_of_week(self) -> float: ...
    # TODO: remove dayofweek once pandas removes it; use day_of_week (pandas-dev/pandas#64729)
    @property
    def dayofweek(self) -> float: ...
    @property
    def week(self) -> float: ...
    @property
    def weekofyear(self) -> float: ...
    def day_name(self) -> float: ...
    def month_name(self) -> float: ...
    @override
    def weekday(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    @override
    def isoweekday(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
    def total_seconds(self) -> float: ...
    @override
    def today(self, tz: _tzinfo | str | None = None) -> NaTType: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride]
    @override
    def now(self, tz: _tzinfo | str | None = None) -> NaTType: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride]
    def to_pydatetime(self) -> NaTType: ...
    @override
    def date(self) -> NaTType: ...
    def round(
        self,
        freq: Frequency | timedelta,
        ambiguous: bool | Literal["raise"] | NaTType = "raise",
        nonexistent: TimestampNonexistent = "raise",
    ) -> NaTType: ...
    def floor(
        self,
        freq: Frequency | timedelta,
        ambiguous: bool | Literal["raise"] | NaTType = "raise",
        nonexistent: TimestampNonexistent = "raise",
    ) -> NaTType: ...
    def ceil(
        self,
        freq: Frequency | timedelta,
        ambiguous: bool | Literal["raise"] | NaTType = "raise",
        nonexistent: TimestampNonexistent = "raise",
    ) -> NaTType: ...
    def tz_convert(self) -> NaTType: ...
    def tz_localize(
        self,
        tz: _tzinfo | str | None,
        ambiguous: bool | Literal["raise"] | NaTType = "raise",
        nonexistent: TimestampNonexistent = "raise",
    ) -> NaTType: ...
    @override
    def replace(  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-method-override]
        self,
        year: int | None = None,
        month: int | None = None,
        day: int | None = None,
        hour: int | None = None,
        minute: int | None = None,
        second: int | None = None,
        microsecond: int | None = None,
        nanosecond: int | None = None,
        tzinfo: _tzinfo | None = None,
        fold: int | None = None,
    ) -> NaTType: ...
    @property
    @override
    def year(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    @property
    def quarter(self) -> float: ...
    @property
    @override
    def month(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    @property
    @override
    def day(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    @property
    @override
    def hour(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    @property
    @override
    def minute(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    @property
    @override
    def second(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    @property
    def millisecond(self) -> float: ...
    @property
    @override
    def microsecond(self) -> float: ...  # type: ignore[override] # pyright: ignore[reportIncompatibleMethodOverride] # pyrefly: ignore[bad-override] # ty: ignore[incompatible-property-override]
    @property
    def nanosecond(self) -> float: ...
    # inject Timedelta properties
    @property
    def days(self) -> float: ...
    @property
    def microseconds(self) -> float: ...
    @property
    def nanoseconds(self) -> float: ...
    # inject Period properties
    @property
    def qyear(self) -> float: ...
    @override
    @overload
    def __eq__(self, other: NAType, /) -> NAType: ...  # type: ignore[overload-overlap]
    @overload
    def __eq__(  # pyright: ignore[reportOverlappingOverload]
        self, other: object, /
    ) -> Literal[False]: ...
    @override
    @overload
    def __ne__(self, other: NAType, /) -> NAType: ...  # type: ignore[overload-overlap]
    @overload
    def __ne__(  # pyright: ignore[reportOverlappingOverload]
        self, other: object, /
    ) -> Literal[True]: ...
    @overload  # type: ignore[override]
    @override
    def __lt__(  # type: ignore[overload-overlap] # pyrefly: ignore[bad-override] # zuban: ignore[misc]
        self, other: _NaTComparisonTypes, /
    ) -> bool: ...
    @overload
    def __lt__(self, other: _date, /) -> Never: ...
    @overload  # type: ignore[override]
    @override
    def __le__(  # type: ignore[overload-overlap] # pyrefly: ignore[bad-override] # zuban: ignore[misc]
        self, other: _NaTComparisonTypes, /
    ) -> bool: ...
    @overload
    def __le__(self, other: _date, /) -> Never: ...
    @overload  # type: ignore[override]
    @override
    def __gt__(  # type: ignore[overload-overlap] # pyrefly: ignore[bad-override] # zuban: ignore[misc]
        self, other: _NaTComparisonTypes, /
    ) -> bool: ...
    @overload
    def __gt__(self, other: _date, /) -> Never: ...
    @overload  # type: ignore[override]
    @override
    def __ge__(  # type: ignore[overload-overlap] # pyrefly: ignore[bad-override] # zuban: ignore[misc]
        self, other: _NaTComparisonTypes, /
    ) -> bool: ...
    @overload
    def __ge__(self, other: _date, /) -> Never: ...
    def as_unit(self, unit: TimeUnit, round_ok: bool = True) -> Self: ...
