# pandas-stubs Type Checking Philosophy

The goal of the pandas-stubs project is to provide type stubs for the public API
that represent the recommended ways of using pandas.  This is opposed to the
philosophy within the pandas source, as described in the
[pandas type hints guide](https://pandas.pydata.org/docs/development/contributing_codebase.html#type-hints), which
is to assist with the development of the pandas source code to ensure type safety within
that source.

Due to the methodology used by Microsoft to develop the original stubs, there are internal
classes, methods and functions that are annotated within the pandas-stubs project
that are incorrect with respect to the pandas source, but that have no effect on type
checking user code that calls the public API.

## Use of Generic Types

There are other differences that are extensions of the pandas API to assist in type
checking.  Two key examples are that `Series` and `Interval` are typed as generic types.

### Series are Generic

`Series` is declared as `Series[S1]` where `S1` is a `TypeVar` consisting of types normally
used within series, if that type can be inferred.  Consider the following example
that compares the values in a `Series` to an integer.

```python
s = pd.Series([1, 2, 3])
lt = s < 3
```

In the pandas source, `lt` is a `Series` with a `dtype` of `bool`.  In the pandas-stubs,
`s` is `Series[int]` and `lt` is `Series[bool]`.  This allows further type checking to
occur in other pandas methods.

This also allows type checking for operations on series that contain date/time data.  Consider
the following example that creates two series of datetimes with corresponding arithmetic.

```python
import pandas as pd
from typing import reveal_type

s1 = pd.Series(pd.to_datetime(["2022-05-01", "2022-06-01"]))
reveal_type(s1)
s2 = pd.Series(pd.to_datetime(["2022-05-15", "2022-06-15"]))
reveal_type(s2)
td = s1 - s2
reveal_type(td)
ssum = s1 + s2
```

The above code (without the `reveal_type()` statements) will get an error on the computation of `ssum` because it is
inappropriate to add two series containing `Timestamp` values.  The types will be
revealed by `mypy` as follows:

```text
ttest.py:5: note: Revealed type is "pandas.core.series.Series[pandas._libs.tslibs.timestamps.Timestamp]"
ttest.py:7: note: Revealed type is "pandas.core.series.Series[pandas._libs.tslibs.timestamps.Timestamp]"
ttest.py:9: note: Revealed type is "pandas.core.series.Series[pandas._libs.tslibs.timestamps.Timedelta]"
ttest.py:10: error: Unsupported operand types for + ("Series[Timestamp]" and "Series[Timestamp]")  [operator]
```

The type `Series[Timestamp]` is the result of creating a series from `pd.to_datetime()`, while
the type `Series[Timedelta]` is the result of subtracting two `Series[Timestamp]` as well as
the result of `pd.to_timedelta()`.

The optional second type parameter of `Series` records an explicit nullable
integer, floating-point or boolean dtype. For example,
`s = pd.Series([1, 2], dtype="Int64")` is typed as `Series[int, pd.Int64Dtype]`.
It can still be passed to a function expecting `Series[int]`. The one-argument
annotation leaves the dtype unspecified.

Both `Series` and `astype` (with the default `errors="raise"`) recognize
nullable dtype names and instances. For the example above, `s.diff()` and `s + 1`
keep the nullable integer dtype, while `s / 2` has dtype `pd.Float64Dtype`.
For `plain = pd.Series([1, 2])`, both `plain + s` and `s + plain` have type
`Series[int, pd.Int64Dtype]`. If the integer width is unknown, the result
dtype stays unspecified.

Use `check_series` to check the Series dtype separately from the scalar type.
Both a NumPy int64 Series and a nullable Int64 Series can yield `np.int64`
scalars. Include both parameters in `assert_type`, using `DtypeObj` when the
stubs leave the dtype unspecified.

```python
check_series(assert_type(plain + s, "pd.Series[int, pd.Int64Dtype]"), pd.Int64Dtype, np.int64)
```

### Progressive arithmetic typing for generic Series

Consider the following Series from a DataFrame:

```python
import pandas as pd
from typing import reveal_type

frame = pd.DataFrame({"timestamp": [pd.Timestamp(2025, 9, 15)], "tag": ["one"], "value": [1.0]})
values = frame["value"]
reveal_type(values)  # type checker: Series[Any], runtime: Series
new_values = values + 2

timestamps = frame["timestamp"]
reveal_type(timestamps - pd.Timestamp(2025, 7, 12))  # type checker: Series[Timedelta], runtime: Series

tags = frame["tag"]
reveal_type("suffix" + tags)  # type checker: Series[str], runtime: Series
```

Since these Series are taken from a DataFrame, all three of them, `values`, `timestamps`
and `tags`, are recognized by type checkers as `Series[Any]`.  The code snippet
runs fine at runtime.  In the stub for type checking, when there is only one
valid outcome, we provide the typing of this outcome as the result.  For
example, if a `Timestamp` is subtracted from a `Series[Any]`, or a `str`
is added to a `Series[Any]`, valid outcomes can only be `Series[Timedelta]` and
`Series[str]`, respectively, which will be realized when the left operands
are actually `Series[Timestamp]` and `Series[str]`, respectively.

Type checkers cannot see what a `Series[Any]` holds at runtime, so check that
these inferred types match your data.

When there are several possible valid outcomes of an arithmetic expression,
for example numeric types `Series[bool]`, `Series[int]`, etc., `Series[Any]`
will be given as the resulting type of the arithmetic operation.

### Interval is Generic

A pandas `Interval` can have `int`, `float`, `Timestamp` or `Timedelta` endpoints.
pandas-stubs tracks the type of an `Interval`, based on the arguments passed to the
`Interval` constructor.
This allows detecting inappropriate operations, such as adding an integer to an
interval of `Timestamp`s.

## Testing the Type Stubs

The tests in the `tests` directory are checked with `mypy`, `pyright`, `pyrefly`,
`ty` and `zuban` to validate the typing, and run with `pytest` to validate that the
code executes.  They assert return types with `assert_type()`.  `ty` and `zuban` skip
the files excluded in `pyproject.toml`.  Remove a file from the exclusion list
once it passes.  List individual files instead of using globs so that
`ty` checks new files by default.

Type checkers read `assert_type()`, but `pytest` does not: it is satisfied by any
expression.  The `check` helper from `tests/__init__.py`, imported as
`from tests import check`, also asserts the runtime type as the test runs:

```python
check(assert_type(left + right, "pd.Series[int]"), pd.Series, int)
```

The third argument is the expected dtype and is optional; it is checked with `isinstance`
against one representative element, so the example above assumes Python `int` elements —
use the numpy scalar type (for example `np.integer`) for numpy-backed data.  When the
target is a parameterized `np.ndarray[shape, dtype]`, `check` also verifies a fixed-length
tuple shape and a concrete `np.dtype[...]` dtype from the type arguments.

When a stub returns `Never`, verify it with `assert_type(expr, Never)`.  For
arithmetic operators returning `Never`, type checkers still check the rest of
the scope, so a bare assertion is fine.  Some `Never`-returning calls, however,
make everything after them unreachable, so type checkers stop checking the rest
of the block.  Wrap those assertions in an uncalled function, as in
`tests/indexes/test_indexes.py`:

```python
def test_multiindex_from_product_forbid_strings() -> None:
    """Test that passing strings directly to `MultiIndex.from_product` is forbidden."""
    if TYPE_CHECKING_INVALID_USAGE:

        def _0() -> None:  # pyright: ignore[reportUnusedFunction]
            assert_type(pd.MultiIndex.from_product(["12", "34"]), Never)
```

New tests follow these conventions:

- Wrap each `assert_type()` in `check`; a bare `assert_type()` is only for `Never`.
- Test types, not values: do not `assert` runtime values.  Checking values is
  pandas' job.
- Do not choose operands at runtime (`pytest.mark.parametrize`, `random.choice`):
  the type checkers then see only the union or alias.  Write one literal operand
  per line.
- Let the type checkers infer the inputs.  Do not annotate them or use `cast`:
  that hides an inference regression.
- Add cases to the method family's existing test file; create a file only for a
  new family or dtype, following `docs/tests.md`.  No section comments.
- Tests run with warnings as errors.  Test a warning that pandas emits with
  `pytest_warns_bounded` as in "Deprecated methods", never with bare
  `pytest.warns` or an ignore mark.  Ignore another library's warning with a
  `@pytest.mark.filterwarnings` mark on the test.

## Narrow vs. Wide Arguments

Argument annotations should be neither too narrow (rejecting valid arguments) nor
too wide (accepting invalid ones).  A too-narrow annotation is easy to test: fix the
stub and add the valid call that the type checker rejected to the tests.  A too-wide
annotation needs a test with invalid code, which type checkers must reject and
`pytest` must not run.

Here is an example that illustrates this concept, from `tests/scalars/test_interval.py`:

```python
i1 = pd.Interval(
    pd.Timestamp("2000-01-01"), pd.Timestamp("2000-01-03"), closed="both"
)
if TYPE_CHECKING_INVALID_USAGE:
    _01 = i1 + pd.Timestamp("2000-03-03")  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
```

Here `i1` is `pd.Interval[pd.Timestamp]`, and adding a `Timestamp` to it is
invalid.  The `if TYPE_CHECKING_INVALID_USAGE` guard keeps `pytest` from running the
line, and the canonical ignore sequence silences the expected errors.  If the stub
became too wide and accepted the addition, the ignores would be unused: mypy,
pyright and ty report unused ignore statements.
pyrefly (`unused-ignore = false`) and zuban (zubanls/zuban#300) do not.

## Deprecated methods

Mark a method that pandas deprecates with `@deprecated` from `typing_extensions`.
The message is a short hint naming the replacement, e.g.
`"Use DataFrame.itertuples instead."`, or `""` when there is none; do not copy
pandas' warning. Test the warning with `pytest_warns_bounded`, one statement per
block, and put
`# type: ignore[deprecated] # pyright: ignore[reportDeprecated] # pyrefly: ignore[deprecated] # ty: ignore[deprecated]`
on each deprecated call. Removed methods are not restored; deprecated arguments
get no `@deprecated`.

Set `lower` to the pandas release that first emits the warning (inclusive) and
`upper` to the release that removes it (exclusive, `"4.0.0"` for
`Pandas4Warning`). Both are compared against the base version of the installed
pandas, so development builds count as the release they lead to:

```python
with pytest_warns_bounded(
    Pandas4Warning,
    match="The 'lsuffix' and 'rsuffix' keywords in DataFrame.join are deprecated",
    lower="3.1.0",
    upper="4.0.0",
):
    df1.join(df2, lsuffix="_left", rsuffix="_right")
```

## Using ignore comments

Type checkers report errors

- when writing negative tests to reject invalid behavior (inside a
  `TYPE_CHECKING_INVALID_USAGE` block),
- when writing `overload`s that return incompatible return values, or
- when type checkers have bugs themselves.

Since type checkers behave slightly differently, we use separate ignore comments
for them.

- If `mypy` reports an error, please use `# type: ignore[<error code>]`
- If `pyright` reports an error, please use `# pyright: ignore[<error code>]`
- If `pyrefly` reports an error, please use `# pyrefly: ignore[<error code>]`
- If `ty` reports an error, please use `# ty: ignore[<error code>]`
- If `zuban` reports an error that `# type: ignore[<error code>]` does not already cover, please use `# zuban: ignore[<error code>]`, placed last, with `# TODO: zubanls/zuban#<N>` on the line above.  An existing issue is fine, e.g. zubanls/zuban#150 for `func-returns-value` on `assert_type(<call returning None>, None)`.  When the stub and the test are right, do not exclude the file again or rewrite the test to please `zuban`.

If type checkers report errors, for example, inside a `TYPE_CHECKING_INVALID_USAGE`
block, please ensure that the comment for mypy comes first:
`# type: ignore[<error code>] # pyright: ignore[<error code>] # pyrefly: ignore[<error code>] # ty: ignore[<error code>]`,
optionally followed by `# zuban: ignore[<error code>]`.

To remove an entry from `[tool.zuban] exclude` in `pyproject.toml`, run both
`poe zuban` and `poe zuban_dist`, and check Python 3.11, where CI installs
numpy < 2.5 (pandas-dev/pandas-stubs#2142).

One special case: an uncalled helper function that contains a `Never` assertion
needs `# pyright: ignore[reportUnusedFunction]` on its `def` line.  This is not
part of the canonical multi-checker sequence.
