from contextlib import (
    nullcontext,
    suppress,
)

import pytest

from tests import pytest_warns_bounded


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("3.0.6", False),
        ("3.1.0.dev0", True),
        ("3.1.0rc0", True),
        ("3.1.0", True),
        ("3.2.0.dev0", True),
        ("3.2.0rc1", True),
        ("4.0.0.dev0", False),
        ("4.0.0rc0", False),
        ("4.0.0", False),
    ],
)
def test_pytest_warns_bounded_bounds(version: str, expected: bool) -> None:
    cm = pytest_warns_bounded(
        UserWarning, "foo", lower="3.1.0", upper="4.0.0", version_str=version
    )
    assert isinstance(cm, pytest.WarningsRecorder) is expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("3.0.6", nullcontext),
        ("4.0.0", suppress),
    ],
)
def test_pytest_warns_bounded_upper_exception(
    version: str, expected: type[object]
) -> None:
    cm = pytest_warns_bounded(
        UserWarning,
        "foo",
        lower="3.1.0",
        upper="4.0.0",
        version_str=version,
        upper_exception=AttributeError,
    )
    assert isinstance(cm, expected)
