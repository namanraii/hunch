"""The package imports on a machine with no GPU."""

from hunch import __version__


def test_version_is_set() -> None:
    assert __version__ == "0.1.0"
