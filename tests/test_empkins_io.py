from importlib.metadata import version

from empkins_io import __version__


def test_version():
    assert __version__ == version("empkins-io")
