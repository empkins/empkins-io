import importlib
from pathlib import Path

import empkins_io
import pytest

MODULES = [
    ".".join(p.relative_to(Path(empkins_io.__file__).parent.parent).with_suffix("").parts).removesuffix(".__init__")
    for p in Path(empkins_io.__file__).parent.rglob("*.py")
]


@pytest.mark.parametrize("module", sorted(MODULES))
def test_package_module_imports(module):
    importlib.import_module(module)
