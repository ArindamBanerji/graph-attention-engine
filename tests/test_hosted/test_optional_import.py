"""The numpy core must import without the hosted extra installed."""
from __future__ import annotations

import subprocess
import sys


def test_core_import_does_not_load_hosted_dependencies() -> None:
    program = """
import sys

class BlockHostedDependencies:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'httpx' or fullname.startswith('httpx.'):
            raise ModuleNotFoundError(fullname)
        if fullname == 'pydantic' or fullname.startswith('pydantic.'):
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, BlockHostedDependencies())
import gae
import graph_attention_engine
assert gae.__version__ == '0.11.1'
assert 'httpx' not in sys.modules and 'pydantic' not in sys.modules
try:
    from graph_attention_engine.hosted import JMClient
except ModuleNotFoundError:
    pass
else:
    raise AssertionError('Hosted import unexpectedly succeeded without its dependencies')
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
