"""Optional experiment-only recorder; normal Harness receives no hooks."""
from pathlib import Path

from .common import write_json


def record(directory, *, context=None, visibility=None, request=None, response=None, evaluation=None):
    path = Path(directory)
    for name, value in (("context", context), ("visibility", visibility), ("request", request),
                        ("response", response), ("evaluation", evaluation)):
        if value is not None:
            write_json(path / (name + ".json"), value)
