import re

import differt_core


def test_version() -> None:
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", differt_core.__version__)
    assert match is not None
    assert tuple(int(g) for g in match.groups()) == differt_core.__version_info__
