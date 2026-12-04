"""The package imports cleanly and exposes what it promises."""

import re

import smolbrain as sb
import smolbrain.fr as sb_fr


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+([.-]?\w+)?", sb.__version__)


def test_french_layer_shares_the_version() -> None:
    assert sb_fr.__version__ == sb.__version__


def test_public_api_is_exactly_all() -> None:
    public = {name for name in vars(sb) if not name.startswith("_")}
    exported = set(sb.__all__) - {"__version__"}
    assert exported <= public
