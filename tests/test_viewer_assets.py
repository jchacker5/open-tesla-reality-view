"""The viewer's ES modules resolve offline: every three.js add-on that viewer/look.js (and the add-ons
it pulls in) imports is vendored, and look.js is installed next to the page."""

import re
from pathlib import Path

from tsplat import __main__ as cli

VIEWER = Path(__file__).resolve().parents[1] / "viewer"
ADDONS = VIEWER / "vendor" / "three" / "addons"


def _imports(js: str) -> list[str]:
    return re.findall(r"""(?:from\s+|import\()\s*["']([^"']+)["']""", js)


def test_look_addons_are_vendored_with_their_imports():
    specs = _imports((VIEWER / "look.js").read_text())
    todo = [ADDONS / s.removeprefix("three/addons/") for s in specs if s.startswith("three/addons/")]
    assert todo, "look.js imports no three.js add-ons"
    seen = set()
    while todo:
        f = todo.pop().resolve()
        if f in seen:
            continue
        seen.add(f)
        assert f.is_file(), f"missing vendored add-on {f.relative_to(VIEWER)}"
        todo += [f.parent / s for s in _imports(f.read_text()) if s.startswith(".")]
    assert len(seen) >= 5


def test_page_loads_look_module_and_install_copies_it():
    page = (VIEWER / "index.html").read_text()
    assert "./look.js" in page
    assert "./scene.js" in page
    assert "look.js" in cli.VIEWER_FILES and "scene.js" in cli.VIEWER_FILES
    assert (VIEWER / "scene.js").is_file()
