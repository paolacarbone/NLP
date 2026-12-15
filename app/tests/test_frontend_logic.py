"""The bits of browser code that carry real logic, exercised through node.

Most of the frontend is rendering, which needs a browser to test meaningfully.
But three helpers decide whether data survives, and those are plain functions
with no DOM in them — so they can be run directly and should be, because each
one already had a bug that lost or misdirected data:

  * debounceEach — a single shared timer silently dropped an edit whenever the
    reviewer moved from one row to another;
  * safePath — encodeURI leaves "#" and "?" alone, so a record id containing
    either addressed a different record, or none;
  * esc — everything rendered goes through it.

Skipped rather than failed if node is unavailable, so the Python suite still
runs on a machine without it.
"""

import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parent.parent / "frontend" / "js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node is not installed")


def run_js(body: str, *, using: list[tuple[str, str]]) -> dict:
    """Run a snippet with the named functions lifted out of the real modules.

    The functions are extracted from the shipped source rather than copied here,
    so a test cannot pass against a version of the code that no longer exists.
    """
    preamble = []
    for filename, function in using:
        source = (JS / filename).read_text(encoding="utf-8")
        # Works for exported and module-private functions alike — safePath is
        # not exported, and inlining a copy of it here would let the test pass
        # against code that no longer exists.
        for prefix in (f"export function {function}", f"function {function}"):
            if prefix in source:
                start = source.index(prefix)
                break
        else:
            raise AssertionError(f"{function} not found in {filename}")
        end = source.index("\n}", start) + 2
        preamble.append(source[start:end].replace("export ", ""))

    script = "\n".join(preamble) + "\n" + textwrap.dedent(body)
    result = subprocess.run(["node", "--input-type=module", "-e", script],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestEachCellSavesIndependently:
    """The bug: one shared debounce timer. Typing in a row and then moving to
    another cancelled the first row's pending save. No error, no sign on screen,
    the edit simply never happened."""

    def test_two_cells_edited_in_quick_succession_both_save(self):
        out = run_js("""
            const saved = [];
            const d = debounceEach((k, v) => saved.push(`${k}=${v}`), 10);
            d("row1:value", "row1", "A");
            d("row2:value", "row2", "B");
            setTimeout(() => console.log(JSON.stringify({saved: saved.sort()})), 50);
        """, using=[("utils.js", "debounceEach")])
        assert out["saved"] == ["row1=A", "row2=B"]

    def test_the_same_cell_typed_twice_saves_once_with_the_latest(self):
        out = run_js("""
            const saved = [];
            const d = debounceEach((k, v) => saved.push(`${k}=${v}`), 10);
            d("row1:value", "row1", "A");
            d("row1:value", "row1", "AB");
            d("row1:value", "row1", "ABC");
            setTimeout(() => console.log(JSON.stringify({saved})), 50);
        """, using=[("utils.js", "debounceEach")])
        assert out["saved"] == ["row1=ABC"], "one request per cell, latest value"

    def test_many_cells_at_once_all_survive(self):
        out = run_js("""
            const saved = [];
            const d = debounceEach((k) => saved.push(k), 10);
            for (let i = 0; i < 25; i++) d(`row${i}`, `row${i}`);
            setTimeout(() => console.log(JSON.stringify({n: saved.length})), 60);
        """, using=[("utils.js", "debounceEach")])
        assert out["n"] == 25


class TestIdentifiersSurviveTheUrl:
    """Sample and record ids are built from material names taken out of papers,
    so they contain whatever the authors wrote."""

    def test_slashes_and_colons_are_left_alone(self):
        """The routes are :path routes — escaping "/" would break them."""
        out = run_js("""
            console.log(JSON.stringify({p: safePath("10.1007/x::r0052")}));
        """, using=[("api.js", "safePath")])
        assert out["p"] == "10.1007/x::r0052"

    @pytest.mark.parametrize("raw,expected", [
        ("a#b", "a%23b"),      # a fragment would truncate the whole path
        ("a?b", "a%3Fb"),      # a query string would do the same
        ("A B", "A%20B"),
        ("5%", "5%25"),
    ])
    def test_characters_that_would_break_the_path_are_escaped(self, raw, expected):
        out = run_js(f"""
            console.log(JSON.stringify({{p: safePath({json.dumps(raw)})}}));
        """, using=[("api.js", "safePath")])
        assert out["p"] == expected


class TestEscaping:
    """Everything rendered goes through esc(). Paper text is full of <, > and &
    — "M<sub>w</sub>" appears in real captions."""

    @pytest.mark.parametrize("raw,expected", [
        ("<script>alert(1)</script>",
         "&lt;script&gt;alert(1)&lt;/script&gt;"),
        ('a "quoted" value', "a &quot;quoted&quot; value"),
        ("it's", "it&#39;s"),
        ("M<sub>w</sub> & M<sub>n</sub>",
         "M&lt;sub&gt;w&lt;/sub&gt; &amp; M&lt;sub&gt;n&lt;/sub&gt;"),
        ("0,96 ± 0,01", "0,96 ± 0,01"),
    ])
    def test_dangerous_characters_are_neutralised(self, raw, expected):
        out = run_js(f"""
            console.log(JSON.stringify({{e: esc({json.dumps(raw)})}}));
        """, using=[("utils.js", "esc")])
        assert out["e"] == expected

    def test_ampersand_is_escaped_first(self):
        """Escaping "&" after "<" would double-encode into &amp;lt;."""
        out = run_js("""
            console.log(JSON.stringify({e: esc("&lt;")}));
        """, using=[("utils.js", "esc")])
        assert out["e"] == "&amp;lt;"
