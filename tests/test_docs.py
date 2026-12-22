"""The public pages: every link, heading and picture exists (and is part of the public copy), tables are whole, and no page uses the name of a
button or tab the app no longer has."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["README.md", *(f"docs/{n}.md" for n in ("GETTING_STARTED", "GUIDE", "HOW_IT_WORKS", "SECURITY", "CONTRIBUTING", "DEVELOPING", "CHANGELOG")),
         "docs/format_discovery/METHODS.md"]
OLD_NAMES = ("Format Explorer", "Auto-watch", "Color fit first", "Deck score tab", "These are right", "Remove this card")       # (the change list may name them)


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _anchor(heading: str) -> str:
    """GitHub's anchor of a heading."""
    plain = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", plain).replace(" ", "-")


def _anchors(rel: str) -> set[str]:
    return {_anchor(h) for h in re.findall(r"^#+ (.+)$", _text(rel), re.M)}


def _public_patterns():
    spec = importlib.util.spec_from_file_location("_docs_export_public", ROOT / "tools" / "export_public.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("page", PAGES)
def test_every_link_and_picture_of_a_page_exists_and_is_public(page):
    ep, text, bad = _public_patterns(), _text(page), []
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    for url in targets:
        if re.match(r"(https?|mailto):", url):
            continue
        path, _, frag = url.partition("#")
        target = ((ROOT / page).parent / path).resolve() if path else ROOT / page
        if not target.exists():
            bad.append(f"{url}: no such file")
            continue
        rel = target.relative_to(ROOT).as_posix()
        if not ep.selected([rel]):
            bad.append(f"{url}: not part of the public copy")
        if frag and rel.endswith(".md") and frag not in _anchors(rel):
            bad.append(f"{url}: no such heading")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("page", PAGES)
def test_no_table_is_cut_in_two(page):
    lines = _text(page).split("\n")
    cut = [i + 1 for i in range(1, len(lines) - 2)
           if lines[i].strip() == "" and lines[i - 1].startswith("|") and lines[i + 1].startswith("|") and not re.match(r"\|\s*:?-", lines[i + 2])]
    assert not cut, f"{page}: a blank line inside a table at line {cut}"


@pytest.mark.parametrize("page", [p for p in PAGES if not p.endswith("CHANGELOG.md")])
def test_no_page_uses_a_name_the_app_no_longer_has(page):
    found = [n for n in OLD_NAMES if n in _text(page)]
    assert not found, f"{page} still says {found}"


def test_every_example_question_of_the_walkthrough_is_understood(monkeypatch):
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0")
    from sealed_lab import ask
    from sealed_lab.gui import fake_api

    fake_api.reset()
    v = fake_api._ask_tables("HOB")[0]
    step = _text("docs/GETTING_STARTED.md").split("Ask your own question")[1].split("\n---")[0]
    examples = [q for line in step.split("\n") if line.startswith("- ") for q in re.findall(r"\*([^*]+)\*", line)]
    assert len(examples) >= 5
    for q in examples:                                                          # (the test set has other cards)
        r = ask.parse(q.replace("Conquest Mission", "Dawn Drake").replace("Locutus", "Ember Knight").replace("artifacts", "creatures"), v)
        assert r.query is not None and not r.unread, q
