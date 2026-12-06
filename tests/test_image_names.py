"""Card image lookup: 17Lands names that Scryfall spells differently still find their image."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sealed_lab.ingest import images  # noqa: E402


def test_spaced_ellipsis_is_asked_and_matched_as_scryfall_prints_it(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_HOME", str(tmp_path))
    monkeypatch.delenv("SEALED_LAB_NO_IMAGES", raising=False)
    monkeypatch.setattr(images, "_urls", {})
    monkeypatch.setattr(images, "_failed", set())
    monkeypatch.setattr(images, "_cool_until", [0.0])
    asked: list[list[dict]] = []

    def collection(ids):
        asked.append(ids)
        known = {"All Good Things...": "https://cards.scryfall.io/normal/agt.jpg", "Fire // Ice": "https://cards.scryfall.io/normal/fi.jpg"}
        out = []
        for i in ids:
            for full, url in known.items():
                if full.split(" // ")[0] == i["name"]:
                    out.append(dict(name=full, image_uris=dict(normal=url)))
        return out, False

    monkeypatch.setattr(images, "_collection", collection)
    assert images._ask_name("All Good Things . . .") == "All Good Things..."
    assert images._ask_name("Wait. . . What?") == "Wait... What?"
    assert images.resolve_urls("TST", ["All Good Things . . .", "Fire // Ice"]) == 2
    assert asked[0][0] == dict(name="All Good Things...", set="tst")
    m = images._url_map("TST")
    assert m["All Good Things . . ."].endswith("agt.jpg") and m["Fire // Ice"].endswith("fi.jpg")
