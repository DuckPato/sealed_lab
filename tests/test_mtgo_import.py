"""MTGO deck import: .dek (XML) and .txt files read into the Deck Builder; a pasted .dek reads like Arena text."""
from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import fake_api, widgets as W, workers  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402


@pytest.fixture
def app():
    a = QApplication.instance() or QApplication([])
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.001"
    return a


def _wait_until(pred, timeout: float = 15.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


@pytest.fixture
def win(app, tmp_path):
    old_dd, old_mode = fake_api.fake_data_dir, fake_api.my_events_mode
    dd = tmp_path / "17lands"
    dd.mkdir()
    fake_api.fake_data_dir = str(dd)
    fake_api.reset()
    W.new_settings().clear()
    w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    w.show()
    _wait_until(lambda: w.sets_tab.set_table.rowCount() >= 2 and not w.sets_tab.busy, what="initial sets")
    yield w
    try:
        for t in (w.sets_tab, w.pool_tab, w.report_tab, w.deck_search_tab, w.draft_assistant_tab, w.my_events_tab):
            t.wait(3000)
        w.pool_tab.recent_task.wait(3000)
        w.close()
        w.deleteLater()
        QApplication.processEvents()
    finally:
        workers.set_closing(False)
        fake_api.fake_data_dir, fake_api.my_events_mode = old_dd, old_mode


DEK = """<?xml version="1.0" encoding="utf-8"?>
<Deck xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <NetDeckID>0</NetDeckID>
  <PreconstructedDeckID>0</PreconstructedDeckID>
  <Cards CatID="101" Quantity="2" Sideboard="false" Name="Lightning Bolt" Annotation="0" />
  <Cards CatID="102" Quantity="8" Sideboard="false" Name="Mountain" Annotation="0" />
  <Cards CatID="103" Quantity="1" Sideboard="true" Name="Fire/Ice" Annotation="0" />
  <Cards CatID="104" Quantity="1" Sideboard="true" Name="J&#246;tun&apos;s Rage" Annotation="0" />
</Deck>
"""


def test_dek_and_txt_files_are_read():
    from sealed_lab.deck.arena import is_mtgo_dek, parse_arena, parse_mtgo

    assert is_mtgo_dek(DEK) and not is_mtgo_dek("4 Shock\n")
    main, side = parse_mtgo(DEK)
    assert main == {"Lightning Bolt": 2, "Mountain": 8}
    assert side == {"Fire // Ice": 1, "Jötun's Rage": 1}
    assert parse_arena(DEK) == (main, side)                                    # pasted into the box, it reads the same
    assert parse_mtgo("4 Shock\n17 Mountain\n\nSideboard:\n1 Opt\n") == ({"Shock": 4, "Mountain": 17}, {"Opt": 1})
    assert parse_mtgo("4 Shock\n\n1 Opt") == ({"Shock": 4}, {"Opt": 1})        # MTGO's .txt: a blank line before the sideboard
    assert parse_mtgo("") == ({}, {}) and parse_mtgo("<Deck></Deck>") == ({}, {})


def test_the_deck_builder_imports_an_mtgo_file(win, tmp_path):
    pt = win.pool_tab
    assert pt.mtgo_action in pt.more_menu.actions()
    f = tmp_path / "my deck.dek"
    f.write_text(DEK.replace("Lightning Bolt", "Fire // Ice"), encoding="utf-8")
    assert pt.import_mtgo_file(str(f))
    txt = pt.text.toPlainText()
    assert txt.startswith("Deck\n2 Fire // Ice\n8 Mountain") and "\nSideboard\n1 Fire // Ice" in txt
    assert "Imported 12 cards from my deck.dek" in pt.import_msg.text()
    g = tmp_path / "deck.txt"
    g.write_bytes("4 Mountain\r\n\r\n1 Fire/Ice\r\n".encode("utf-16"))         # MTGO may save its text as UTF-16
    assert pt.import_mtgo_file(str(g)) and "Imported 5 cards" in pt.import_msg.text()
    bad = tmp_path / "notes.txt"
    bad.write_text("hello", encoding="utf-8")
    assert not pt.import_mtgo_file(str(bad)) and "No cards found in notes.txt" in pt.import_msg.text()
    assert not pt.import_mtgo_file(str(tmp_path / "missing.dek")) and "Could not read" in pt.import_msg.text()
