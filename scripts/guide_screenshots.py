"""Screenshots for GETTING_STARTED.md: the first-time walkthrough (download a set, calculate it, build a deck from a pool, look a
card up, then the Draft mode, the Draft Assistant and My Events), taken offscreen on the built-in example backend.  The example set "TST" and its cards are invented, so no real data,
folder or name of anyone's appears.  Never touches the real app home or settings.

    python scripts/guide_screenshots.py [OUTDIR]          (default docs/guide_images)
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ["SEALED_LAB_FAKE_API"] = "1"
os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
os.environ["SEALED_LAB_NO_DATASET_CHECK"] = "1"
os.environ["SEALED_LAB_NO_UPDATE_CHECK"] = "1"
_TMP = Path(tempfile.mkdtemp(prefix="sealed_lab_guide_"))
os.environ["SEALED_LAB_SETTINGS"] = str(_TMP / "settings.ini")
os.environ["SEALED_LAB_HOME"] = str(_TMP / "home")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SIZE = (1400, 900)
SHOWN_DATA_DIR = r"C:\Users\you\Documents\17lands"     # what the screenshots show instead of the scratch folder


def pump(app, seconds: float = 0.4) -> None:
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        time.sleep(0.004)


def until(app, pred, timeout: float = 30.0, what: str = "") -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if pred():
            return
        time.sleep(0.004)
    raise SystemExit(f"timeout: {what}")


def scrub(win, data_dir: Path) -> None:
    """Show a neutral data folder instead of the scratch one, wherever a label names it."""
    from PySide6.QtWidgets import QLabel

    variants = {str(data_dir), str(data_dir).replace("\\", "/"), data_dir.as_posix()}
    for lab in win.findChildren(QLabel):
        full = lab.full_text() if hasattr(lab, "full_text") else lab.text()
        new = full
        for v in variants:
            new = new.replace(v, SHOWN_DATA_DIR)
        if new != full:
            lab.setText(new)
        tip = lab.toolTip()
        if any(v in tip for v in variants):
            for v in variants:
                tip = tip.replace(v, SHOWN_DATA_DIR)
            lab.setToolTip(tip)


def pool_text(fake_api) -> str:
    """A sealed pool as Arena exports it before you build: every card under "Deck" (all invented TST cards)."""
    cards = [(i, d) for i, d in fake_api._CARDS.items() if not d["is_land"]]
    return "\n".join(["Deck", *[f"1 {d['name']} (TST) {i + 1}" for i, d in cards]]) + "\n"


def tidy_example(fake_api) -> None:
    """The example backend is made for tests: give its placeholder cards a creature type and drop a test-only sentence."""
    orig = fake_api.card_info

    def card_info(set_code: str) -> dict:
        out = orig(set_code)
        for e in out.values():
            if e.get("types") == "Creature - Fake":
                e["types"] = "Creature - " + e["name"].split()[1]
        return out
    fake_api.card_info = card_info
    family = fake_api._fake_family

    def fake_family(*a, **kw) -> dict:
        d = family(*a, **kw)
        if d.get("archetype") == "Fake Fliers":
            d["archetype"] = "Fliers"
        return d
    fake_api._fake_family = fake_family
    calc = fake_api.calculate_set

    def calculate_set(*a, **kw):
        st = calc(*a, **kw)
        for m in fake_api._models.values():
            m["warnings"] = []                             # (the example's own note about its quick bootstrap)
        return st
    fake_api.calculate_set = calculate_set
    fake_api.FAKE_WRITTEN_TEXT = fake_api.FAKE_WRITTEN_TEXT.replace(
        "; *this paragraph* has no numbers, so it needs no tag.", ".")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "guide_images"
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtWidgets import QApplication

    from sealed_lab.gui import fake_api
    from sealed_lab.gui.app import MainWindow
    from sealed_lab.gui.widgets import Collapsible, apply_theme

    app = QApplication([])
    apply_theme(app, "light")
    tidy_example(fake_api)
    data = _TMP / "17lands"
    data.mkdir()
    fake_api.fake_data_dir = str(data)
    # first start: nothing tracked yet; 17lands lists the example set TST (and another one)
    fake_api._files.clear()
    fake_api._models.clear()
    fake_api.untracked_remote[:] = [dict(set_code="TST", events=["PremierDraft", "Sealed", "TradSealed"]),
                                    dict(set_code="ABC", events=["PremierDraft", "Sealed"])]
    win = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    win._status.setText("")                                # not "fake backend"
    win.pool_tab.detector.timer.setInterval(5)
    win.resize(*SIZE)
    win.show()
    st = win.sets_tab
    until(app, lambda: st.set_table.rowCount() >= 2 and not st.busy, what="sets listed")

    def shot(name: str, card=None, at=(0, 0)) -> None:
        """Save the window; `card` is a hover card to show at `at` (it is its own window, so the grab of the main one misses it)."""
        win.resize(*SIZE)
        win.statusBar().clearMessage()
        pump(app, 0.4)
        scrub(win, data)
        pump(app, 0.1)
        p = out / f"{name}.png"
        pm = win.grab()
        if card is not None:
            from PySide6.QtGui import QPainter

            q = QPainter(pm)
            q.drawPixmap(*at, card.grab_image())
            q.end()
        pm.save(str(p))
        print(p)

    def pick(code: str) -> None:
        st._select_code(code)
        pump(app, 0.6)

    # 1. Sets tab at first start: TST is not added yet (17lands has it) -> Add
    win.tabs.setCurrentWidget(st)
    if not st.more_sets_btn.isChecked():
        st.more_sets_btn.setChecked(True)
    until(app, lambda: "add" in st.row_action_buttons("TST"), what="the Add button")
    pick("TST")
    shot("01_sets_first_start")
    # 2. one click: it downloads ...
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.3"
    st.row_action_buttons("TST")["add"].click()
    until(app, lambda: st.downloading == "TST" and st.run_frac > 0.3, what="downloading")
    shot("02_sets_downloading")
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.08"
    # 3. ... and calculates by itself
    until(app, lambda: st.running == "TST" and st.run_frac > 0.45, 60, "calculating")
    shot("03_sets_calculating")
    os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
    until(app, lambda: not st.busy, 120, "calculated")
    pick("TST")
    until(app, lambda: "TST" in st.overviews, what="overview")
    shot("04_sets_ready")
    # newer data on 17lands: the line at the top and the Update button of the set
    new = [fake_api.make_dataset_item("TST", "game", "TradSealed", "updated", 24_000_000)]
    win.datasets.populate(new)
    win.datasets.checkCompleted.emit(new)
    pump(app, 0.4)
    shot("05_sets_update")
    win.datasets.hide_panel()
    win.datasets.checkCompleted.emit([])
    pump(app, 0.4)

    # 4. Deck builder: paste the pool, the set is detected
    win.tabs.setCurrentWidget(win.pool_tab)
    pt = win.pool_tab
    text = pool_text(fake_api)
    pt.text.setPlainText(text)
    until(app, lambda: pt.set_code == "TST" and pt._check_snapshot == ("TST", text) and not pt.check_task.running, what="pool checked")
    pt.fmt_bo3.click()
    shot("06_builder_pool")
    pt.build_btn.click()
    until(app, lambda: pt.result is not None and not pt.task.running, 60, "built")
    pt.builders[0].wait_idle(5000, swaps=True)
    pump(app, 0.6)
    shot("07_builder_best_deck")
    pt.tabs.widget(0).setCurrentIndex(1)                   # "Details (as generated)": why this deck
    pump(app, 0.6)
    shot("08_builder_details")
    pt.tabs.widget(0).setCurrentIndex(0)

    # 5. Report: the written summary first
    win.tabs.setCurrentWidget(win.report_tab)
    rt = win.report_tab
    until(app, lambda: rt.current is not None and not rt.task.running, 60, "report")
    pump(app, 0.6)
    shot("09_report")
    # 6. a card: the card explorer (More detail: all cards), searched by name, with the card shown
    rt._open |= {"detail:cards"}
    rt.render()
    pump(app, 0.5)
    blk = next((w for w in rt.findChildren(Collapsible) if w.toggle.text().startswith("More detail: all cards")), None)
    if blk is None:
        raise SystemExit("no card explorer in the report")
    rt._scroll_to(blk)
    pump(app, 0.4)
    card = "Dawn Knight"
    if rt.explorer is not None:
        rt.explorer.search.setText(card)
        pump(app, 0.4)
    shot("10_report_card")

    # 7. Deck search: real decks (here: invented ones) that played the card, with All / Sealed / Draft buttons visible
    win.tabs.setCurrentWidget(win.format_explorer_tab)
    win.show_deck_search_tab()
    ds = win.deck_search_tab
    until(app, lambda: ds.set_combo.count() >= 1 and ds._meta_ok() and not ds.task.running, 30, "deck search ready")
    ds.card_edit.setText(card)
    ds.search_btn.click()
    until(app, lambda: not ds.task.running and ds._pending is None and ds.searched is not None, 30, "searched")
    pump(app, 0.6)
    shot("11_deck_search")

    # 8. Draft mode BEFORE building draft models: Deck Builder shows the fallback note in its pool input panel
    win.set_mode("draft")
    pump(app, 0.4)
    win.tabs.setCurrentWidget(win.pool_tab)
    if pt.edit_pool_btn.isVisibleTo(pt):
        pt.edit_pool_btn.click()
        pump(app, 0.4)
    until(app, lambda: pt.draft_note.isVisibleTo(pt), 30, "draft fallback note")
    pump(app, 0.5)
    shot("12_builder_draft_no_model")

    # 9. Now give TST draft models (as if "Also build draft models" had been on) and build in Draft mode
    fake_api._models["TST"]["formats"] = ["bo3", "bo1", "dbo3", "dbo1"]
    if not any(f.kind == "draft" and f.event == "PremierDraft" for f in fake_api._files["TST"]):          # (the pick file: the Draft sections read it)
        fake_api._files["TST"].append(fake_api._fi("/data/draft_data_public.TST.PremierDraft.csv.gz", "draft", "TST", "PremierDraft", "draft", 37.4))
    st.refresh()
    until(app, lambda: not st.busy, what="rescan with draft models")
    pump(app, 0.6)
    win.tabs.setCurrentWidget(win.pool_tab)
    until(app, lambda: pt.fmt_rows["dbo3"].isVisibleTo(pt), 30, "draft formats")
    pt.fmt_radios["dbo3"].click()
    pt.build_btn.click()
    until(app, lambda: pt.result is not None and str(pt.result.fmt) == "dbo3" and not pt.task.running, 60, "draft build")
    pt.builders[0].wait_idle(5000, swaps=True)
    pump(app, 0.6)
    shot("13_builder_draft")

    # 10. Report in Draft mode (also shows the top-left Sealed | Draft switch clearly in Draft mode)
    win.tabs.setCurrentWidget(win.report_tab)
    until(app, lambda: rt.current is not None and not rt.task.running, 60, "draft report")
    pump(app, 0.8)
    rt._on_nav_clicked(rt.nav.item(0))                      # the first section (the page may have kept its scroll position)
    pump(app, 0.6)
    shot("14_report_draft")

    # 11. Draft Assistant: Live pick (pasted pack + picks, no Arena log needed), Pick list, and Colors so far
    win.tabs.setCurrentWidget(win.draft_assistant_tab)
    da = win.draft_assistant_tab
    until(app, lambda: da.set_combo.count() >= 1, 30, "draft assistant sets")
    lp = da.live_panel
    da.tabs.setCurrentWidget(lp)
    # Pick 4 invented TST cards already drafted (3 White + 1 Blue) so color fit is active, and paste an 8-card pack
    nonlands = [d["name"] for d in fake_api._CARDS.values() if not d["is_land"]]
    w_cards = [d["name"] for d in fake_api._CARDS.values() if not d["is_land"] and d["colors"] == "W"]
    u_cards = [d["name"] for d in fake_api._CARDS.values() if not d["is_land"] and d["colors"] == "U"]
    other_cards = [d["name"] for d in fake_api._CARDS.values() if not d["is_land"] and d["colors"] not in ("W", "U")]
    picked_sample = w_cards[:3] + u_cards[:1]
    pack_sample = w_cards[3:5] + u_cards[2:4] + other_cards[:4]
    if len(pack_sample) < 6:
        pack_sample = nonlands[:8]
    lp.manual_section.set_expanded(True)
    lp.manual_pack_edit.setPlainText("\n".join(pack_sample))
    lp.manual_picked_edit.setPlainText("\n".join(picked_sample))
    lp.rank_manual_pack()
    until(app, lambda: lp.last_result is not None and not lp.rank_task.running, 30, "live pick manual rank")
    lp.manual_section.set_expanded(False)
    pump(app, 0.6)
    shot("15_draft_live_pick")

    # ... and a pack that came back: the cards the other drafters took from it (the example's live draft)
    fake_api._live_wheel = True
    lp.manual_section.set_expanded(False)
    lp.last_result = None
    lp.read_log_btn.click()
    until(app, lambda: lp.last_result is not None and not lp.rank_task.running, 30, "live pick of a wheeling pack")
    pump(app, 0.6)
    shot("22_draft_wheel")
    fake_api._live_wheel = False

    # Colors so far (populated from the picks ranked in Live pick)
    da.tabs.setCurrentWidget(da.colors_panel)
    pump(app, 0.6)
    shot("16_draft_colors_so_far")

    # Pick list of the set
    da.tabs.setCurrentWidget(da.pick_list_panel)
    until(app, lambda: da.pick_list_panel.current is not None and not da.pick_list_panel.task.running, 30, "pick list loaded")
    pump(app, 0.6)
    shot("17_draft_pick_list")

    # 12. My Events (the example journal: invented events, with the pick-by-pick review open)
    win.tabs.setCurrentWidget(win.my_events_tab)
    me = win.my_events_tab
    until(app, lambda: me.table.rowCount() >= 1 and not me.task.running, 30, "my events")
    me.table.selectRow(0)                                   # the Premier Draft, with its pick-by-pick review
    pump(app, 0.6)
    me.view_picks_btn.click()
    until(app, lambda: me.picks_table.rowCount() > 0 and not me.review_task.running, 30, "pick review")
    pump(app, 0.6)
    shot("18_my_events")

    # 13. Format Explorer: cards by color pair (two cards compared), Sealed vs Draft and Pair specialists
    fe = win.format_explorer_tab
    win.tabs.setCurrentWidget(fe)
    for name, page, show in (("19_explorer_pairs", fe.pair_page, fe.show_pair_cards), ("20_explorer_sealed_vs_draft", fe.compare_page, fe.show_compare),
                             ("21_explorer_pair_specialists", fe.specialists_page, fe.show_specialists)):
        show()
        pump(app, 0.5)
        until(app, lambda: not page.task.running, 30, name)
        pump(app, 1.0)
        if page is fe.pair_page:                            # a pinned card, and two cards compared
            cards = sorted(page.shown, key=lambda r: -r["row"]["eff"])
            page._on_click(cards[0])
            page.toggle_compare(cards[0])
            page.toggle_compare(cards[1])
            pump(app, 0.6)
            shot(name)
        else:
            shot(name, page._hover_card(1), (190, 265))

    win.set_mode("sealed")
    win.close()
    pump(app, 0.2)


if __name__ == "__main__":
    main()
