"""Format Discovery pages (Meta map, Archetypes, Card relations, Over time): offscreen Qt + fake backend.

Covers contract validation, loading/empty/error states, format switching, cross-page links,
Task JJ visual redesign (headline tiles, thresholded diverging structure bars, non-multiplied winners bars,
plain role labels via role_rules.SHORT, CardTile picture rows, ⓘ notes popup, folded non-clearing pairs,
quadrant meta map + side-tile hover highlight, trend sparkline table row click -> profile),
and zero text clipping at 100% and 150% scale in BOTH Day and Night themes (`sealed_lab.gui.clipcheck`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from sealed_lab import api as real_api  # noqa: E402
from sealed_lab.gui import fake_api  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.gui.card_grid import CardTile  # noqa: E402
from sealed_lab.gui.clipcheck import audit  # noqa: E402
from sealed_lab.gui.format_discovery import (  # noqa: E402
    DiscoveryCardTile,
    _ArchetypeLink,
    plain_roles,
)
from sealed_lab.gui.widgets import apply_theme, new_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALED_LAB_SETTINGS", str(tmp_path / "settings.ini"))
    monkeypatch.setenv("SEALED_LAB_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("SEALED_LAB_NO_DATASET_CHECK", "1")
    monkeypatch.setenv("SEALED_LAB_FAKE_DELAY", "0.001")


def wait_until(pred, timeout: float = 6.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError(f"timeout waiting for {what}")


def settle(n: int = 4) -> None:
    for _ in range(n):
        QApplication.processEvents()


@pytest.fixture()
def win(qapp, tmp_path):
    fake_api.reset()
    new_settings().clear()
    old = fake_api.fake_data_dir
    fake_api.fake_data_dir = str(tmp_path)
    w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    w.resize(1280, 800)
    w.show()
    w.tabs.setCurrentWidget(w.format_explorer_tab)
    ctrl = w.format_explorer_tab.discovery_ctrl
    wait_until(lambda: ctrl.state == "ready" and not ctrl.task.running, what="Format Discovery loaded")
    settle()
    yield w
    w.format_explorer_tab.wait(3000)
    w.sets_tab.wait(3000)
    w.close()
    QApplication.processEvents()
    fake_api.fake_data_dir = old


# --------------------------------------------------------------------------- contract, roles & real API


def test_real_api_discovery_exposes_expected_functions():
    assert callable(real_api.discovery) and callable(real_api.card_relations)


def test_plain_roles_uses_role_rules_short_and_drops_creature():
    mapped = plain_roles(["creature", "defense_early", "offense_early", "late_payoff", "card_advantage", "token_maker"])
    assert "creature" not in mapped
    assert mapped == [
        "defensive early drop",
        "offensive early drop",
        "late-game payoff",
        "card advantage",
        "token maker",
    ]
    assert all("_" not in r for r in mapped)


def test_fake_api_discovery_and_card_relations_contract():
    d = fake_api.discovery("TST", "draft")
    required_top = {"set_code", "fmt", "fmt_label", "stamp", "n_games", "n_decks", "date_from", "date_to",
                    "notes", "archetypes", "weeks", "history", "profiles", "movers"}
    assert required_top <= set(d)
    assert len(d["weeks"]) == 6
    pairs = [a for a in d["archetypes"] if a["kind"] == "pair"]
    triads = [a for a in d["archetypes"] if a["kind"] == "triad"]
    assert len(pairs) == 10 and len(triads) == 3
    keys = {a["key"] for a in d["archetypes"]}
    assert set(d["profiles"]) == keys and set(d["history"]) == keys
    assert any(r["effect_pp"] is None for rows in d["history"].values() for r in rows)
    assert d["profiles"]["WU"]["variants"]["found"] is True
    assert d["profiles"]["WBG"]["winners"] is None
    assert d["profiles"]["UBR"]["how_it_wins"] is None
    assert any(a["category"] == "unclear" for a in d["archetypes"])
    assert any(a["badge"] is None for a in d["archetypes"])
    # Draft without dbo1 model uses value_basis == "pair"; Sealed bo1 uses "model"
    assert d["profiles"]["WU"]["cards"]["best"][0]["value_basis"] == "pair"
    d_bo1 = fake_api.discovery("TST", "bo1")
    assert d_bo1["profiles"]["WU"]["cards"]["best"][0]["value_basis"] == "model"
    # Movers in both directions
    assert any(m["change_pp"] > 0 for m in d["movers"]) and any(m["change_pp"] < 0 for m in d["movers"])

    cr = fake_api.card_relations("TST", "draft", "Dawn Knight")
    assert {"name", "roles", "n_games", "n_decks", "by_archetype", "played_with", "pairs", "pairs_note"} <= set(cr)
    assert cr["name"] == "Dawn Knight" and cr["pairs"] == [] and cr["pairs_note"]
    assert cr["n_decks"] > 0 and cr["by_archetype"] and cr["played_with"]


# --------------------------------------------------------------------------- navigation, formats, info popup, empty/error


def test_format_discovery_tab_default_meta_map_and_navigation(win):
    t = win.format_explorer_tab
    assert win.tabs.tabText(win.tabs.indexOf(t)) == "Format Discovery"
    assert list(t.page_buttons) == ["meta", "archetypes", "cards", "over_time", "compare", "decks"]
    assert [b.text() for b in t.page_buttons.values()] == [
        "Meta map", "Archetypes", "Card relations", "Over time", "Sealed vs Draft", "Deck Search",
    ]
    assert t.current_page() == "meta" and t.page_buttons["meta"].isChecked()

    t.page_buttons["cards"].click()
    assert t.current_page() == "cards"
    assert list(t.card_relations_host.sub_buttons) == ["relations", "pairs", "specialists"]
    t.card_relations_host.sub_buttons["pairs"].click()
    assert t.current_page() == "pairs"
    t.card_relations_host.sub_buttons["specialists"].click()
    assert t.current_page() == "specialists"
    t.card_relations_host.sub_buttons["relations"].click()
    assert t.current_page() == "cards"


def test_info_button_popup_holds_all_notes_and_no_two_line_disclaimer(win):
    t = win.format_explorer_tab
    ctrl = t.discovery_ctrl
    ctrl.set_choice(fmt="draft")
    wait_until(lambda: ctrl.state == "ready" and ctrl.fmt == "draft" and not ctrl.task.running, what="draft ready")
    hdr = t.meta_page.header
    # Compact single-line summary only (no long matchup note pasted on the summary line)
    assert "matchups" not in hdr.summary_label.text().lower()
    assert "TST" in hdr.summary_label.text() and "games" in hdr.summary_label.text()

    # Clicking ⓘ shows the popup containing all methodological notes
    hdr.info_btn.click()
    settle()
    assert hdr.info_popup.isVisible()
    notes_txt = hdr.info_popup.plain_text().lower()
    assert "never mixed" in notes_txt
    assert "adjusted for player skill" in notes_txt
    assert "opponent showed" in notes_txt
    assert "no premier draft model" in notes_txt
    hdr.info_popup.hide()


def test_all_four_pages_load_and_format_switch_reloads(win):
    t = win.format_explorer_tab
    ctrl = t.discovery_ctrl
    for target_fmt in ("draft", "bo1", "bo3", "draft"):
        t.meta_page.header.fmt_buttons[target_fmt].click()
        wait_until(
            lambda f=target_fmt: ctrl.state == "ready" and ctrl.data is not None
            and ctrl.data["fmt"] == f and not ctrl.task.running,
            what=f"discovery {target_fmt} loaded",
        )
        assert ctrl.fmt == target_fmt
        assert t.archetypes_page.header.fmt_buttons[target_fmt].isChecked()
        assert t.card_relations_page.header.fmt_buttons[target_fmt].isChecked()
        assert t.over_time_page.header.fmt_buttons[target_fmt].isChecked()

    t.page_buttons["archetypes"].click()
    settle()
    assert t.archetypes_page.stack.currentWidget() is t.archetypes_page.scroll

    t.page_buttons["cards"].click()
    wait_until(
        lambda: t.card_relations_page.stack.currentWidget() is t.card_relations_page.scroll
        and not t.card_relations_page.card_task.running,
        what="card relations loaded",
    )
    assert t.card_relations_page.current_card()

    t.page_buttons["over_time"].click()
    settle()
    assert t.over_time_page.stack.currentWidget() is t.over_time_page.scroll


def test_empty_and_error_states_on_discovery_pages(win, monkeypatch):
    t = win.format_explorer_tab
    ctrl = t.discovery_ctrl

    fake_api.add_no_bo1_set("SOS")
    win.sets_tab.refresh()
    wait_until(lambda: "SOS" in ctrl.statuses, what="SOS added")
    ctrl.set_choice(set_code="SOS", fmt="bo1")
    wait_until(lambda: ctrl.state == "empty" and not ctrl.task.running, what="empty state")
    assert "not enough games" in ctrl.message.lower()
    assert t.meta_page.stack.currentWidget() is t.meta_page.stack.empty_label
    assert t.archetypes_page.stack.currentWidget() is t.archetypes_page.stack.empty_label
    assert t.card_relations_page.stack.currentWidget() is t.card_relations_page.stack.empty_label
    assert t.over_time_page.stack.currentWidget() is t.over_time_page.stack.empty_label

    orig_discovery = fake_api.discovery
    ctrl.set_choice(set_code="TST", fmt="draft")
    wait_until(lambda: ctrl.state == "ready" and not ctrl.task.running, what="TST restored")
    ctrl.cache.clear()
    monkeypatch.setattr(fake_api, "discovery", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("network hiccup")))
    ctrl.reload(force=True)
    wait_until(lambda: ctrl.state == "error" and not ctrl.task.running, what="error state")
    assert t.meta_page.stack.currentWidget() is t.meta_page.stack.error_widget
    assert "network hiccup" in t.meta_page.stack.error_label.text()

    monkeypatch.setattr(fake_api, "discovery", orig_discovery)
    t.meta_page.stack.retry_btn.click()
    wait_until(lambda: ctrl.state == "ready" and not ctrl.task.running, what="retry recovered")
    assert t.meta_page.stack.currentWidget() is t.meta_page.stack.content


# --------------------------------------------------------------------------- Meta map, Profile, Card relations, Over time


def test_meta_map_tiles_hover_highlight_and_click_to_profile(win):
    t = win.format_explorer_tab
    mp = t.meta_page
    cat_texts = [lbl.text() for lbl in mp.cat_body.findChildren(QLabel)]
    assert any("Popular and strong" in txt for txt in cat_texts)
    assert not any(txt.strip().lower() == "unclear" for txt in cat_texts)

    # Hovering a side category tile highlights its point on the scatter plot
    assert "WU" in mp.category_tiles
    mp.category_tiles["WU"].hovered.emit("WU")
    assert mp.canvas.highlighted_key() == "WU"
    mp.category_tiles["WU"].hovered.emit(None)
    assert mp.canvas.highlighted_key() is None

    # Clicking the WU point opens Archetypes profile for WU
    pt = mp.canvas.point_pos("WU")
    assert pt is not None
    QTest.mouseClick(mp.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pt)
    settle()
    assert t.current_page() == "archetypes"
    assert t.archetypes_page.selected_archetype() == "WU"


def test_archetype_profile_tiles_structure_threshold_winners_and_card_tiles(win):
    t = win.format_explorer_tab
    ctrl = t.discovery_ctrl
    ctrl.set_choice(fmt="draft")
    wait_until(lambda: ctrl.state == "ready" and ctrl.fmt == "draft" and not ctrl.task.running, what="draft ready")
    data = ctrl.data
    assert data is not None

    t.show_archetype("WU")
    settle()
    ap = t.archetypes_page
    wu = next(a for a in data["archetypes"] if a["key"] == "WU")

    # 1. Header: category chip shown for WU, hidden for unclear UB
    assert ap.head_name.text() == wu["label"]
    assert ap.category_chip.isVisibleTo(ap) and ap.category_chip.text() == "Popular and strong"

    # 2. Four headline tiles match fake data
    assert "+1.9 pts" in ap.tile_effect.value.text()
    assert "same-skill players" in ap.tile_effect.sub.text().lower()
    assert "likely between" in ap.tile_effect.toolTip()
    assert ap.tile_share.value.text() == f"{100 * wu['share']:.1f}%"
    assert "▲" in ap.tile_share.sub.text() and "Rising" in ap.tile_share.sub.text()
    assert ap.tile_best_in.value.text() == "Long games"
    assert ap.tile_raw_wr.value.text() == f"{100 * wu['raw_wr']:.1f}%"
    assert "Not adjusted for skill" in ap.tile_raw_wr.sub.text()

    # 3. Structure diverging bars: ONLY rows >= 0.5 cards (or >= 0.1 MV) are shown; close-to-average folded
    assert set(ap.structure_bar_names) == {"Creatures", "Average mana value", "Flyers"}
    assert "Lands" not in ap.structure_bar_names and "Removal" not in ap.structure_bar_names
    assert not ap.struct_fold.toggle.isChecked()
    assert "Close to average" in ap.struct_fold.toggle.text()

    # 4. Card sections in exact order: Best performers, Core, Signature, Avoid; CardTile pictures with pair tooltip
    assert list(ap.card_tiles) == ["best", "core", "signature", "avoid"]
    best_tiles = ap.card_tiles["best"]
    assert best_tiles and all(isinstance(tile, CardTile) for tile in best_tiles)
    assert "effect in this color pair" in best_tiles[0].toolTip().lower()
    # Roles never leak code names (defense_early / offense_early / token_maker) or "creature"
    all_tile_tips = " ".join(tile.toolTip() for lst in ap.card_tiles.values() for tile in lst)
    assert "defense_early" not in all_tile_tips and "offense_early" not in all_tile_tips
    assert "late_payoff" not in all_tile_tips and "token_maker" not in all_tile_tips

    # 5. Winners numbers NOT multiplied by 100 (+18.0 pts, -16.0 pts), and ONLY clear shape differences shown
    assert ap.winners_card.isVisibleTo(ap)
    w_texts = [lbl.text() for lbl in ap.winners_card.findChildren(QLabel)]
    assert any("+18.0 pts" in txt for txt in w_texts)
    assert not any("1800" in txt for txt in w_texts)
    shape_texts = [lbl.text() for lbl in ap.winners_shape_host.findChildren(QLabel)]
    assert any("Lands:" in txt for txt in shape_texts)
    assert any("2-drops:" in txt for txt in shape_texts)
    assert not any("Creatures:" in txt for txt in shape_texts)
    assert not any("Average mana value:" in txt for txt in shape_texts)

    # 6. Variants: WU shows 2 clusters; UBR has no "Best in" ("—") and unclear category (no chip); WBG hides winners
    assert ap.variants_clusters_lay.count() == 2
    ap.select_archetype("UBR")
    settle()
    assert not ap.category_chip.isVisibleTo(ap)
    assert ap.tile_best_in.value.text() == "—"
    ap.select_archetype("WBG")
    settle()
    assert not ap.winners_card.isVisibleTo(ap)

    # 7. Picture tile click -> Card relations
    ap.select_archetype("WU")
    settle()
    first_tile = ap.card_tiles["best"][0]
    target_card = str(first_tile.card["name"])
    QTest.mouseClick(first_tile, Qt.MouseButton.LeftButton)
    wait_until(
        lambda: t.current_page() == "cards"
        and t.card_relations_page.current_card() == target_card
        and t.card_relations_page.stack.currentWidget() is t.card_relations_page.scroll
        and not t.card_relations_page.card_task.running,
        what="CardTile click -> Card relations",
    )
    assert t.card_relations_page.card_title.text() == target_card

    # 8. "See real decks" -> Deck Search filtered to WU + draft; "Back to the meta map" -> Meta map
    t.show_archetype("WU")
    settle()
    ap.see_decks_btn.click()
    ds = win.deck_search_tab
    wait_until(
        lambda: t.current_page() == "decks" and ds._meta_ok() and not ds.task.running and ds.searched is not None,
        what="See real decks search",
    )
    assert ds.card_edit.text() == ""
    assert ds.color_pick.values() == ["W", "U"] and ds.color_pick.mode() == "exact"

    t.show_archetype("WU")
    settle()
    ap.back_btn.click()
    settle()
    assert t.current_page() == "meta"


def test_card_relations_picture_tiles_plain_roles_folded_pairs_and_links(win):
    t = win.format_explorer_tab
    cr = t.card_relations_page

    # 1. Card with non-empty pairs where NO interval clears -> pairs folded behind "Show the pairs"
    names = t.discovery_ctrl.card_names()
    other_card = next(n for n in names if n != "Dawn Knight")
    t.show_card_relations(other_card)
    wait_until(
        lambda: cr.stack.currentWidget() is cr.scroll and not cr.card_task.running
        and cr.card_title.text() == other_card,
        what="other card relations loaded",
    )
    assert "habit, not strength" in cr.habit_note.text().lower()
    assert "decks" in cr.card_meta.text() and "games" in cr.card_meta.text()
    assert cr.played_with_tiles and all(isinstance(tile, DiscoveryCardTile) for tile in cr.played_with_tiles)
    assert cr.played_with_tiles[0]._chip_text.startswith("×")
    assert cr.pairs_fold.isVisibleTo(cr)
    assert not cr.pairs_fold.toggle.isChecked()
    assert "Show the pairs" in cr.pairs_fold.toggle.text()
    # No code-style role names or "creature" shown
    role_texts = [lbl.text() for lbl in cr.roles_host.findChildren(QLabel)]
    assert "creature" not in role_texts and all("_" not in txt for txt in role_texts)

    # 2. Dawn Knight: empty pairs -> pairs_note shown as one line, no empty fold
    t.show_card_relations("Dawn Knight")
    wait_until(
        lambda: cr.stack.currentWidget() is cr.scroll and not cr.card_task.running
        and cr.card_title.text() == "Dawn Knight",
        what="Dawn Knight loaded",
    )
    assert "chance" in cr.pairs_note_label.text().lower()
    assert not cr.pairs_fold.isVisibleTo(cr)

    # 3. Clicking an archetype link in "Best and worst color pairs" opens its profile
    arch_links = cr.arch_card.findChildren(_ArchetypeLink)
    assert arch_links
    want_key = arch_links[0]._key
    arch_links[0].click()
    settle()
    assert t.current_page() == "archetypes"
    assert t.archetypes_page.selected_archetype() == want_key


def test_over_time_trend_table_click_weeks_skill_and_mover_tiles(win):
    t = win.format_explorer_tab
    t.show_over_time()
    settle()
    ot = t.over_time_page
    assert ot.chart_metric() == "share"
    assert ot.weeks_table.rowCount() == 6
    assert ot.weeks_table.item(0, 3).text().endswith("%")
    assert ot.trends_table.rowCount() == 13
    assert "▲" in ot.trends_table.item(0, 3).text()

    # Toggle to effect_pp with All archetypes (including thin-week None effects)
    ot._select_preset("all")
    ot.effect_btn.click()
    settle()
    assert ot.chart_metric() == "effect"
    ot.chart.repaint()

    # Clicking a mover picture tile opens Card relations for that card
    assert ot.mover_tiles and "→" in ot.mover_tiles[0]._chip_text
    mover_name = str(ot.mover_tiles[0].card["name"])
    QTest.mouseClick(ot.mover_tiles[0], Qt.MouseButton.LeftButton)
    wait_until(
        lambda: t.current_page() == "cards"
        and t.card_relations_page.current_card() == mover_name
        and not t.card_relations_page.card_task.running,
        what="mover tile click -> Card relations",
    )

    # Clicking a row in the Over time trends table opens that archetype's profile
    t.show_over_time()
    settle()
    expected_key = ot._trend_row_keys[1]
    ot.trends_table.cellClicked.emit(1, 0)
    settle()
    assert t.current_page() == "archetypes"
    assert t.archetypes_page.selected_archetype() == expected_key


def test_report_archetype_link_opens_the_discovery_profile_in_that_format(win):
    """The Report's 'Profile, trend and card relations' link: Format Discovery, Report's set/format, that archetype."""
    win.report_tab.profileRequested.emit("TST", "bo3", "WU")
    t = win.format_explorer_tab
    ctrl = t.discovery_ctrl
    wait_until(lambda: ctrl.state == "ready" and ctrl.fmt == "bo3" and not ctrl.task.running, what="bo3 ready")
    settle()
    assert win.tabs.currentWidget() is t and t.current_page() == "archetypes"
    assert t.archetypes_page.selected_archetype() == "WU"


# --------------------------------------------------------------------------- clipping audit: 100% and 150%, Day and Night


def _audit_all_discovery_pages(win, theme: str) -> dict[str, list[str]]:
    win.set_theme(theme)
    settle(4)
    t = win.format_explorer_tab
    out: dict[str, list[str]] = {}
    pages = (
        ("meta", lambda: t.show_meta_map()),
        ("archetypes_wu", lambda: t.show_archetype("WU")),
        ("archetypes_ubr", lambda: t.show_archetype("UBR")),
        ("archetypes_wbg", lambda: t.show_archetype("WBG")),
        ("card_relations", lambda: t.show_card_relations("Dawn Knight")),
        ("over_time_share", lambda: (t.show_over_time(), t.over_time_page.set_metric("share"))),
        ("over_time_effect", lambda: (t.show_over_time(), t.over_time_page.set_metric("effect"))),
    )
    for name, go in pages:
        go()
        wait_until(
            lambda: not t.discovery_ctrl.task.running and not t.card_relations_page.card_task.running,
            what=f"{theme}/{name} settled",
        )
        settle(6)
        fs = audit(win)
        if fs:
            out[f"{theme}/{name}"] = [str(f) for f in fs]
    return out


def test_no_text_clipped_at_100_percent_scale_day_and_night(win):
    win.resize(1280, 800)
    settle(4)
    problems = {}
    for theme in ("light", "dark"):
        problems.update(_audit_all_discovery_pages(win, theme))
    win.set_theme("light")
    assert not problems, f"Clipping at 100% scale:\n{json.dumps(problems, indent=2)}"


def test_no_text_clipped_at_150_percent_scale_day_and_night(tmp_path):
    """Run the Format Discovery clipping audit in a fresh subprocess with QT_SCALE_FACTOR=1.5 in Day and Night."""
    script = tmp_path / "audit_150.py"
    script.write_text(
        "\n".join([
            "import json, os, sys, time",
            f"sys.path.insert(0, {str(ROOT)!r})",
            "os.environ['QT_QPA_PLATFORM'] = 'offscreen'",
            "os.environ['QT_SCALE_FACTOR'] = '1.5'",
            "os.environ['SEALED_LAB_FAKE_DELAY'] = '0.001'",
            "if os.path.isdir(r'C:\\Windows\\Fonts'): os.environ.setdefault('QT_QPA_FONTDIR', r'C:\\Windows\\Fonts')",
            "from PySide6.QtWidgets import QApplication",
            "from sealed_lab.gui import fake_api",
            "from sealed_lab.gui.app import MainWindow",
            "from sealed_lab.gui.clipcheck import audit",
            "from sealed_lab.gui.widgets import apply_theme, new_settings",
            "fake_api.reset()",
            "app = QApplication([])",
            "apply_theme(app, 'light')",
            "new_settings().clear()",
            "win = MainWindow(fake_api, auto_refresh=True, auto_check=False)",
            "win.resize(1280, 800)",
            "win.show()",
            "t = win.format_explorer_tab",
            "win.tabs.setCurrentWidget(t)",
            "def wait(pred, sec=8.0):",
            "    end = time.monotonic() + sec",
            "    while time.monotonic() < end:",
            "        app.processEvents()",
            "        if pred(): return",
            "        time.sleep(0.01)",
            "    raise RuntimeError('timeout')",
            "wait(lambda: t.discovery_ctrl.state == 'ready' and not t.discovery_ctrl.task.running)",
            "problems = {}",
            "for theme in ('light', 'dark'):",
            "    win.set_theme(theme)",
            "    for _ in range(4): app.processEvents()",
            "    for name, go in (",
            "        ('meta', t.show_meta_map),",
            "        ('archetypes_wu', lambda: t.show_archetype('WU')),",
            "        ('archetypes_ubr', lambda: t.show_archetype('UBR')),",
            "        ('archetypes_wbg', lambda: t.show_archetype('WBG')),",
            "        ('card_relations', lambda: t.show_card_relations('Dawn Knight')),",
            "        ('over_time_share', lambda: (t.show_over_time(), t.over_time_page.set_metric('share'))),",
            "        ('over_time_effect', lambda: (t.show_over_time(), t.over_time_page.set_metric('effect'))),",
            "    ):",
            "        go()",
            "        wait(lambda: not t.discovery_ctrl.task.running and not t.card_relations_page.card_task.running)",
            "        for _ in range(6): app.processEvents()",
            "        fs = audit(win)",
            "        if fs: problems[f'{theme}/{name}'] = [str(f) for f in fs]",
            "win.close()",
            "app.processEvents()",
            "print(json.dumps(problems))",
            "sys.exit(1 if problems else 0)",
        ]),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["SEALED_LAB_SETTINGS"] = str(tmp_path / "settings_150.ini")
    env["SEALED_LAB_NO_UPDATE_CHECK"] = "1"
    env["SEALED_LAB_NO_DATASET_CHECK"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QT_SCALE_FACTOR"] = "1.5"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"Clipping at 150% scale:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
