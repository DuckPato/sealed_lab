"""Limited Lab visual pass (phase 3): the shared TabHeader, the mode badge, the empty_state helper, and the tabs that use them.
Offscreen Qt + the fake backend."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ["SEALED_LAB_FAKE_API"] = "1"
os.environ["SEALED_LAB_FAKE_DELAY"] = "0.002"
_CFG = tempfile.mkdtemp(prefix="sealed_lab_vis_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402

from sealed_lab.gui import helptext as H  # noqa: E402
from sealed_lab.gui.widgets import ModeBadge, TabHeader, apply_theme, empty_state, sized_font  # noqa: E402
from tests.test_limited_lab_shell import make_win, paste, qapp, wait_until  # noqa: E402,F401


def test_tab_header_orders_title_controls_status_and_right_widgets(qapp):
    h = TabHeader("Things")
    a, b, r = QPushButton("a"), QPushButton("b"), QPushButton("r")
    h.add(a)
    h.add(b)
    h.add_right(r)
    h.show()
    assert h.title.text() == "Things" and h.title.objectName() == "tabTitle"
    assert h.title.font().bold() and h.title.font().pointSizeF() == sized_font(h.font(), 3, bold=True).pointSizeF()
    assert not h.status.isVisibleTo(h)                       # no status yet
    h.set_status("3 things")
    assert h.status.isVisibleTo(h) and h.status.text() == "3 things" and h.status.objectName() == "tabStatus"
    h.set_status("")
    assert not h.status.isVisibleTo(h)
    h.set_status("x")
    h.resize(800, 40)
    QApplication.processEvents()
    xs = [w.geometry().x() for w in (h.title, a, b, h.status, r)]
    assert xs == sorted(xs) and len(set(xs)) == 5            # title, controls in the order added, status, then the right-edge widget
    assert r.geometry().right() >= h.width() - 2             # right-aligned
    h.close()


def test_empty_state_is_muted_wrapped_and_centered(qapp):
    lab = empty_state("Nothing here")
    assert isinstance(lab, QLabel) and lab.objectName() == "emptyState" and lab.wordWrap()
    assert lab.alignment() & Qt.AlignmentFlag.AlignHCenter
    assert lab.foregroundRole() == lab.foregroundRole().PlaceholderText
    left = empty_state("x", Qt.AlignmentFlag.AlignLeft)
    assert left.alignment() & Qt.AlignmentFlag.AlignLeft


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_mode_badge_text_property_and_style_in_both_themes(qapp, theme):
    apply_theme(qapp, theme)
    try:
        b = ModeBadge("sealed")
        assert b.text() == "Sealed" and b.mode() == "sealed" and b.objectName() == "modeBadge"
        b.set_mode("draft")
        assert b.text() == "Draft" and b.property("mode") == "draft"
        b.set_mode("whatever")
        assert b.text() == "Sealed"
        assert "QLabel#modeBadge" in qapp.styleSheet()
    finally:
        apply_theme(qapp, "light")


def test_deck_builder_badge_follows_the_window_mode(make_win):
    win = make_win()
    pt = win.pool_tab
    assert pt.header.title.text() == "Deck Builder" and pt.mode_choice.currentText() == "Sealed"
    win.set_mode("draft")
    assert pt.mode_choice.currentText() == "Draft" and pt.strip_badge.text() == "Draft"
    pt.mode_choice.setCurrentIndex(0)
    pt.mode_choice.activated.emit(0)                                            # the Deck Builder's own dropdown sets the shared choice
    assert win.mode() == "sealed" and pt.strip_badge.text() == "Sealed" and win.report_tab.mode_choice.mode() == "sealed"


def test_the_editable_tabs_share_one_header(make_win):
    win = make_win()
    for tab, title in ((win.sets_tab, "Sets"), (win.pool_tab, "Deck Builder"), (win.deck_search_tab, "Deck Search"),
                       (win.my_events_tab, "My Events")):
        assert isinstance(tab.header, TabHeader) and tab.header.title.text() == title
    assert win.sets_tab.scan_label is win.sets_tab.header.status
    assert win.my_events_tab.info_label is win.my_events_tab.header.status


def test_empty_states_use_the_helper(make_win):
    win = make_win()
    pt = win.pool_tab
    assert pt.placeholder.objectName() == "emptyState"
    assert pt.draft_note.objectName() == "emptyState" and pt.draft_note.text() == H.DRAFT_FALLBACK_NOTE
    assert win.deck_search_tab.message.objectName() == "emptyState"
    assert win.my_events_tab.empty_label.objectName() == "emptyState"
    assert win.sets_tab.panel.empty.objectName() == "emptyState"


def test_sets_with_no_sets_says_so(make_win):
    win = make_win()
    st = win.sets_tab
    st.set_statuses([], [])
    wait_until(lambda: st.set_table.rowCount() == 0, what="empty table")
    assert st.panel.empty.isVisibleTo(st.panel) and "No sets yet" in st.panel.empty.text()


def test_the_arena_watcher_checkbox_says_sealed(make_win):
    win = make_win()
    assert win.pool_tab.watch_check.text() == "Watch Arena for new Sealed pools"
