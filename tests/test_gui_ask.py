"""The Ask page of Format Discovery (sealed_lab/gui/ask_page.py): offscreen Qt + the fake backend, whose answers come from the real reader."""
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
_CFG = tempfile.mkdtemp(prefix="sealed_lab_ask_cfg_")
os.environ.setdefault("SEALED_LAB_SETTINGS", os.path.join(_CFG, "settings.ini"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from sealed_lab.gui import ask_page, clipcheck, fake_api  # noqa: E402
from sealed_lab.gui.app import MainWindow  # noqa: E402
from sealed_lab.gui.widgets import apply_theme, new_settings  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app, "light")
    return app


def wait_until(pred, timeout: float = 15.0, what: str = "condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        QApplication.processEvents()
        if pred():
            QApplication.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"timeout waiting for {what}")


@pytest.fixture()
def win(qapp, tmp_path):
    fake_api.reset()
    fake_api.add_bundled_set("BND")
    new_settings().clear()
    old = fake_api.fake_data_dir
    fake_api.fake_data_dir = str(tmp_path)
    w = MainWindow(fake_api, auto_refresh=True, auto_check=False)
    w.resize(1300, 860)
    w.show()
    w.tabs.setCurrentWidget(w.format_explorer_tab)
    wait_until(lambda: bool(w.format_explorer_tab.pair_page.set_code()), what="a set")
    w.format_explorer_tab.show_ask()
    p = w.format_explorer_tab.ask_page
    wait_until(lambda: p.chips() and not p.task.running, what="the examples")
    yield w
    p.wait(3000)
    w.format_explorer_tab.pair_page.wait(3000)
    w.deck_search_tab.wait(3000)
    w.sets_tab.wait(3000)
    w.close()
    QApplication.processEvents()
    fake_api.fake_data_dir = old


def ask(p, question: str) -> dict:
    p.edit.setText(question)
    QTest.keyClick(p.edit, Qt.Key.Key_Return)
    wait_until(lambda: p._want is None and not p.task.running and p.answer, what=question)
    return p.answer


def test_a_question_typed_in_shows_how_it_was_read_a_chart_and_what_to_ask_next(win):
    t = win.format_explorer_tab
    p = t.ask_page
    assert t.current_page() == "ask" and t.page_buttons["ask"].isChecked() and not p.scroll.isVisible()
    assert p.chips()[0][1].startswith("graph win rate of Dawn Drake")
    a = ask(p, "win rate by number of creatures, split by play or draw")
    assert a["ok"] and p.scroll.isVisible() and p.headline.text() == a["headline"]
    assert "win rate by number of creatures, split by play or draw" in p.read_as.text()
    assert len(p.chart.series()) == 2 and not p.chart.is_rows()
    labels = [lab for lab, _q in p.chips()]
    assert "At equal player skill" in labels
    p.next_lay.itemAt(labels.index("At equal player skill")).widget().click()                  # a button is the next question
    wait_until(lambda: "equal player skill" in (p.answer.get("read_as") or "") and p._want is None, what="the follow-up")
    assert "equal player skill" in p.edit.text() and p.history[0] == p.edit.text()


def test_words_not_understood_are_shown_and_a_question_without_an_answer_offers_others(win):
    p = win.format_explorer_tab.ask_page
    ask(p, "win rate by number of lands for flubber decks")
    assert "Not understood, so not used: flubber" in p.read_as.text() and p.scroll.isVisible()
    ask(p, "win rate of aggro decks")
    assert not p.scroll.isVisible() and "found no card" in p.headline.text() and p.next_label.text() == "Try instead:" and p.chips()
    assert "win rate of aggro decks" not in p.history                                           # only answered questions are remembered
    ask(p, "win rate of Ember")
    assert p.others.isVisible() and p.chips(p.others)[0][0].endswith(" instead")


def test_the_table_and_the_pop_up_hold_the_charts_numbers(win):
    p = win.format_explorer_tab.ask_page
    a = ask(p, "win rate by number of creatures")
    pts = a["series"][0]["points"]
    assert p.table.rowCount() == len(pts) and p.table.isColumnHidden(1)
    assert [p.table.item(0, c).text() for c in (0, 2, 4)] == [pts[0]["label"], f"{pts[0]['y']:.1f}%", f"{pts[0]['games']:,}"]
    p.chart.grab()
    r, i = p.chart._spots[2]
    ev = QMouseEvent(QEvent.Type.MouseMove, r.center(), QPointF(p.chart.mapToGlobal(r.center().toPoint())), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    p.chart.mouseMoveEvent(ev)
    assert p.chart._hover == i == 2 and f"{pts[2]['y']:.1f}%" in p.chart.tip_at(i) and f"{pts[2]['games']:,} games" in p.chart.tip_at(i)
    b = ask(p, "best 5 commons")
    assert p.chart.is_rows() and p.chart.names() == [q["label"] for q in b["series"][0]["points"]] and p.table.rowCount() == 5
    assert p.chart.height() <= p.chart.maximumHeight() < 400
    ask(p, "how many creatures do decks play")
    assert " decks" in p.chart.tip_at(1) and p.chart.from_zero() and p.chart._span()[0] == 0.0


def test_the_question_is_asked_again_for_another_set_or_format(win):
    t = win.format_explorer_tab
    p = t.ask_page
    a = ask(p, "win rate by number of lands")
    sc, other = a["set_code"], next(s for s in t.pair_page.statuses if s != a["set_code"])
    # (through the window, as a user does: its start-up scan of the data folder gives the pages the window's own choice once more)
    win.set_shared_choice(other, "sealed", "bo1")
    wait_until(lambda: p.answer.get("set_code") == other, what="the other set")
    win.set_shared_choice(other, "sealed", "bo3")
    wait_until(lambda: p.answer.get("read_as", "").endswith("in Sealed Bo3"), what="Bo3")
    win.set_shared_choice(other, "draft", "bo1")
    wait_until(lambda: p.answer.get("read_as", "").endswith("in Premier Draft"), what="Draft")
    t.set_calculating({other})
    assert "being recalculated" in p.read_as.text() and not p.edit.isEnabled() and not p.scroll.isVisible()
    t.set_calculating(set())
    wait_until(lambda: p.answer.get("ok") and p.edit.isEnabled(), what="the answer after the calculation")
    assert sc != other


def test_recent_questions_come_back_with_the_app(win):
    p = win.format_explorer_tab.ask_page
    assert not p.recent_btn.isVisible()
    ask(p, "win rate by color pair")
    ask(p, "best 5 commons")
    ask(p, "Win rate by color pair")
    assert p.history == ["Win rate by color pair", "best 5 commons"] and p.recent_btn.isVisible()
    again = ask_page.AskPage(fake_api)
    assert again.history == p.history and [a.text() for a in again.recent_menu.actions()] == p.history
    again.deleteLater()


def test_no_set_and_an_error_say_so(qapp):
    p = ask_page.AskPage(fake_api)
    assert p.read_as.text() == ask_page.NO_SET and not p.edit.isEnabled()

    class Broken:
        def ask(self, *_a):
            raise RuntimeError("the disk is gone")

        def ask_examples(self, *_a):
            return []

    p.api = Broken()
    p.set_choice("HOB", "bo1")
    p.edit.setEnabled(True)
    p.ask("win rate by number of lands")
    wait_until(lambda: p.answer and not p.task.running, what="the error")
    assert "the disk is gone" in p.headline.text() and p.ask_btn.isEnabled()
    p.deleteLater()


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [(1300, 860), (980, 700)])
def test_nothing_is_cut_off_and_the_lines_use_the_themes_colors(win, qapp, theme, size):
    apply_theme(qapp, theme)
    try:
        win.resize(*size)
        p = win.format_explorer_tab.ask_page
        for q in ("win rate by number of lands, split by play or draw", "best commons", "win rate of aggro decks"):
            ask(p, q)
            p.numbers.set_expanded(True)
            QApplication.processEvents()
            assert not (f := clipcheck.audit(win)), clipcheck.format_findings(f)
        ask(p, "win rate by number of lands, split by play or draw")
        img = p.chart.grab().toImage()
        want = QColor(ask_page.LINES[theme == "dark"][0])
        n = sum(img.pixelColor(x, y) == want for x in range(14, 40) for y in range(10, 30))
        assert n > 5                                                                              # the legend's first line
    finally:
        apply_theme(qapp, "light")


def test_axis_labels_are_short_and_ordered_lines_use_one_hue(qapp):
    assert [ask_page.short_label(s) for s in ("6 or fewer", "15 or more", "under 16%", "Nov 10")] == ["≤6", "15+", "<16%", "Nov 10"]
    steps = ask_page.line_colors(3, True)
    assert [c.name() for c in steps] == [ask_page.STEPS[False][i] for i in (0, 2, 4)]
    assert [c.name() for c in ask_page.line_colors(2, False)] == list(ask_page.LINES[False][:2])
