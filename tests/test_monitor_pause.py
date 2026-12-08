"""監視框右上角的暫停按鈕：規格與移動符號一致；暫停時停止翻譯、保留譯文、模型不釋放、辨識降為每秒一次、文字改變就關掉譯文。"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt, QThread
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from app.application import Application
from app.models import CaptureInfo, TextRegion
from app.monitor_pause_mixin import PAUSED_SCAN_MS
from services.ocr.base import OCRLine
from services.transcript import Row
from services.translation.base import TranslationInterrupted
from ui import monitor_region
from ui.monitor_region import (
    BAND,
    GRIP,
    GRIP_INSET,
    MIN_FRAME_SIZE,
    PAUSE_HIT,
    PAUSE_TIP,
    RESUME_TIP,
    MonitorRegionSelector,
)
from utils.dpi_utils import MonitorInfo
from utils.stability import CONFIRMED, SAME, TextStabilizer, signature
from workers.translation_worker import TranslationJob

MONITORS = [MonitorInfo(index=0, physical=(0, 0, 3840, 2160), logical_origin=(0, 0), dpr=1.0)]
START = (100, 100, 500, 300)  # 400 x 200


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


# ============================================================================= 框自己：按鈕
class _Cursor:
    where = QPoint(-5000, -5000)

    @classmethod
    def pos(cls):
        return cls.where


def _make_frame(monkeypatch, drag_mode="grips"):
    monkeypatch.setattr(monitor_region, "QCursor", _Cursor)
    monkeypatch.setattr(monitor_region, "motion_duration", lambda ms, **kwargs: 0)
    _Cursor.where = QPoint(-5000, -5000)
    widget = MonitorRegionSelector(MONITORS, START, idle_ms=0, drag_mode=drag_mode)
    widget.show()
    return widget


@pytest.fixture
def frame(qapp, monkeypatch):
    widget = _make_frame(monkeypatch)
    yield widget
    widget.close()
    widget.deleteLater()


@pytest.fixture
def center_frame(qapp, monkeypatch):
    widget = _make_frame(monkeypatch, "center")
    yield widget
    widget.close()
    widget.deleteLater()


def _send(widget, kind, global_point: QPoint, buttons=Qt.MouseButton.LeftButton):
    local = QPointF(global_point - widget.geometry().topLeft())
    button = Qt.MouseButton.LeftButton if kind != QEvent.Type.MouseMove else Qt.MouseButton.NoButton
    QApplication.sendEvent(widget, QMouseEvent(kind, local, QPointF(global_point), button, buttons, Qt.KeyboardModifier.NoModifier))


def _click(widget, global_point: QPoint) -> None:
    _send(widget, QEvent.Type.MouseButtonPress, global_point)
    _send(widget, QEvent.Type.MouseButtonRelease, global_point, buttons=Qt.MouseButton.NoButton)


def _button_center(widget) -> QPoint:
    return widget.geometry().topLeft() + widget._pause_rect().center()


def test_the_button_is_in_the_top_right_corner_and_has_the_same_size_and_inset_as_the_grips(frame):
    button = frame._pause_rect()
    top_left, bottom_right = frame._grip_rects()

    assert (button.width(), button.height()) == (GRIP, GRIP) == (top_left.width(), top_left.height())
    assert button.top() == top_left.top() == GRIP_INSET  # 離上緣和左上的符號一樣遠
    assert frame.width() - (button.right() + 1) == frame.width() - (bottom_right.right() + 1) == GRIP_INSET  # 離右緣和右下的符號一樣遠
    assert button.center().x() > frame.width() / 2 and button.center().y() < frame.height() / 2
    assert button.left() >= BAND and button.right() <= frame.width() - BAND  # 在邊框那一圈裡面，不會蓋住縮放把手


def test_the_button_never_overlaps_a_grip_even_at_the_minimum_frame_size(frame):
    frame.setGeometry(100, 100, *MIN_FRAME_SIZE)
    top_left, bottom_right = frame._grip_rects()
    button = frame._pause_rect()

    assert not button.intersects(top_left) and not button.intersects(bottom_right)
    assert not top_left.intersects(bottom_right)


def test_the_button_is_clickable_in_the_mask_and_the_hit_test_names_it(frame, center_frame):
    for widget in (frame, center_frame):
        assert widget._shape().contains(widget._pause_rect().center())
        assert widget._hit_test(widget._pause_rect().center()) == PAUSE_HIT
    assert frame._hit_test(QPoint(frame.width() // 2, frame.height() // 2)) == -1  # 中間照舊穿透
    assert not frame._shape().contains(QPoint(frame.width() // 2, frame.height() // 2))
    assert frame._hit_test(QPoint(frame.width() - 2, 2)) == 2  # 右上角的把手還是縮放，不是按鈕


def test_a_click_toggles_pause_and_reports_the_new_state(qapp, frame):
    seen = []
    frame.pause_toggled.connect(seen.append)
    base = frame.geometry()

    _click(frame, _button_center(frame))
    assert seen == [True] and frame.is_paused()
    _click(frame, _button_center(frame))
    assert seen == [True, False] and not frame.is_paused()
    assert frame.geometry() == base and not frame.is_adjusting()  # 按按鈕不會當成拖曳


def test_the_button_also_works_when_the_whole_frame_is_the_drag_area(qapp, center_frame):
    seen = []
    center_frame.pause_toggled.connect(seen.append)
    base = center_frame.geometry()

    _click(center_frame, _button_center(center_frame))
    assert seen == [True]
    # 按著按鈕拖也不會移動框；框的其他地方照舊整片都能拖
    press = _button_center(center_frame)
    _send(center_frame, QEvent.Type.MouseButtonPress, press)
    _send(center_frame, QEvent.Type.MouseMove, press + QPoint(50, 30))
    _send(center_frame, QEvent.Type.MouseButtonRelease, press + QPoint(50, 30), buttons=Qt.MouseButton.NoButton)
    assert center_frame.geometry() == base
    assert center_frame._hit_test(center_frame.rect().center()) == 0


def test_releasing_away_from_the_button_cancels_the_click(qapp, frame):
    seen = []
    frame.pause_toggled.connect(seen.append)
    press = _button_center(frame)

    _send(frame, QEvent.Type.MouseButtonPress, press)
    _send(frame, QEvent.Type.MouseButtonRelease, press + QPoint(-60, 40), buttons=Qt.MouseButton.NoButton)

    assert seen == [] and not frame.is_paused()


def test_a_right_click_on_the_button_does_nothing(qapp, frame):
    seen = []
    frame.pause_toggled.connect(seen.append)
    point = _button_center(frame)
    local = QPointF(point - frame.geometry().topLeft())
    for kind, buttons in ((QEvent.Type.MouseButtonPress, Qt.MouseButton.RightButton), (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)):
        QApplication.sendEvent(
            frame, QMouseEvent(kind, local, QPointF(point), Qt.MouseButton.RightButton, buttons, Qt.KeyboardModifier.NoModifier)
        )

    assert seen == []


def test_clicking_the_button_twice_quickly_pauses_and_resumes_instead_of_stopping_the_monitor(qapp, frame):
    toggles, stops = [], []
    frame.pause_toggled.connect(toggles.append)
    frame.stop_requested.connect(lambda: stops.append(True))
    point = _button_center(frame)

    # Qt 的連按兩下：按下、放開、雙擊（取代第二次按下）、放開
    _send(frame, QEvent.Type.MouseButtonPress, point)
    _send(frame, QEvent.Type.MouseButtonRelease, point, buttons=Qt.MouseButton.NoButton)
    _send(frame, QEvent.Type.MouseButtonDblClick, point)
    _send(frame, QEvent.Type.MouseButtonRelease, point, buttons=Qt.MouseButton.NoButton)

    assert toggles == [True, False] and stops == []


def test_double_clicking_a_grip_or_the_border_still_stops_the_monitor(qapp, frame):
    stops = []
    frame.stop_requested.connect(lambda: stops.append(True))
    grip = frame.geometry().topLeft() + frame._grip_rects()[0].center()
    border = frame.geometry().topLeft() + QPoint(2, frame.height() // 2)

    _send(frame, QEvent.Type.MouseButtonDblClick, grip)
    _send(frame, QEvent.Type.MouseButtonDblClick, border)

    assert stops == [True, True]


def test_the_cursor_over_the_button_is_a_hand(qapp, frame):
    _send(frame, QEvent.Type.MouseMove, _button_center(frame))

    assert frame.cursor().shape() == Qt.CursorShape.PointingHandCursor


def test_the_tooltip_names_the_action_that_a_click_will_do(qapp, frame):
    center = frame._pause_rect().center()

    text, area = frame._tooltip_at(center)
    assert text == PAUSE_TIP and area == frame._pause_rect()
    frame.set_paused(True)
    assert frame._tooltip_at(center)[0] == RESUME_TIP
    assert "暫停" in frame.toolTip()  # 整體的說明也提到右上角的按鈕


def test_set_paused_changes_the_look_without_sending_the_signal(qapp, frame):
    seen = []
    frame.pause_toggled.connect(seen.append)

    frame.set_paused(True)
    frame.set_paused(True)
    assert frame.is_paused() and seen == []
    frame.set_paused(False)
    assert not frame.is_paused() and seen == []


def _pixels(widget, rect):
    return widget.grab().toImage().copy(rect)


def test_the_button_is_drawn_like_a_grip_only_while_the_cursor_is_inside_the_frame(qapp, frame):
    button = frame._pause_rect()
    visible = frame.grab().toImage()
    assert visible.pixelColor(button.left() + 2, button.top() + 2).alpha() >= 200  # 和移動符號一樣看得見
    assert visible.pixelColor(button.center().x(), button.top() + 2).alpha() >= 200

    frame._set_grips_visible(False)  # 游標離開框
    hidden = frame.grab().toImage()
    assert hidden.pixelColor(button.left() + 2, button.top() + 2).alpha() == 1  # 看不見，但還收得到滑鼠
    assert frame._hit_test(button.center()) == PAUSE_HIT


def test_the_button_is_drawn_in_the_center_drag_mode_too_where_the_grips_are_not(qapp, center_frame):
    button = center_frame._pause_rect()
    top_left = center_frame._grip_rects()[0]
    image = center_frame.grab().toImage()

    assert image.pixelColor(button.left() + 2, button.top() + 2).alpha() >= 200
    assert image.pixelColor(top_left.left() + 2, top_left.top() + 2).alpha() <= 1  # 移動符號照舊不畫


def test_the_icon_changes_between_pause_and_resume_and_the_frame_line_turns_dashed(qapp, frame):
    button = frame._pause_rect()
    running = frame.grab().toImage()
    frame.set_paused(True)
    paused = frame.grab().toImage()

    assert running.copy(button) != paused.copy(button)  # 兩條直線 -> 三角形

    def gaps(image) -> int:
        row = 1
        return sum(1 for x in range(40, image.width() - 40) if image.pixelColor(x, row).alpha() < 100)

    assert gaps(running) == 0  # 翻譯中：實線
    assert gaps(paused) > 20  # 暫停中：虛線，游標不在框裡、按鈕看不見時也看得出來


# ============================================================================= 控制器
class _Overlay:
    def __init__(self) -> None:
        self.shown: list[list[TextRegion]] = []
        self.cleared = 0

    def show_regions(self, capture, regions, animate_new_only=False):
        self.shown.append(list(regions))
        return True

    def clear_all(self):
        self.cleared += 1

    def hide_all(self, animate=False):
        pass

    def is_visible(self):
        return True

    def follow_region(self, bbox):
        pass


class _Translator:
    """會一直等到 ``release``；有 close／is_ready（像離線翻譯器），記錄開始、完成、被放棄。"""

    han_is_source = True
    last_failed_count = 0
    unsupported_direction = False

    def __init__(self) -> None:
        self.release = threading.Event()
        self.started: list[str] = []
        self.finished: list[str] = []
        self.abandoned: list[str] = []
        self.calls: list[list[str]] = []
        self.closed = 0
        self._local = threading.local()

    def close(self) -> None:
        self.closed += 1

    def is_ready(self) -> bool:
        return True

    def reset_context(self) -> None:
        pass

    @contextmanager
    def interruptible(self, should_stop):
        self._local.should_stop = should_stop
        try:
            yield
        finally:
            self._local.should_stop = None

    def translate(self, texts, source, target):
        self.calls.append(list(texts))
        text = texts[0]
        self.started.append(text)
        should_stop = getattr(self._local, "should_stop", None)
        deadline = time.monotonic() + 10
        while not self.release.is_set() and time.monotonic() < deadline:
            if should_stop is not None and should_stop():
                self.abandoned.append(text)
                raise TranslationInterrupted()
            time.sleep(0.002)
        self.finished.append(text)
        return [f"譯:{text}" for _ in texts]


class _OCR:
    def __init__(self, text: str) -> None:
        self.text = text

    def recognize(self, _image, lang="auto"):
        return [OCRLine(self.text, (332, 29, 432, 62), 0.95)] if self.text else []


class _Screens:
    def __init__(self) -> None:
        self.level = 255
        self.captured = 0

    def capture_bbox(self, bbox):
        self.captured += 1
        return SimpleNamespace(image=np.full((20, 40, 3), self.level, dtype=np.uint8), mode="region", bbox=tuple(bbox))


def _capture() -> CaptureInfo:
    return CaptureInfo(image=np.full((200, 800, 3), 255, dtype=np.uint8), bbox=(0, 0, 800, 200), monitor_indices=[0], mode="region")


def _job(text: str) -> TranslationJob:
    region = TextRegion(text=text, x=5, y=5, width=60, height=15)
    return TranslationJob(
        capture=CaptureInfo(image=np.full((40, 120, 3), 255, dtype=np.uint8), bbox=(0, 0, 120, 40), mode="region"),
        regions=[region],
        texts=[text],
        unique_texts=[text],
        translatable=[text],
        source="auto",
        target="zh-hant",
        merge_original=False,
        key=signature([text]),
    )


def _pump(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if condition():
            return True
        QThread.msleep(2)
    QCoreApplication.processEvents()
    return condition()


@pytest.fixture
def controller(tmp_path, monkeypatch, qapp):
    monkeypatch.setenv("SCREEN_TRANSLATOR_CONFIG", str(tmp_path / "config.json"))
    instance = Application(qapp)
    instance.overlay_manager = _Overlay()
    instance.translator = _Translator()
    instance.screenshot_service = _Screens()
    instance.config.set("translation.decouple_ocr", True)
    instance._monitor_active = True
    instance._monitor_stabilizer = TextStabilizer(rounds=1)
    instance._monitor_request = {"mode": "region", "bbox": (10, 10, 300, 100), "hwnd": None}
    instance._capture_session = None
    instance._pipeline_succeeded = False
    instance.statuses = []
    monkeypatch.setattr(instance, "_translator_warming", lambda: False)
    original_status = instance.set_status
    monkeypatch.setattr(instance, "set_status", lambda text: (instance.statuses.append(text), original_status(text))[1])
    yield instance
    instance.translator.release.set()
    instance._monitor_timer.stop()
    instance._no_text_timer.stop()
    instance._cancel_translation_jobs()
    _pump(lambda: not instance._translation_task_running() and (instance.worker is None or not instance.worker.isRunning()), timeout=5)
    instance._dispose_monitor_region()
    instance.floating_status.deleteLater()


def _show(controller, text: str) -> None:
    """讓監控「已經顯示了這一句」：翻好、顯示、記進穩定化。"""
    controller.translator.release.set()
    controller._on_translation_job(_job(text))
    assert _pump(lambda: controller.overlay_manager.shown and not controller._translation_busy())
    assert controller._monitor_stabilizer.observe([text]) == SAME
    controller.translator.release.clear()


def _shown_texts(controller) -> list[str]:
    return [regions[0].translated_text for regions in controller.overlay_manager.shown]


def test_pausing_stops_the_translation_in_flight_and_keeps_the_translation_on_screen(controller):
    translator = controller.translator
    _show(controller, "一つ目")
    controller._on_translation_job(_job("二つ目"))
    assert _pump(lambda: translator.started == ["一つ目", "二つ目"])  # 二つ目 翻到一半

    controller.pause_monitor()

    assert controller.is_monitor_paused()
    assert _pump(lambda: translator.abandoned == ["二つ目"])  # 翻到一半的放棄
    translator.release.set()
    assert _pump(lambda: not controller._translation_busy())
    assert _shown_texts(controller) == ["譯:一つ目"]  # 沒有新的譯文，也沒有被清掉
    assert controller.overlay_manager.cleared == 0
    assert any("已暫停" in text for text in controller.statuses)


def test_pausing_without_a_running_monitor_does_nothing(controller):
    controller._monitor_active = False

    controller.pause_monitor()

    assert not controller.is_monitor_paused() and controller._monitor_paused is False


def test_a_result_that_was_already_on_its_way_is_not_shown_after_pausing(controller):
    controller.pause_monitor()
    regions = [TextRegion(text="こんにちは", translated_text="譯:こんにちは", x=5, y=5, width=60, height=15)]

    controller.on_pipeline_result({"capture": _capture(), "regions": regions, "recognized_count": 1, "translated_count": 1, "failed_count": 0})

    assert controller.overlay_manager.shown == [] and controller._pipeline_succeeded is True  # 不顯示，也不算失敗


def test_while_paused_changed_text_closes_the_translation_and_nothing_is_translated(controller):
    translator = controller.translator
    _show(controller, "一つ目")
    controller.pause_monitor()
    controller._monitor_signature = "shown"  # 監控顯示了一句

    controller._on_translation_job(_job("二つ目"))  # 暫停中辨識到不同的文字

    assert controller.overlay_manager.cleared == 1
    assert not controller._translation_busy() and translator.started == ["一つ目"]  # 沒有翻譯
    assert controller._monitor_signature == "" and controller._monitor_known == {}
    assert controller._monitor_stabilizer.observe(["一つ目"]) == CONFIRMED  # 已經忘掉顯示過的句子
    assert controller.is_monitor_paused()  # 還是暫停
    assert any("暫停中" in text and "關閉譯文" in text for text in controller.statuses)


def test_closing_after_a_change_ends_the_transcript_entry(controller):
    controller._transcript.show([Row.from_box("一つ目", "第一句", 5, 5, 60, 15)], "model")
    assert controller._transcript.is_open
    controller.pause_monitor()

    controller._on_translation_job(_job("二つ目"))

    assert not controller._transcript.is_open


def test_while_paused_the_same_text_keeps_the_translation(controller):
    _show(controller, "一つ目")
    controller.pause_monitor()

    # 辨識到的文字和顯示中的相同：穩定化回 SAME，管線只送「沒變」的結果，不會交出新的字幕
    controller.on_pipeline_result({"capture": _capture(), "regions": [], "verdict": SAME})

    assert controller.overlay_manager.cleared == 0 and _shown_texts(controller) == ["譯:一つ目"]


@pytest.mark.parametrize("decoupled", [True, False])
def test_a_paused_round_reads_the_screen_but_does_not_translate_in_either_mode(controller, decoupled):
    """辨識與翻譯串在一起（decouple_ocr 關）時也一樣：暫停中的那一輪只辨識，翻譯器完全沒被叫到。"""
    controller.config.set("translation.decouple_ocr", decoupled)
    controller.ocr_engine = _OCR("紡ぐたったひとつ絆")
    controller.translator.release.set()
    controller._monitor_stabilizer.commit_texts(["別の字幕"])  # 顯示中的是別句
    controller._monitor_signature = "shown"
    controller.pause_monitor()

    controller._start_pipeline(_capture())
    assert _pump(lambda: controller.worker is None)

    assert controller.translator.calls == []
    assert controller.overlay_manager.cleared == 1 and controller.overlay_manager.shown == []
    assert controller._monitor_timer.isActive() and controller._monitor_timer.interval() == PAUSED_SCAN_MS
    assert controller._monitor_errors == 0


@pytest.mark.parametrize("decoupled", [True, False])
def test_a_paused_round_with_the_displayed_text_leaves_everything_alone(controller, decoupled):
    controller.config.set("translation.decouple_ocr", decoupled)
    controller.ocr_engine = _OCR("紡ぐたったひとつ絆")
    controller._monitor_stabilizer.commit_texts(["紡ぐたったひとつ絆"])
    controller._monitor_signature = "shown"
    controller.pause_monitor()

    controller._start_pipeline(_capture())
    assert _pump(lambda: controller.worker is None)

    assert controller.translator.calls == [] and controller.overlay_manager.cleared == 0
    assert controller._monitor_signature == "shown" and controller._monitor_stabilizer.observe(["紡ぐたったひとつ絆"]) == SAME


def test_a_paused_round_that_finds_no_text_closes_the_translation_after_the_usual_wait(controller):
    controller.config.set("monitor.hide_after_no_text_seconds", 1.0)
    controller.ocr_engine = _OCR("")
    controller._monitor_stabilizer.commit_texts(["一つ目"])
    controller._monitor_signature = "shown"
    controller.pause_monitor()

    controller._start_pipeline(_capture())
    assert _pump(lambda: controller.worker is None)

    assert controller._no_text_timer.isActive()  # 沿用「畫面沒有字幕就關掉譯文」的計時
    controller._close_translation_after_no_text()
    assert controller.overlay_manager.cleared == 1 and controller.is_monitor_paused()
    assert any("暫停中：畫面沒有字幕" in text for text in controller.statuses)


def test_the_scan_interval_is_one_second_only_while_paused(controller):
    controller._monitor_schedule_next()
    assert controller._monitor_timer.interval() == 10

    controller.pause_monitor()
    controller._monitor_schedule_next()
    assert controller._monitor_timer.interval() == PAUSED_SCAN_MS == 1000

    controller.resume_monitor()
    controller._monitor_schedule_next()
    assert controller._monitor_timer.interval() == 10


def test_a_paused_round_does_not_read_a_frame_that_has_not_changed(controller, monkeypatch):
    started = []
    monkeypatch.setattr(controller, "_start_pipeline", lambda capture: started.append(capture))
    controller._monitor_signature = ""  # 譯文已經關了：和「還沒有字」一樣，沒變的畫面不必一直讀
    controller.pause_monitor()

    controller._monitor_cycle()
    assert len(started) == 1  # 暫停後的第一輪一定辨識：要和顯示中的文字比一次
    controller._monitor_cycle()
    controller._monitor_cycle()
    assert len(started) == 1 and controller._monitor_timer.interval() == PAUSED_SCAN_MS  # 畫面沒變：跳過

    controller.screenshot_service.level = 10  # 畫面變了
    controller._monitor_cycle()
    assert len(started) == 2


def test_resuming_reads_the_screen_at_once_and_translates_a_changed_text_again(controller):
    translator = controller.translator
    _show(controller, "一つ目")
    controller.pause_monitor()
    controller._on_translation_job(_job("二つ目"))  # 暫停中文字變了 -> 譯文關閉
    assert controller.overlay_manager.cleared == 1
    controller._monitor_timer.start(PAUSED_SCAN_MS)

    controller.resume_monitor()

    assert not controller.is_monitor_paused() and controller._monitor_frame_hash == ""
    assert controller._monitor_timer.isActive() and controller._monitor_timer.interval() == 0  # 不用再等暫停時排的那 1 秒
    assert any("已繼續" in text for text in controller.statuses)
    translator.release.set()
    controller._on_translation_job(_job("二つ目"))  # 繼續之後辨識到的句子照常翻譯、顯示
    assert _pump(lambda: _shown_texts(controller)[-1:] == ["譯:二つ目"])


def test_resuming_with_the_same_text_does_not_translate_anything_again(controller):
    translator = controller.translator
    _show(controller, "一つ目")
    controller.pause_monitor()
    controller.resume_monitor()

    controller.on_pipeline_result({"capture": _capture(), "regions": [], "verdict": SAME})  # 繼續後第一輪：文字沒變

    assert translator.started == ["一つ目"] and controller.overlay_manager.cleared == 0
    assert _shown_texts(controller) == ["譯:一つ目"]


def test_resuming_while_a_paused_round_is_still_reading_leaves_the_next_round_to_it(controller):
    controller.pause_monitor()
    controller.worker = SimpleNamespace(isRunning=lambda: True)
    controller._monitor_timer.stop()

    controller.resume_monitor()

    assert not controller._monitor_timer.isActive()  # 在跑的那一輪結束時自己會排下一輪
    controller.worker = None


def test_the_model_stays_in_memory_while_paused(controller):
    translator = controller.translator
    controller.config.set("monitor.release_model_after_seconds", 0.05)

    controller.pause_monitor()
    assert not controller._model_release_timer.isActive()  # 暫停不會開始倒數
    controller._model_release_wanted = True  # 就算有人要放
    controller._release_idle_model()
    _pump(lambda: False, timeout=0.2)

    assert translator.closed == 0 and not controller._model_is_idle()  # 監控還開著，模型不算閒置


def test_stopping_the_monitor_while_paused_ends_the_pause_and_releases_the_model_as_usual(controller):
    controller.config.set("monitor.release_model_after_seconds", 0.05)
    controller.pause_monitor()

    controller.stop_monitor()

    assert not controller._monitor_paused and not controller._monitor_active
    assert _pump(lambda: controller.translator.closed == 1, timeout=3)


def test_a_new_monitor_never_starts_paused(controller, monkeypatch):
    controller._monitor_active = False
    controller._monitor_paused = True  # 上一次停在暫停
    controller._last_capture = SimpleNamespace(mode="region", bbox=(10, 10, 300, 100), image=np.zeros((5, 5, 3), dtype=np.uint8))
    monkeypatch.setattr(controller, "_create_monitor_region_selector", lambda: None)
    monkeypatch.setattr(controller, "_ensure_model_loaded", lambda: "")
    monkeypatch.setattr(controller, "_monitor_cycle", lambda: None)

    controller.start_monitor()

    assert controller._monitor_active and controller._monitor_paused is False


def test_the_refresh_command_does_not_secretly_resume_while_paused(controller):
    _show(controller, "一つ目")
    controller.pause_monitor()
    controller._monitor_timer.stop()

    controller._refresh_monitor()

    assert controller._monitor_stabilizer.observe(["一つ目"]) == SAME  # 顯示中的內容沒被忘掉
    assert not controller._monitor_timer.isActive() and controller.is_monitor_paused()
    assert any("已暫停" in text for text in controller.statuses)


def test_the_worker_status_does_not_overwrite_the_paused_message(controller):
    controller.pause_monitor()
    controller.statuses.clear()
    controller.worker = SimpleNamespace()  # 讓 sender 檢查通過
    controller.sender = lambda: controller.worker

    controller._on_worker_status("正在識別...")

    assert controller.statuses == []
    controller.worker = None


# ----------------------------------------------------------------------------- 框的按鈕接到控制器
def _real_frame(controller):
    controller.monitor_map = MONITORS
    controller._monitor_request = {"mode": "region", "bbox": START, "hwnd": None}
    controller._create_monitor_region_selector()
    return controller._monitor_region_selector


def test_clicking_the_frame_button_pauses_and_resumes_the_monitor(controller):
    selector = _real_frame(controller)

    _click(selector, _button_center(selector))
    assert controller.is_monitor_paused() and selector.is_paused()
    _click(selector, _button_center(selector))
    assert not controller.is_monitor_paused() and not selector.is_paused()


def test_the_button_goes_back_when_the_pause_is_refused(controller):
    selector = _real_frame(controller)
    controller._monitor_active = False  # 監控剛好停了

    _click(selector, _button_center(selector))

    assert not controller._monitor_paused and not selector.is_paused()


def test_pausing_from_code_updates_the_button_on_the_frame(controller):
    selector = _real_frame(controller)

    controller.pause_monitor()
    assert selector.is_paused()
    controller.toggle_monitor_pause()
    assert not selector.is_paused() and not controller.is_monitor_paused()
