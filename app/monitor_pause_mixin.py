"""暫停翻譯：監視框右上角的暫停按鈕（``ui/monitor_region.py``）。

按下之後：

* 停止翻譯：排隊的丟掉、正在翻的放棄；暫停前就翻好、還在事件佇列裡的結果也不顯示；
* 模型留在記憶體裡：監控仍然是開著的，只有「停止監控」才會倒數釋放模型（``app/model_release_mixin.py``）；
* 畫面上已經顯示的譯文保留；
* OCR 降頻成每 :data:`PAUSED_SCAN_MS` 毫秒一次，而且畫面逐像素沒變就不辨識；辨識到的文字和顯示中的不同
  （或畫面上已經沒有字），就把譯文關掉——這時候要看的譯文已經不是畫面上的那句了。關掉之後不再重新翻譯，
  要等使用者按「繼續」。

再按一次按鈕：馬上辨識一次，和以前一樣翻譯；譯文還在而且文字沒變就什麼都不用重翻。
"""

from __future__ import annotations

from app.logger import get_logger

log = get_logger("application")

# 暫停期間兩次辨識之間的間隔（毫秒）。沒有暫停時下一輪馬上開始（見 MonitorMixin._monitor_schedule_next）
PAUSED_SCAN_MS = 1000


class MonitorPauseMixin:
    def is_monitor_paused(self) -> bool:
        return bool(self._monitor_active and self._monitor_paused)

    def toggle_monitor_pause(self) -> None:
        if self.is_monitor_paused():
            self.resume_monitor()
        else:
            self.pause_monitor()

    def pause_monitor(self) -> None:
        if not self._monitor_active or self._monitor_paused or self._shutting_down:
            return
        self._monitor_paused = True
        self._cancel_translation_jobs()  # 排隊的丟掉、翻到一半的放棄（辨識與翻譯串在一起的那一輪，結果在 _present_result 丟掉）
        self._monitor_frame_hash = ""  # 暫停後的第一輪一定要辨識：畫面上現在的字要和顯示中的比一次
        self._sync_pause_button()
        self.set_status("已暫停翻譯：保留目前的譯文，框內文字改變就會關閉；再按右上角的按鈕繼續")
        log.info("暫停翻譯（模型保留在記憶體，辨識改為每 %d ms 一次）", PAUSED_SCAN_MS)

    def resume_monitor(self) -> None:
        if not self._monitor_paused:
            return
        self._monitor_paused = False
        self._monitor_frame_hash = ""  # 暫停中畫面可能變過：繼續後的第一輪一定要辨識
        self._sync_pause_button()
        if self._monitor_active and not self._shutting_down:
            self.set_status("已繼續翻譯")
            log.info("繼續翻譯")
            worker = self.worker
            if worker is None or not worker.isRunning():
                # 沒有辨識在跑：不等暫停時排的那個 1 秒，現在就開始（在跑的那一輪結束時自己會排下一輪）
                self._monitor_timer.stop()
                self._monitor_timer.start(0)

    def _on_monitor_pause_toggled(self, paused: bool) -> None:
        """監視框的按鈕被按了。"""
        if paused:
            self.pause_monitor()
        else:
            self.resume_monitor()
        self._sync_pause_button()  # 沒有真的暫停成（例如監控剛好停了）就把按鈕改回實際的狀態

    def _sync_pause_button(self) -> None:
        selector = self._monitor_region_selector
        set_paused = getattr(selector, "set_paused", None)
        if callable(set_paused):
            set_paused(self.is_monitor_paused())

    def _close_translation_after_change(self) -> None:
        """暫停中，辨識到的文字和顯示中的不同：畫面上的譯文已經不是這句了，關掉；不翻譯新的文字，等使用者按「繼續」。"""
        had_translation = bool(self._monitor_signature)
        self._drop_displayed_translation("changed")
        if had_translation:
            self.set_status("暫停中：框內的文字改變了，已關閉譯文（按右上角的按鈕繼續翻譯）")
