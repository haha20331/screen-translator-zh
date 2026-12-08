"""实时监控：按固定间隔截图、像素门控、调度翻译管线。"""

from __future__ import annotations

import time

# 通过 app.application 命名空间解析 is_window_capturable，使测试对该符号的 monkeypatch 仍然生效。
from app import application as _application
from app.logger import get_logger
from app.monitor_pause_mixin import PAUSED_SCAN_MS
from utils.stability import (
    MAX_NO_TEXT_SECONDS,
    RECOMMENDED_FAST_ROUNDS,
    RECOMMENDED_MAX_WAIT,
    RECOMMENDED_NO_TEXT_SECONDS,
    TextStabilizer,
)

log = get_logger("application")


class MonitorMixin:
    """实时监控：按固定间隔截图、像素门控、调度翻译管线。"""

    def toggle_monitor(self) -> None:
        if self._monitor_active:
            self.stop_monitor()
        else:
            self.start_monitor()

    def _auto_start_monitor(self) -> None:
        """一次翻譯成功後，預設接著進入即時監控（monitor.auto_start）；失敗的翻譯不會自動開始。"""
        if (
            self.config.get("monitor.auto_start", True)
            and self.config.get("monitor.enabled", True)
            and not self._monitor_active
            and not self._shutting_down
            and self._last_capture is not None
        ):
            self.start_monitor()

    def start_monitor(self) -> None:
        if self._monitor_active:
            return
        if self._busy:
            self.set_status("正在處理上一次任務，稍後再開監控")
            return
        if self._last_capture is None:
            self.set_status("先截一張圖，再開啟即時監控")
            return
        if self._last_capture.mode == "window" and (
            not self._last_window_hwnd or not _application.is_window_capturable(self._last_window_hwnd)
        ):
            self.set_status("上次視窗已關閉，請重新框選/視窗截圖後再監控")
            return
        if not bool(self.config.get("monitor.enabled", True)):
            self.set_status("即時監控已在設定中關閉")
            return
        self._monitor_paused = False
        self._monitor_request = {
            "mode": self._last_capture.mode,
            "bbox": tuple(self._last_capture.bbox),
            "hwnd": self._last_window_hwnd,
        }
        if self._last_capture.mode == "region":
            self._create_monitor_region_selector()
        self._reset_translation_context()
        self._cancel_model_release()
        loading = self._ensure_model_loaded()  # 停止監控一陣子後模型被釋放了：先在背景載回來，載好之前監控不送翻譯
        self._monitor_active = True
        self._no_text_timer.stop()
        self._monitor_errors = 0
        self._monitor_capture_failing = False
        self._translation_errors = 0
        self._monitor_no_text = False
        self._monitor_known = {}
        self._monitor_signature = ""
        self._monitor_frame_hash = ""
        self._monitor_idle_hash = ""
        self._monitor_quiet_until = 0.0
        self._monitor_wait_noted = False
        self._monitor_stabilizer = TextStabilizer(RECOMMENDED_FAST_ROUNDS, RECOMMENDED_MAX_WAIT)
        self._transcript_note_monitor(started=True)
        self.set_status("即時監控已開啟，頁面一動就會自動重譯" + (f"；{loading}" if loading else ""))
        if self.window is not None:
            self.window.set_monitor_checked(True)
        if self.tray is not None:
            self.tray.set_monitor_checked(True)
        self._monitor_cycle()

    def stop_monitor(self, reason: str = "") -> None:
        if not self._monitor_active:
            return
        self._monitor_active = False
        self._monitor_paused = False
        self._transcript_end("stop")
        self._transcript_note_monitor(started=False)
        self._reset_translation_context()
        self._monitor_timer.stop()
        self._no_text_timer.stop()
        self._monitor_request = None
        self._monitor_known = {}
        self._monitor_signature = ""
        self._monitor_frame_hash = ""
        self._monitor_idle_hash = ""
        self._monitor_stabilizer = None
        self._dispose_monitor_region()
        self._cancel_worker()
        self._cancel_translation_jobs()  # 辨識與翻譯分開進行時，排著的丟掉、正在翻的放棄
        # 監控期間顯示的譯文隨監控結束一起清掉，不留在畫面上
        if self.overlay_manager is not None:
            self.overlay_manager.clear_all()
            self._sync_overlay_state(False)
        if self.window is not None:
            self.window.set_monitor_checked(False)
        if self.tray is not None:
            self.tray.set_monitor_checked(False)
        self.set_status(reason or "已停止即時監控")
        self._arm_model_release()  # 停止超過 monitor.release_model_after_seconds 秒就釋放模型的記憶體

    def _monitor_cycle(self) -> None:
        from utils.image_utils import frame_fingerprint

        if not self._monitor_active or self._shutting_down:
            return
        request = self._monitor_request
        if request is None:
            return
        wait_ms = self._monitor_adjust_wait_ms()
        if wait_ms > 0:
            # 使用者正在移動或調整監視框（或剛放開、還沒過設定的秒數）：框會掃過別的文字，這時不辨識、不翻譯，
            # 等框停下來再開始。不截圖、不算錯誤，只是晚一點再來看一次。
            if not self._monitor_wait_noted:
                self._monitor_wait_noted = True
                self.set_status("監視框移動中，停下來 %g 秒後才會繼續翻譯" % self._monitor_settle_seconds())
            self._monitor_timer.stop()
            self._monitor_timer.start(wait_ms)
            return
        self._monitor_wait_noted = False
        if self._translator_warming():
            # 翻譯模型還在背景載入：這一輪送出去只會卡在載入上（重新整理還會被當成舊任務沒結束）。
            # 這一格畫面不記進去，載入完成後的下一輪照常辨識、翻譯。
            self._monitor_schedule_next()
            return
        try:
            if request["mode"] == "fullscreen":
                capture = self.screenshot_service.capture_fullscreen()
            elif request["mode"] == "window":
                capture = self.screenshot_service.capture_window(request["hwnd"])
                self._last_window_hwnd = request["hwnd"]
            elif request["mode"] == "region":
                capture = self.screenshot_service.capture_bbox(request["bbox"])
                capture.mode = "region"
            else:
                return
        except Exception as exc:
            # 截圖失敗不會讓監控停下來，也不計入連續出錯：畫面短暫截不到（換解析度、UAC 彈窗、鎖定畫面）過一會兒就恢復。
            # 失敗時馬上重試、沒有等待，所以 log 與狀態列只在「剛開始失敗」時記一次，不然一秒會寫幾千行。
            if not self._monitor_capture_failing:
                self._monitor_capture_failing = True
                log.warning("監控截圖失敗，持續重試：%s", exc)
                self.set_status("截圖失敗，持續重試中（要停止請關閉監控）")
            self._monitor_schedule_next()
            return
        if self._monitor_capture_failing:
            self._monitor_capture_failing = False
            log.info("監控截圖已恢復")
        capture.mode = request["mode"]
        self._last_capture = capture
        # 像素差异门控：画面逐像素完全没变就跳过整轮 OCR + 翻译管线，覆盖层保持，省资源。
        # 例外：有一組新文字正在等第二次確認時，同一格畫面也要再辨識一次，才能放行。
        frame_hash = frame_fingerprint(capture.image)
        pending = self._monitor_stabilizer is not None and self._monitor_stabilizer.has_pending
        # 辨識與翻譯分開進行：字幕還在翻譯途中（譯文沒出來、signature 還是空的）時，同一格畫面也不必再辨識
        settled = (
            bool(self._monitor_signature)
            or self._monitor_idle_hash == frame_hash
            or self._translation_busy()
        )
        unchanged = bool(self._monitor_frame_hash) and self._monitor_frame_hash == frame_hash
        # 暫停中只看「畫面有沒有變」：沒變，文字就不可能變，不必辨識
        if unchanged and (self._monitor_paused or (settled and not pending)):
            self._monitor_schedule_next()
            return
        self._monitor_frame_hash = frame_hash
        # 把上一轮译文写回缓存：内容没变过的文本块直接命中缓存，几乎瞬时返回，
        # 只有新出现/变化的文字才真正走网络——这就是“特别快”的来源。
        if (
            self.config.get("monitor.skip_unchanged", True)
            and self._monitor_known
            and self.cache is not None
            and self.translator is not None
        ):
            source = self.translator.cache_namespace(str(self.config.get("translation.source_language", "auto")))
            target = str(self.config.get("translation.target_language", "zh-hant"))
            for text, translated in self._monitor_known.items():
                try:
                    self.cache.set(source, target, text, translated)
                except Exception:
                    pass
        self._pipeline_succeeded = False
        self._pipeline_error = ""
        self._start_pipeline(capture)

    def _refresh_monitor(self) -> None:
        """「重新整理」：監控中就忘掉目前顯示的內容，立刻重新辨識、翻譯、顯示。"""
        if not self._monitor_active:
            return
        if self._monitor_paused:
            # 暫停中不翻譯：重新整理會忘掉顯示中的內容並重新翻譯，等於偷偷繼續了，所以不做
            self.set_status("已暫停翻譯，請先按監視框右上角的按鈕繼續")
            return
        if self._monitor_stabilizer is not None:
            self._monitor_stabilizer.reset()
        self._cancel_translation_jobs()
        self._monitor_signature = ""
        self._monitor_frame_hash = ""
        self._monitor_idle_hash = ""
        self.set_status(
            "翻譯模型載入中，完成後自動重新整理" if self._translator_warming() else "重新整理中…"
        )
        self._monitor_timer.stop()
        self._monitor_timer.start(0)

    def _monitor_settle_seconds(self) -> float:
        """設定：移動或調整監視框之後，要等幾秒才繼續翻譯（0 = 不等，拖曳中照常翻譯）。"""
        try:
            seconds = float(self.config.get("monitor.frame_settle_seconds", 1.0))
        except (TypeError, ValueError):
            seconds = 1.0
        return max(0.0, min(10.0, seconds))

    def _monitor_adjust_wait_ms(self) -> int:
        """還要等多久才能辨識、翻譯（毫秒）；0 = 現在可以。

        框正被按著移動或調整大小時一直等（隔一小段時間再看一次）；放開之後再等設定的秒數，
        這段時間內又動了框就重新計時。設成 0 秒就完全不等。"""
        if self._monitor_settle_seconds() <= 0:
            return 0
        selector = self._monitor_region_selector
        if selector is not None and selector.is_adjusting():
            return 100
        remaining = self._monitor_quiet_until - time.monotonic()
        return int(remaining * 1000) + 20 if remaining > 0 else 0

    def _monitor_schedule_next(self) -> None:
        """排下一輪：不等，下一輪馬上開始（沒有辨識間隔設定，所有情況都是 10 ms）；暫停翻譯中改成每秒一次（PAUSED_SCAN_MS）。

        實測單開 OCR、每輪之間的 100 ms 暫停拿掉，字幕出現到被認出來少 40～60 ms（experiments/OCR_SPEED.md 1.1）。
        代價：畫面沒變時也是不停地截圖、算指紋（字幕條約 0.3 個核心），詳見 docs/PLAN.md「辨識間隔移除」。"""
        if not self._monitor_active:
            return
        self._monitor_timer.stop()
        self._monitor_timer.start(PAUSED_SCAN_MS if self._monitor_paused else 10)

    def _forget_displayed_translations(self) -> None:
        """忘掉畫面上已顯示的譯文與上下文，下一輪重新辨識、重新翻譯。

        換翻譯模型或清除快取之後必須做：監控每一輪會把「已顯示的譯文」寫回快取，
        不忘掉的話，舊模型的譯文會被寫進新模型的快取項目，看起來像新模型翻的。
        """
        self._monitor_known = {}
        self._monitor_signature = ""
        self._monitor_frame_hash = ""
        if self._monitor_stabilizer is not None:
            self._monitor_stabilizer.reset()
        self._cancel_translation_jobs()
        self._reset_translation_context()

    def clear_translation_cache(self) -> int:
        """設定畫面的「清除翻譯快取」：刪除所有已儲存的翻譯，回傳已進行刪除。"""
        removed = self.cache.clear() if self.cache is not None else 0
        self._forget_displayed_translations()
        self.set_status(f"目前存了 0 句")
        return removed

    def translation_cache_count(self) -> int:
        return self.cache.count() if self.cache is not None else 0

    def _arm_no_text_timer(self) -> None:
        """這一輪 OCR 沒抓到任何文字：開始計時，連續這麼久都沒有字幕就把譯文關掉。
        已經在計時（連續好幾輪都沒字）就不重新開始，才是「連續」一段時間；0 = 不自動關閉。"""
        try:
            seconds = float(self.config.get("monitor.hide_after_no_text_seconds", RECOMMENDED_NO_TEXT_SECONDS))
        except (TypeError, ValueError):
            seconds = RECOMMENDED_NO_TEXT_SECONDS
        seconds = max(0.0, min(MAX_NO_TEXT_SECONDS, seconds))
        if seconds <= 0 or not self._monitor_active or self._no_text_timer.isActive():
            return
        self._transcript_text_gone()  # 字幕大概從這一刻就沒了；計時到了才真的關譯文、結束這一筆
        self._no_text_timer.start(int(round(seconds * 1000)))

    def _cancel_no_text_timer(self) -> None:
        """OCR 又抓到字了（不論是新字幕、相同字幕或還在等穩定）：不用關譯文。"""
        self._no_text_timer.stop()
        self._transcript_text_back()

    def _drop_displayed_translation(self, transcript_reason: str) -> None:
        """關掉畫面上的譯文，並忘掉它：結束這一筆輸出、排著的與正在翻的都放棄、穩定化也重來。

        忘掉之後，同一句字幕再出現才會重新顯示（而不是被當成「已顯示過」）。"""
        self._transcript_end(transcript_reason)
        self._cancel_translation_jobs()  # 字幕已經消失一陣子了：還沒翻完的那句不必再顯示
        if self.overlay_manager is not None:
            self.overlay_manager.clear_all()
            self._sync_overlay_state(False)
        if self._monitor_stabilizer is not None:
            self._monitor_stabilizer.reset()
        self._monitor_signature = ""
        self._monitor_known = {}

    def _close_translation_after_no_text(self) -> None:
        if not self._monitor_active or self._shutting_down:
            return
        self._drop_displayed_translation("gone")
        self.set_status("暫停中：畫面沒有字幕，已關閉譯文" if self._monitor_paused else "監控中：畫面沒有字幕，已關閉譯文")

    def _monitor_drag_mode(self) -> str:
        return str(self.config.get("monitor.drag_mode", "grips"))

    def _apply_monitor_frame_settings(self) -> None:
        """設定改了：框還在畫面上的話，移動方式馬上換。"""
        if self._monitor_region_selector is not None:
            self._monitor_region_selector.set_drag_mode(self._monitor_drag_mode())

    def _create_monitor_region_selector(self) -> None:
        self._dispose_monitor_region()
        if self.monitor_map is None or self._monitor_request is None:
            return
        from ui.monitor_region import MonitorRegionSelector

        bbox = self._monitor_request["bbox"]
        accent = str(self.config.get("capture.select_border_color", "#2878E8"))
        selector = MonitorRegionSelector(self.monitor_map, bbox, accent, drag_mode=self._monitor_drag_mode())
        selector.region_changed.connect(self._on_monitor_region_changed)
        selector.region_committed.connect(self._on_monitor_region_committed)
        selector.stop_requested.connect(self.stop_monitor)
        selector.pause_toggled.connect(self._on_monitor_pause_toggled)
        self._monitor_region_selector = selector
        selector.show()
        selector.raise_()

    def _dispose_monitor_region(self) -> None:
        if self._monitor_region_selector is not None:
            try:
                self._monitor_region_selector.close()
            except Exception:
                pass
            self._monitor_region_selector = None

    def _on_monitor_region_changed(self, bbox) -> None:
        if self._monitor_request is not None:
            self._monitor_request["bbox"] = tuple(bbox)
        # 譯文面板跟著框走（框內容沒變時不會重新翻譯，也就不會自己更新位置）
        if self.overlay_manager is not None:
            self.overlay_manager.follow_region(tuple(bbox))

    def _on_monitor_region_committed(self, bbox) -> None:
        if self._monitor_request is not None:
            self._monitor_request["bbox"] = tuple(bbox)
        settle = self._monitor_settle_seconds()
        if settle > 0:
            self._monitor_quiet_until = time.monotonic() + settle  # 放開之後再等設定的秒數，才開始辨識新位置的文字
        # 拖拽结束尽快重刷一次（有設定等待秒數就等那麼久）；若当前正在跑轮询则不抢占，避免阻塞 UI 线程，
        # 下一轮周期自会采用新位置。
        if self._monitor_active and self.worker is None:
            self._monitor_timer.stop()
            self._monitor_timer.start(int(settle * 1000) + 20 if settle > 0 else 80)
