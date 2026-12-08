"""翻译管线协调：启动 worker、接收状态/错误/结果、收尾与回滚。"""

from __future__ import annotations

import copy

from PySide6.QtCore import Qt

from app.logger import get_logger
from app.models import CaptureInfo, TextRegion
from services.ocr.base import create_ocr_engine
from ui.motion import STATUS_HOLD
from utils.stability import CONFIRMED, PENDING
from workers.translation_worker import PipelineTask

log = get_logger("application")


class PipelineMixin:
    """翻译管线协调：启动 worker、接收状态/错误/结果、收尾与回滚。"""

    def _commit_stable_text(self, texts=None) -> None:
        """放行的那組文字已經顯示出來了：之後辨識到一樣的文字就不再翻譯。

        ``texts``：辨識與翻譯分開進行時，翻好的那一筆自己說明顯示的是哪一組文字（辨識早就繼續往下看了）。"""
        if self._monitor_active and self._monitor_stabilizer is not None:
            if texts is not None:
                self._monitor_stabilizer.commit_texts(texts)
            else:
                self._monitor_stabilizer.commit()

    def _reset_translation_context(self) -> None:
        """新的擷取、監控開始／停止＝換了一段內容，先前記住的上下文不該再影響翻譯。"""
        if self.translator is not None:
            self.translator.reset_context()

    def set_text_direction(self, vertical: bool) -> None:
        """主視窗的「文字方向」：這次要翻的文字是直排（由上往下、欄由右往左）還是橫排（預設）。

        只在這次執行有效，不存進設定檔，下次啟動又是橫排。即時監控中換方向，下一輪就照新的方向辨識。"""
        vertical = bool(vertical)
        if vertical == self._text_vertical:
            return
        self._text_vertical = vertical
        if self._monitor_active:
            self._forget_displayed_translations()  # 同一格畫面換個方向會讀出不同的文字，不能被「畫面沒變」略過
        self.set_status("文字方向：直向（由上往下、由右往左）" if vertical else "文字方向：橫向")

    def _ocr_engine_for_direction(self):
        """這一輪要用的 OCR 引擎：直向文字需要能辨識直排的引擎；目前選的不行（例如 Windows 內建 OCR）就改用 RapidOCR。"""
        engine = self.ocr_engine
        if not self._text_vertical or getattr(engine, "supports_vertical", False):
            return engine
        if self._vertical_ocr_engine is None:
            try:
                import services.ocr.rapidocr_ocr  # noqa: F401  （確保已註冊）

                self._vertical_ocr_engine = create_ocr_engine("rapidocr", self.config.section("ocr"), self.config)
            except Exception as exc:  # RapidOCR 沒裝：交給管線回報「目前的 OCR 引擎不能辨識直向文字」
                log.warning("無法建立直向文字用的 RapidOCR：%s", exc)
                return engine
        return self._vertical_ocr_engine

    def _start_pipeline(self, capture: CaptureInfo) -> None:
        if not self._monitor_active:  # 監控期間每一輪都是同一段內容的延續，要保留上下文
            self._reset_translation_context()
        if not self._cancel_worker():
            self._abort_capture(
                "上一次翻譯仍在結束，請稍後重試",
                failed=True,
                error_title="任務仍在執行",
                error_message="舊任務尚未安全結束，沒有啟動新的翻譯。",
            )
            return
        try:
            config_snapshot = copy.copy(self.config)
            config_snapshot.data = copy.deepcopy(self.config.data)
            self.worker = PipelineTask(
                capture=capture,
                ocr_engine=self._ocr_engine_for_direction(),
                translator=self.translator,
                config=config_snapshot,
                gate=self._monitor_stabilizer.observe if self._monitor_active and self._monitor_stabilizer else None,
                vertical=self._text_vertical,
                # 暫停翻譯中只辨識、不翻譯（辨識與翻譯串在一起的設定也一樣），文字改變了由 _on_translation_job 處理
                defer_translation=self._decoupled_enabled() or self._monitor_paused,
            )
            self.worker.job.connect(self._on_translation_job)
            self.worker.status.connect(self._on_worker_status)
            self.worker.error.connect(self._on_worker_error)
            self.worker.result.connect(self.on_pipeline_result)
            self.worker.finished.connect(self._on_worker_finished)
            self.worker.start()
        except Exception as exc:
            log.exception("啟動翻譯任務失敗")
            self._abort_capture(
                "無法啟動翻譯任務",
                failed=True,
                error_title="處理失敗",
                error_message=str(exc),
            )

    def _on_worker_status(self, text: str) -> None:
        signal_sender = self.sender()
        if (
            self._shutting_down
            or (self._capture_session is None and not self._monitor_active)
            or (signal_sender is not None and signal_sender is not self.worker)
        ):
            return
        if self._monitor_paused:
            return  # 暫停中每秒辨識一次：狀態列不要一直被「正在識別...」蓋掉「已暫停」
        self.set_status(text)
        if not self._monitor_active:
            self.floating_status.set_text(text)

    def _on_worker_error(self, message: str) -> None:
        signal_sender = self.sender()
        if (
            self._shutting_down
            or (self._capture_session is None and not self._monitor_active)
            or (signal_sender is not None and signal_sender is not self.worker)
        ):
            return
        if self._monitor_active:
            # 画面里没有文字是常态（视频/空白），不算错误，照常继续轮询
            if message.startswith("沒有識別到文字"):
                self._monitor_no_text = True
                self._monitor_idle_hash = self._monitor_frame_hash
                self._arm_no_text_timer()
                self.set_status("暫停中：當前畫面沒有可翻譯的文字" if self._monitor_paused else "監控中：當前畫面沒有可翻譯的文字")
            else:
                self._pipeline_error = message
                self.set_status(f"監控出錯：{message}")
            return
        self._pipeline_error = message
        self.set_status(f"處理失敗：{message}")

    def _on_worker_finished(self) -> None:
        signal_sender = self.sender()
        if signal_sender is not None and signal_sender is not self.worker:
            return
        finished_worker = self.worker
        if finished_worker is None:
            return
        self.worker = None
        finished_worker.deleteLater()
        if self._shutting_down:
            return
        if self._monitor_active:
            if self._pipeline_succeeded or self._monitor_no_text:
                self._monitor_errors = 0
            else:
                self._monitor_errors += 1
                if self._monitor_errors >= int(
                    self.config.get("monitor.max_consecutive_errors", 3)
                ):
                    self.stop_monitor(reason="連續翻譯失敗，已停止即時監控")
                    return
            self._monitor_no_text = False
            self._monitor_schedule_next()
            return
        if self._pipeline_succeeded:
            session = self._capture_session
            self._capture_session = None
            if self.window is not None and session is not None:
                self.window.finish_capture(session.mode)
            self._set_busy(False)
            self.floating_status.hide_fade(delay_ms=STATUS_HOLD)
            self._auto_start_monitor()
            self._transcript_finish_single_shot()  # 沒有接著監控：這一句的結束時間不可知，直接寫出
            return
        if self._empty_result_keeps_frame():
            # 框選的範圍裡沒有可翻譯的文字（字幕還沒出現、框到空白處）：照樣建出監視框，讓使用者先調整位置與大小，字幕出現時自動翻譯
            session = self._capture_session
            self._capture_session = None
            if self.window is not None and session is not None:
                self.window.finish_capture(session.mode)
            self._set_busy(False)
            self.floating_status.set_text("已建立監視框")
            self.floating_status.hide_fade(delay_ms=STATUS_HOLD)
            self._auto_start_monitor()
            if self._monitor_active:
                self.set_status("沒有識別到文字，已建立監視框：先調整位置與大小，字幕出現時會自動翻譯")
            else:  # 監控沒有開成：照一般的失敗處理
                self.set_status(self._pipeline_error)
            return
        message = self._pipeline_error or "處理已取消"
        show_dialog = bool(self._pipeline_error)
        self._abort_capture(
            message,
            failed=show_dialog,
            error_title="處理失敗" if show_dialog else "",
            error_message=message if show_dialog else "",
        )

    def _empty_result_keeps_frame(self) -> bool:
        """這次框選沒有識別到可翻譯的文字，但還是要把監視框建出來嗎？

        只有框選區域（才有框）、結果是「沒有文字」（不是翻譯模型或 OCR 出錯、也不是被取消），而且設定允許擷取後自動進入即時監控。"""
        session = self._capture_session
        return bool(
            session is not None
            and session.mode == "region"
            and (self._pipeline_error or "").startswith("沒有識別到")
            and self._last_capture is not None
            and self.config.get("monitor.enabled", True)
            and self.config.get("monitor.auto_start", True)
            and not self._monitor_active
            and not self._shutting_down
        )

    def _cancel_worker(self) -> bool:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            if not self.worker.wait(1000):
                return False
        if self.worker is not None:
            self.worker.deleteLater()
        self.worker = None
        return True

    def on_pipeline_result(self, payload: dict) -> None:
        signal_sender = self.sender()
        if (
            self._shutting_down
            # 即時監控是在單次擷取結束（session 已清空）之後才啟動的，沒有 session 是常態；
            # 上游漏了這個例外，導致每一輪監控結果都被丟掉並被判為連續失敗。
            or (self._capture_session is None and not self._monitor_active)
            or (signal_sender is not None and signal_sender is not self.worker)
        ):
            return
        self._present_result(payload)

    def _present_result(self, payload: dict, commit_texts=None) -> None:
        """把一筆結果顯示出來（監控與單次擷取共用）。``commit_texts`` 見 :meth:`_commit_stable_text`。"""
        capture: CaptureInfo = payload["capture"]
        verdict = payload.get("verdict", CONFIRMED)
        self._cancel_no_text_timer()  # 這一輪抓到文字了：不用因為「沒有字幕」關掉譯文
        if verdict != CONFIRMED:
            # 穩定化：文字與已顯示的相同（不必再翻譯），或是新文字還沒穩定。畫面維持原樣，也不算失敗。
            self._pipeline_succeeded = True
            if verdict == PENDING:
                self.set_status("監控中：等待字幕穩定")
            else:
                # 畫面上的字幕就是已經顯示的那句：還在翻、或排著隊的別句（中途閃過的字幕）都作廢
                self._cancel_translation_jobs()
            return
        if self._monitor_active and self._monitor_paused:
            # 暫停前就翻好、還在事件佇列裡的結果：暫停了就不顯示（辨識的那一側也不算失敗）
            self._pipeline_succeeded = True
            return
        regions: list[TextRegion] = payload["regions"]
        recognized_count = int(payload.get("recognized_count", len(regions)))
        translated_count = int(
            payload.get("translated_count", max(0, len(regions)))
        )
        failed_count = int(payload.get("failed_count", 0))
        if self.overlay_manager is None:
            return
        if not regions:
            self._pipeline_error = "沒有識別到可翻譯的文字"
            return
        # 监控模式下，内容没变就保留当前覆盖层不重绘，避免整屏闪烁
        if self._monitor_active:
            from app.monitor_utils import known_translations, region_signature

            signature = region_signature(capture, regions)
            self._monitor_known = known_translations(regions)
            if signature == self._monitor_signature:
                self._pipeline_succeeded = True
                self._commit_stable_text(commit_texts)
                return
            self._monitor_signature = signature
        # Preserve the previous translation until a new result actually exists;
        # that lets cancellation/OCR errors restore it without stale ghost windows.
        # 监控模式不整屏清屏（避免闪烁），只更新变化的文本块。
        if not self._monitor_active:
            self.overlay_manager.clear_all()
        overlay_visible = self.overlay_manager.show_regions(
            capture, regions, animate_new_only=self._monitor_active
        )
        self._sync_overlay_state(overlay_visible)
        if self._monitor_active and self._monitor_region_selector is not None:
            self._monitor_region_selector.raise_()
        self._pipeline_succeeded = True
        self._commit_stable_text(commit_texts)
        self._transcript_show(regions, single_shot=not self._monitor_active)
        if failed_count:
            self.set_status(
                f"識別 {recognized_count} 個文本塊，已翻譯 {translated_count} 個，"
                f"{failed_count} 個保留原文"
            )
        else:
            self.set_status(
                f"翻譯完成：識別 {recognized_count} 個文本塊，"
                f"已翻譯 {translated_count} 個"
            )
        self.floating_status.set_text("翻譯完成")
        self._save_history(capture, regions)
        original = "\n".join(str(getattr(r, "text", "") or "") for r in regions)
        translated = "\n".join(str(getattr(r, "translated_text", "") or "") for r in regions)
        self._last_original_text = original
        self._last_translated_text = translated
