"""
main.py — точка входа приложения «Эхо» TTS:
- PyWebView фреймлесс HUD окно (стандартное поведение слоев окна, on_top=False)
- Нативное плавное перетаскивание окна на macOS (AppKit)
- Полнофункциональный JS-мост
"""

import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import traceback
import webview

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

try:
    import certifi
    _ca_bundle = certifi.where()
    if _ca_bundle:
        os.environ.setdefault("SSL_CERT_FILE", _ca_bundle)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca_bundle)
except Exception:
    pass

from engine import AudioEngine, get_app_data_dir

# Определение рабочей директории (поддержка запуска из исходников и из PyInstaller bundle)
if getattr(sys, "frozen", False):
    BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(os.path.join(BASE_DIR, "web", "index.html")):
        alt_res = os.path.join(os.path.dirname(BASE_DIR), "Resources")
        if os.path.exists(os.path.join(alt_res, "web", "index.html")):
            BASE_DIR = alt_res
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INDEX_URL = Path(os.path.join(BASE_DIR, "web", "index.html")).resolve().as_uri()

# Кроссплатформенное хранилище пользовательских фраз (сохраняется между запусками)
APP_DATA_DIR = get_app_data_dir()
os.makedirs(APP_DATA_DIR, exist_ok=True)
PHRASES_FILE = os.path.join(APP_DATA_DIR, "phrases.json")

# Первичная инициализация phrases.json из шаблона проекта (если в App Support еще нет)
if not os.path.exists(PHRASES_FILE):
    src_phrases = os.path.join(BASE_DIR, "phrases.json")
    if os.path.exists(src_phrases):
        try:
            shutil.copy(src_phrases, PHRASES_FILE)
        except Exception:
            pass


def _load_phrases() -> list:
    try:
        if os.path.exists(PHRASES_FILE):
            with open(PHRASES_FILE, encoding="utf-8", errors="replace") as f:
                content = f.read().strip()
                if not content:
                    return []
                data = json.loads(content)
                if isinstance(data, list):
                    return data
    except Exception as e:
        print(f"[Api] Ошибка загрузки фраз: {e}")

    return []


def _save_phrases(phrases: list):
    try:
        with open(PHRASES_FILE, "w", encoding="utf-8") as f:
            json.dump(phrases, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[Api] Ошибка сохранения фраз: {e}")


# ---------------------------------------------------------------------------
# JS API
# ---------------------------------------------------------------------------

class Api:
    def __init__(self):
        self.engine = AudioEngine()
        self._engine = self.engine
        self.window: webview.Window | None = None
        self._window: webview.Window | None = None
        self._is_visible = True

        # Постоянный event loop для переиспользования TCP/TLS-соединений Edge-TTS
        self._tts_loop = asyncio.new_event_loop()
        self.engine.register_persistent_loop(self._tts_loop)
        threading.Thread(
            target=self._run_tts_loop,
            daemon=True,
        ).start()

        # Неблокирующие коллбэки обновления интерфейса
        self.engine.on_speaking_start = self._on_start
        self.engine.on_speaking_done  = self._on_done

    def _run_tts_loop(self):
        asyncio.set_event_loop(self._tts_loop)
        self._tts_loop.run_forever()

    def _safe_eval_js(self, script: str):
        win = self.window or self._window
        if not win:
            return
        def _run():
            try:
                win.evaluate_js(script)
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()

    def _on_start(self):
        self._safe_eval_js("if (window.setPlayingState) setPlayingState(true);")

    def _on_done(self):
        self._safe_eval_js("if (window.setPlayingState) setPlayingState(false);")

    # ── Синтез речи ─────────────────────────────────────────────────────────

    def speak(self, text, *args, **kwargs):
        """Максимально устойчивый метод вызова синтеза речи с расширенным логированием."""
        print(f"[DEBUG API] Received speak call: text='{text}', args={args}, kwargs={kwargs}")

        # Поддержка передачи аргументов как словаря (payload) или позиционных параметров
        if isinstance(text, dict):
            data = text
            text = data.get("text", "")
            voice = data.get("voice", "en-US-AndrewMultilingualNeural")
            rate = data.get("rate", 0)
            pitch = data.get("pitch", 0)
            hp_vol = float(data.get("hp_vol", data.get("vol_headphones", 1.0)))
            bh_vol = float(data.get("bh_vol", data.get("vol_cable", 1.0)))
            translate = bool(data.get("translate", data.get("translate_to_en", False)))
        else:
            if not text or not str(text).strip():
                return {"status": "empty_text"}
            voice = kwargs.get("voice", args[0] if len(args) > 0 else "en-US-AndrewMultilingualNeural")
            rate = kwargs.get("rate", args[1] if len(args) > 1 else 0)
            pitch = kwargs.get("pitch", args[2] if len(args) > 2 else 0)
            hp_vol = float(kwargs.get("hp_vol", args[3] if len(args) > 3 else 1.0))
            bh_vol = float(kwargs.get("bh_vol", args[4] if len(args) > 4 else 1.0))
            translate = bool(kwargs.get("translate", args[5] if len(args) > 5 else False))

        if not text or not str(text).strip():
            return {"status": "empty_text"}

        # Немедленно прерываем предыдущее воспроизведение (Barge-in) до запуска нового потока
        session_id = self.engine.begin_session()

        async def _worker_coro():
            try:
                print(f"[DEBUG TTS] Starting synthesis session #{session_id} for: '{text}' with voice {voice}")
                await self.engine.synthesize_and_play(
                    text=str(text),
                    voice=str(voice),
                    rate=rate,
                    pitch=pitch,
                    hp_vol=hp_vol,
                    bh_vol=bh_vol,
                    translate=translate,
                    session_id=session_id,
                )
                print(f"[DEBUG TTS] Session #{session_id} finished.")
            except Exception:
                print(f"[ERROR TTS Worker] Exception in session #{session_id}:")
                traceback.print_exc()
            finally:
                # Сбрасываем кнопку только если эта сессия не была вытеснена новым вызовом speak()
                if session_id == self.engine.session_id:
                    self._on_done()

        asyncio.run_coroutine_threadsafe(_worker_coro(), self._tts_loop)
        return {"status": "started", "session_id": session_id}

    def stop(self):
        print("[DEBUG API] stop called")
        self.engine.stop()
        self._on_done()
        return True

    # ── Плавное перемещение окна (macOS Cocoa / Windows WinForms) ──────────

    def move_by(self, dx: int, dy: int):
        """Плавное перемещение окна с учётом платформы (AppKit на macOS, win.move на Windows)."""
        win = self.window or self._window
        if not win:
            return True

        if sys.platform == "darwin":
            def _do_move():
                try:
                    native_win = getattr(win, "native", None)
                    if native_win:
                        import AppKit
                        origin = native_win.frame().origin
                        native_win.setFrameOrigin_(AppKit.NSPoint(origin.x + dx, origin.y - dy))
                    else:
                        win.move(int(win.x + dx), int(win.y + dy))
                except Exception:
                    pass

            try:
                from PyObjCTools import AppHelper
                AppHelper.callAfter(_do_move)
            except Exception:
                _do_move()
        else:
            try:
                win.move(int(win.x + dx), int(win.y + dy))
            except Exception:
                pass

        return True

    # ── Управление окном ────────────────────────────────────────────────────

    def minimize(self):
        def _min():
            import time
            time.sleep(0.02)
            win = self.window or self._window
            if win:
                try:
                    win.minimize()
                    self._is_visible = False
                except Exception:
                    pass
        threading.Thread(target=_min, daemon=True).start()
        return True

    def close_app(self):
        """Безопасное мгновенное закрытие без блокировки WebKit транзакции."""
        def _exit():
            import time
            time.sleep(0.04)
            self.engine.shutdown()
            time.sleep(0.08)
            win = self.window or self._window
            if win:
                try:
                    win.destroy()
                except Exception:
                    pass
            import os
            os._exit(0)

        threading.Thread(target=_exit, daemon=True).start()
        return True

    # ── Статус ──────────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        return {
            "blackhole_ready": self.engine.blackhole_idx is not None,
            "blackhole_index": self.engine.blackhole_idx,
            "default_output":  getattr(self.engine, "default_out", "default"),
            "platform":        sys.platform,
        }

    # ── Soundboard / Phrases ────────────────────────────────────────────────

    def get_phrases(self) -> list:
        phrases = _load_phrases()
        print(f"[Api] get_phrases -> {len(phrases)} фраз")
        return phrases

    def warmup_saved_phrases(self, phrases_list: list[str] | None = None, initial_delay: float = 3.0):
        """Запускает фоновый прогрев быстрых фраз саундборда в общем TTS event loop."""
        if phrases_list is None:
            loaded = _load_phrases()
            texts = [
                str(p.get("text", "")).strip()
                for p in loaded
                if isinstance(p, dict) and p.get("text")
            ]
        else:
            texts = [str(t).strip() for t in phrases_list if t and str(t).strip()]

        if not texts or self._tts_loop.is_closed():
            return

        try:
            asyncio.run_coroutine_threadsafe(
                self.engine.warmup_phrases(texts, initial_delay=initial_delay),
                self._tts_loop,
            )
        except Exception:
            pass

    def add_phrase(self, text: str) -> list:
        if not text or not text.strip():
            return _load_phrases()
        phrases = _load_phrases()
        colors = ["sage", "lavender", "sand", "coral"]
        clean_text = text.strip()
        phrases.append({
            "text":  clean_text,
            "color": colors[len(phrases) % len(colors)],
        })
        _save_phrases(phrases)
        self.warmup_saved_phrases([clean_text], initial_delay=0.1)
        print(f"[Api] add_phrase: «{clean_text}» (всего: {len(phrases)})")
        return phrases

    def delete_phrase(self, index: int) -> list:
        phrases = _load_phrases()
        if 0 <= index < len(phrases):
            removed = phrases.pop(index)
            _save_phrases(phrases)
            print(f"[Api] delete_phrase: #{index} «{removed.get('text')}»")
        return phrases


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------

def main():
    api = Api()
    is_windows = sys.platform == "win32"

    window = webview.create_window(
        title            = "Эхо",
        url              = INDEX_URL,
        js_api           = api,
        width            = 600,
        height           = 330,
        resizable        = False,
        frameless        = True,
        easy_drag        = False,
        on_top           = False,
        transparent      = not is_windows,
        background_color = "#18191B" if is_windows else "#000000",
    )

    api.window = window
    api._window = window

    # Фоновый прогрев коротких фраз саундборда в RAM-кэш (старт через 3 сек)
    api.warmup_saved_phrases()

    # Чистовой запуск: debug=False отключает DevTools / Web Inspector
    webview.start(debug=False)


if __name__ == "__main__":
    main()
