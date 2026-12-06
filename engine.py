"""
engine.py — Аудио-ядро приложения «Эхо»:
- Синтез речи: чистые облачные мультиязычные голоса Edge-TTS (Andrew, Brian, Ava, Emma)
- Параллельный вывод без взаимной блокировки через независимые OutputStream (наушники + BlackHole 2ch)
- Синхронный перевод: каждый голос озвучивает переведенный английский текст своим голосом
"""

import asyncio
import os
import re
import tempfile
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf
import edge_tts
from deep_translator import GoogleTranslator, MyMemoryTranslator

# ---------------------------------------------------------------------------
# Нормализатор сленга
# ---------------------------------------------------------------------------

SLANG: dict[str, str] = {
    "спс":    "спасибо",
    "мб":     "может быть",
    "пж":     "пожалуйста",
    "кста":   "кстати",
    "нзч":    "не за что",
    "ку":     "привет",
    "го":     "пойдём",
    "норм":   "нормально",
    "ок":     "хорошо",
    "хз":     "не знаю",
    "фастом": "быстро",
    "лол":    "смешно",
}


def _normalize(text: str) -> str:
    """Заменяет частые сокращения на полные слова."""
    words = text.split()
    normalized = []
    for w in words:
        cleaned = re.sub(r"[^\w]", "", w).lower()
        if cleaned in SLANG:
            rep = SLANG[cleaned]
            normalized.append(w.lower().replace(cleaned, rep))
        else:
            normalized.append(w)
    return " ".join(normalized)


def _split_text(text: str) -> list[str]:
    """Разбивает текст на смысловые фрагменты по знакам завершения мысли."""
    chunks = re.findall(r'([^.?!;\n]+[.?!;\n]*)', text)
    result = [c.strip() for c in chunks if c.strip()]
    return result if result else [text.strip()]


# ---------------------------------------------------------------------------
# RAM-кэш чанков и сглаживание микро-щелчков
# ---------------------------------------------------------------------------

_AUDIO_RAM_CACHE: dict[tuple[str, str, str, str], tuple[np.ndarray, int]] = {}
_CACHE_MAX_SIZE = 100


def _apply_micro_fade(data: np.ndarray, fade_samples: int = 192) -> np.ndarray:
    """Сглаживает начало и конец аудио (micro-fade), чтобы избежать щелчков на стыках предложений."""
    if len(data) <= fade_samples * 2:
        return data
    fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    data[:fade_samples] *= fade_in[:, np.newaxis]
    data[-fade_samples:] *= fade_out[:, np.newaxis]
    return data


# ---------------------------------------------------------------------------
# AudioEngine
# ---------------------------------------------------------------------------

class AsyncCrossThreadLock:
    """Асинхронный мьютекс, безопасно работающий между независимыми asyncio event loop в потоках."""
    def __init__(self):
        self._lock = threading.Lock()

    async def acquire(self):
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._lock.acquire)
        return True

    def release(self):
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.release()


class AudioEngine:

    def __init__(self):
        self.hp_device, self.bh_device = self._find_devices()
        self.blackhole_idx: int | None = self.bh_device
        self.default_out: str = "default"

        if self.bh_device is not None:
            print(f"[Engine] BlackHole 2ch → #{self.bh_device}")
        else:
            print("[Engine] BlackHole 2ch не обнаружен (вывод только в наушники)")

        # UI Коллбэки
        self.on_speaking_start: Callable | None = None
        self.on_speaking_done: Callable | None = None

        self._active_streams: list[sd.OutputStream] = []
        self._streams_lock = threading.Lock()
        self._synth_lock = AsyncCrossThreadLock()
        self._is_speaking = False

    def _find_devices(self):
        devices = sd.query_devices()
        hp_idx = sd.default.device[1]
        bh_idx = None
        for idx, dev in enumerate(devices):
            if "BlackHole 2ch" in dev["name"] and dev["max_output_channels"] > 0:
                bh_idx = idx
                break
        return hp_idx, bh_idx

    def stop(self):
        """Немедленно останавливает все активные аудиопотоки."""
        with self._streams_lock:
            for s in self._active_streams:
                try:
                    s.abort()
                    s.close()
                except Exception:
                    pass
            self._active_streams.clear()
        try:
            sd.stop()
        except Exception:
            pass
        self._is_speaking = False
        if self.on_speaking_done:
            try:
                self.on_speaking_done()
            except Exception:
                pass

    async def synthesize_and_play(
        self,
        text,
        voice="en-US-AndrewMultilingualNeural",
        rate=0,
        pitch=0,
        hp_vol=1.0,
        bh_vol=1.0,
        translate=False,
    ):
        if not text or not str(text).strip():
            return

        async with self._synth_lock:
            self._is_speaking = True
            t_start = time.time()

            target_text = _normalize(str(text).strip())
            target_voice = voice if voice else "en-US-AndrewMultilingualNeural"  # Сохраняем выбранный голос

            # Перевод без смены голоса
            if translate:
                try:
                    loop = asyncio.get_running_loop()

                    def _do_translate(txt: str) -> str:
                        try:
                            res = GoogleTranslator(source="auto", target="en").translate(txt)
                            if res and res.strip():
                                return res.strip()
                        except Exception:
                            pass
                        try:
                            res = MyMemoryTranslator(source="ru-RU", target="en-US").translate(txt)
                            if res and res.strip():
                                return res.strip()
                        except Exception:
                            pass
                        return txt

                    translated = await asyncio.wait_for(
                        loop.run_in_executor(None, _do_translate, target_text),
                        timeout=4.0,
                    )
                    if translated and translated.strip():
                        target_text = translated.strip()
                        print(f"[Engine] Translated: «{target_text}» (voice: {target_voice})")
                except Exception as err:
                    print(f"[Engine] Translate error: {err}")

            # Форматирование параметров
            try:
                if isinstance(rate, str) and "%" in rate:
                    r_val = int(re.sub(r"[^\d\-+]", "", rate) or 0)
                else:
                    r_val = int(float(rate))
            except Exception:
                r_val = 0

            try:
                if isinstance(pitch, str) and "hz" in pitch.lower():
                    p_val = int(re.sub(r"[^\d\-+]", "", pitch) or 0)
                else:
                    p_val = int(float(pitch))
            except Exception:
                p_val = 0

            rate_str = f"{'+' if r_val >= 0 else ''}{r_val}%"
            pitch_str = f"{'+' if p_val >= 0 else ''}{p_val}Hz"

            chunks = _split_text(target_text)
            if not chunks:
                self._is_speaking = False
                return

            print(f"[Engine] Запуск потокового воспроизведения {len(chunks)} фрагментов ({target_voice})...")

            queue = asyncio.Queue()
            hp_vol_f = float(hp_vol) / 100.0 if float(hp_vol) > 1.0 else float(hp_vol)
            bh_vol_f = float(bh_vol) / 100.0 if float(bh_vol) > 1.0 else float(bh_vol)

            # ── Producer (фоновая предгенерация чанков) ──────────────────────
            async def producer():
                for idx, chunk_text in enumerate(chunks):
                    if not self._is_speaking:
                        break

                    cache_key = (chunk_text, target_voice, rate_str, pitch_str)
                    if cache_key in _AUDIO_RAM_CACHE:
                        cached_data, cached_sr = _AUDIO_RAM_CACHE[cache_key]
                        print(f"[Producer] Взято из RAM-кэша (0 мс): «{chunk_text}»")
                        await queue.put((cached_data.copy(), cached_sr, chunk_text))
                        continue

                    p_start = time.time()
                    communicate = edge_tts.Communicate(
                        chunk_text, target_voice, rate=rate_str, pitch=pitch_str
                    )
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                        tmp_path = tmp.name
                    try:
                        # Таймаут на короткий фрагмент
                        await asyncio.wait_for(communicate.save(tmp_path), timeout=8.0)
                        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
                            continue

                        data, samplerate = sf.read(tmp_path, dtype="float32")
                        if len(data.shape) == 1:
                            data = np.column_stack((data, data))

                        # Сглаживание краев аудио (micro-fade) для устранения щелчков
                        data = _apply_micro_fade(data)

                        # Сохранение в RAM-кэш (с вытеснением старых при превышении лимита)
                        if len(_AUDIO_RAM_CACHE) >= _CACHE_MAX_SIZE:
                            _AUDIO_RAM_CACHE.pop(next(iter(_AUDIO_RAM_CACHE)))
                        _AUDIO_RAM_CACHE[cache_key] = (data.copy(), samplerate)

                        p_dur = time.time() - p_start
                        print(f"[Producer] Фрагмент {idx+1}/{len(chunks)} готов за {p_dur:.2f}с: «{chunk_text}»")
                        await queue.put((data, samplerate, chunk_text))
                    except Exception as err:
                        print(f"[Producer] Ошибка фрагмента {idx+1} («{chunk_text}»): {err}")
                    finally:
                        if os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except Exception:
                                pass
                await queue.put(None)

            # ── Consumer (мгновенное непрерывное воспроизведение) ────────────
            async def consumer():
                loop = asyncio.get_running_loop()
                s_hp = None
                s_bh = None
                first_sound = True

                # Сброс буфера CoreAudio перед началом стриминга
                try:
                    sd.stop()
                except Exception:
                    pass

                try:
                    while self._is_speaking:
                        item = await queue.get()
                        if item is None:
                            break

                        data, samplerate, chunk_text = item

                        # Открытие OutputStream при первом чанке с известным samplerate
                        if s_hp is None and self.hp_device is not None and hp_vol_f > 0:
                            try:
                                s_hp = sd.OutputStream(
                                    device=self.hp_device, channels=2, samplerate=samplerate
                                )
                                s_hp.start()
                            except Exception as e:
                                print(f"[Consumer] Ошибка открытия HP: {e}")

                        if s_bh is None and self.bh_device is not None and bh_vol_f > 0:
                            try:
                                s_bh = sd.OutputStream(
                                    device=self.bh_device, channels=2, samplerate=samplerate
                                )
                                s_bh.start()
                            except Exception as e:
                                print(f"[Consumer] Ошибка открытия BH: {e}")

                        active = [s for s in (s_hp, s_bh) if s is not None]
                        with self._streams_lock:
                            self._active_streams = list(active)

                        if first_sound:
                            first_sound = False
                            print(f"[Consumer] ▶ Первое предложение зазвучало через {time.time() - t_start:.2f} сек.")
                            if self.on_speaking_start:
                                try:
                                    self.on_speaking_start()
                                except Exception:
                                    pass

                        # Параллельная запись чанка в наушники и BlackHole
                        def _play_chunk():
                            threads = []
                            if s_hp is not None and hp_vol_f > 0:
                                d_hp = np.ascontiguousarray(data * hp_vol_f, dtype=np.float32)
                                threads.append(threading.Thread(target=lambda: s_hp.write(d_hp), daemon=True))
                            if s_bh is not None and bh_vol_f > 0:
                                d_bh = np.ascontiguousarray(data * bh_vol_f, dtype=np.float32)
                                threads.append(threading.Thread(target=lambda: s_bh.write(d_bh), daemon=True))
                            for t in threads:
                                t.start()
                            for t in threads:
                                t.join()

                        await loop.run_in_executor(None, _play_chunk)

                finally:
                    with self._streams_lock:
                        for s in (s_hp, s_bh):
                            if s is not None:
                                try:
                                    s.stop()
                                    s.close()
                                except Exception:
                                    pass
                        self._active_streams.clear()

            try:
                await asyncio.gather(producer(), consumer())
            finally:
                self._is_speaking = False
                if self.on_speaking_done:
                    try:
                        self.on_speaking_done()
                    except Exception:
                        pass
                label = target_text[:40] + ("…" if len(target_text) > 40 else "")
                print(f"[Engine] ✓ Воспроизведение завершено: «{label}» ({time.time() - t_start:.2f} сек)")
