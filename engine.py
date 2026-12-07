"""
engine.py — Аудио-ядро приложения «Эхо» (Production Streaming TTS):
- Иерархический адаптивный чанкинг (_split_text): целые короткие фразы <200 симв., быстрый 1-й чанк <=115 на длинных текстах
- TTFA-first + Ordered Prefetch Pipeline: приоритет 1-го чанка (обязателен к старту), затем предзагрузка (Semaphore(1), 180 мс)
- Переиспользование IPv4 TCP/TLS-коннектора aiohttp (ReusableTCPConnector) и дедупликация одинаковых чанков
- Callback-вывод sounddevice.OutputStream: плавный 20 мс fade-out при Stop/Barge-in (без abort), 200 мс тишины в конце,
  авто-закрытие после 9 с простоя и проверка переключения устройства вывода (sd.default.device[1])
- Запись подробных таймингов и ошибок в echo.log (в папке данных приложения)
"""

import asyncio
from collections import deque
from datetime import datetime
import io
import os
import re
import socket
import ssl
import sys
import tempfile
import threading
import time
from typing import Callable

import aiohttp
try:
    import certifi
except ImportError:
    certifi = None
import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
from deep_translator import GoogleTranslator

_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

if certifi is not None:
    try:
        _ca_bundle = certifi.where()
        if _ca_bundle:
            os.environ.setdefault("SSL_CERT_FILE", _ca_bundle)
            os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca_bundle)
    except Exception:
        pass


def _create_ssl_context() -> ssl.SSLContext:
    """Создаёт SSLContext с CA-бандлом certifi (актуально для Windows PyInstaller .exe)."""
    if certifi is not None:
        try:
            ca_path = certifi.where()
            if ca_path:
                return ssl.create_default_context(cafile=ca_path)
        except Exception:
            pass
    return ssl.create_default_context()

# ---------------------------------------------------------------------------
# Кроссплатформенный каталог данных и логирования (echo.log, phrases.json)
# ---------------------------------------------------------------------------

def get_app_data_dir() -> str:
    """Возвращает рабочую папку данных приложения Echo для текущей ОС."""
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Echo")
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return os.path.join(appdata, "Echo")
        return os.path.expanduser("~/.echo")
    return os.path.expanduser("~/.local/share/Echo")


_LOG_DIR = get_app_data_dir()
_LOG_PATH = os.path.join(_LOG_DIR, "echo.log")
_LOG_LOCK = threading.Lock()
_LOG_FILE = None

try:
    os.makedirs(_LOG_DIR, exist_ok=True)
    _LOG_FILE = open(_LOG_PATH, "w", encoding="utf-8", errors="replace", buffering=1)
except Exception:
    _LOG_FILE = None


def _log(msg: str):
    """Пишет лог с миллисекундами в stdout и в echo.log с немедленным сбросом на диск."""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {msg}"
    with _LOG_LOCK:
        if sys.stdout is not None:
            try:
                print(line, flush=True)
            except Exception:
                pass
        if _LOG_FILE is not None:
            try:
                _LOG_FILE.write(line + "\n")
                _LOG_FILE.flush()
            except Exception:
                pass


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


def _normalize_line(line: str) -> str:
    """Нормализует сленг в пределах одной строки, сохраняя структуру пробелов."""
    words = line.split()
    normalized = []
    for w in words:
        cleaned = re.sub(r"[^\w]", "", w).lower()
        if cleaned in SLANG:
            rep = SLANG[cleaned]
            normalized.append(w.lower().replace(cleaned, rep))
        else:
            normalized.append(w)
    return " ".join(normalized)


def _normalize(text: str) -> str:
    """Заменяет частые сокращения на полные слова, сохраняя переносы строк (абзацы)."""
    lines = text.splitlines()
    return "\n".join(_normalize_line(line) for line in lines)


# ---------------------------------------------------------------------------
# Умный иерархический чанкинг (_split_text)
# ---------------------------------------------------------------------------

_DOT_SENTINEL = "\uE000"
_ABBREV_RE = re.compile(
    r"(?<!\w)(?:"
    r"т\.д\.|т\.п\.|т\.е\.|т\.к\.|т\.н\.|т\.о\.|н\.э\.|"
    r"др\.|пр\.|см\.|рис\.|стр\.|гг?\.|ул\.|руб\.|коп\.|мин\.|сек\.|тыс\.|млн\.|млрд\.|"
    r"Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.|Sr\.|Jr\.|St\.|vs\.|etc\.|e\.g\.|i\.e\."
    r")",
    re.IGNORECASE,
)
_CLAUSE_PUNCT_RE = re.compile(r"(?<!\d)[,:](?!\d)|[,:](?=\s|$)|[—–]|(?<=\s)-(?=\s)")

SHORT_PHRASE_WHOLE_LIMIT = 200
FIRST_CHUNK_LIMIT = 75
NEXT_CHUNK_LIMIT = 200
SHORT_MERGE_LIMIT = 145


def _has_speakable_chars(text: str) -> bool:
    """Проверяет наличие хотя бы одной буквы или цифры (фильтрует эмодзи и голую пунктуацию)."""
    return any(ch.isalnum() for ch in text)


def _find_clause_split(text: str, limit: int, min_pos: int = 15) -> int | None:
    """Находит ближайшую справа границу придаточного/пунктуации в пределах лимита."""
    window = text[: limit + 1]
    best = None
    for m in _CLAUSE_PUNCT_RE.finditer(window):
        end = m.end()
        while end < len(window) and window[end] in '"»)]':
            end += 1
        if end <= limit and _has_speakable_chars(text[:end]):
            best = end
    if best is not None and best >= min_pos:
        return best
    return None


def _take_head_tail(text: str, limit: int, min_punct_pos: int = 15) -> tuple[str, str]:
    """Отделяет префикс длиной <= limit по знаку препинания или границе слова."""
    text = text.strip()
    if len(text) <= limit:
        return text, ""

    punct_pos = _find_clause_split(text, limit, min_pos=min_punct_pos)
    if punct_pos is not None:
        return text[:punct_pos].strip(), text[punct_pos:].strip()

    space_pos = text.rfind(" ", 0, limit + 1)
    if space_pos > 0 and _has_speakable_chars(text[:space_pos]):
        return text[:space_pos].strip(), text[space_pos:].strip()

    return text[:limit].strip(), text[limit:].strip()


def _split_long_piece(text: str, limit: int = NEXT_CHUNK_LIMIT) -> list[str]:
    """Разрезает слишком длинный фрагмент по запятым/двоеточиям/тире или по пробелам."""
    res: list[str] = []
    rem = text.strip()
    min_punct = max(20, limit // 4)
    while len(rem) > limit:
        head, tail = _take_head_tail(rem, limit, min_punct_pos=min_punct)
        if head and _has_speakable_chars(head):
            res.append(head)
        if not tail or len(tail) == len(rem):
            break
        rem = tail
    if rem and _has_speakable_chars(rem):
        res.append(rem)
    return res


def _split_text(text: str) -> list[str]:
    """
    Иерархическое разбиение текста для потокового TTS:
    - Учитывает абзацы и предложения (. ! ? ; …), защищая числа (3.14) и сокращения (т.д., т.п., Mr., Dr.).
    - Если весь текст < 200 символов и состоит из 1 предложения — не режется, идёт целым чанком.
    - Для длинных текстов (200+ символов) 1-й чанк до ~115 символов по естественной границе для быстрого TTFA.
    - Последующие чанки до 200 символов, короткие соседние предложения объединяются до ~145 символов.
    - Отфильтровывает пустые фрагменты и строки только из эмодзи/пунктуации.
    """
    if not text or not _has_speakable_chars(text):
        return []

    cleaned_full = re.sub(r"\s+", " ", text).strip()
    paragraphs = [
        re.sub(r"[ \t]+", " ", p).strip()
        for p in re.split(r"\n+", text)
        if p.strip()
    ]

    para_sentences: list[list[str]] = []
    for para in paragraphs:
        protected = para.replace(_DOT_SENTINEL, ".")
        protected = re.sub(r"(?<=\d)\.(?=\d)", _DOT_SENTINEL, protected)
        protected = _ABBREV_RE.sub(
            lambda m: m.group(0).replace(".", _DOT_SENTINEL), protected
        )
        raw_sents = re.findall(r'[^.?!;…]+(?:[.?!;…]+["»)\]]*)?', protected)
        sents: list[str] = []
        for s in raw_sents:
            restored = s.replace(_DOT_SENTINEL, ".").strip()
            if restored and _has_speakable_chars(restored):
                sents.append(restored)
        if sents:
            para_sentences.append(sents)

    if not para_sentences:
        return []

    total_sentences = sum(len(ps) for ps in para_sentences)

    # Короткий текст (< 200 символов) из одного предложения идёт целиком без дробления
    if len(cleaned_full) < SHORT_PHRASE_WHOLE_LIMIT and total_sentences == 1:
        return [para_sentences[0][0]]

    chunks: list[str] = []

    # Адаптивный 1-й чанк (для длинных текстов 200+ символов — до 75 символов по естественной границе)
    first_para = para_sentences[0]
    first_limit = FIRST_CHUNK_LIMIT if len(cleaned_full) >= SHORT_PHRASE_WHOLE_LIMIT else SHORT_PHRASE_WHOLE_LIMIT
    first_head, first_tail = _take_head_tail(
        first_para[0], first_limit, min_punct_pos=15
    )
    if first_head and _has_speakable_chars(first_head):
        chunks.append(first_head)

    remaining_first_para = ([first_tail] if first_tail else []) + first_para[1:]
    grouped_paras = ([remaining_first_para] if remaining_first_para else []) + para_sentences[1:]

    for sents in grouped_paras:
        expanded: list[str] = []
        for item in sents:
            if _has_speakable_chars(item):
                expanded.extend(_split_long_piece(item, NEXT_CHUNK_LIMIT))

        buf = ""
        for piece in expanded:
            if not buf:
                buf = piece
            elif len(buf) + 1 + len(piece) <= SHORT_MERGE_LIMIT:
                buf = f"{buf} {piece}"
            else:
                chunks.append(buf)
                buf = piece
        if buf:
            chunks.append(buf)

    return [c for c in chunks if _has_speakable_chars(c)]


def _split_translated_for_fast_start(
    text: str, first_limit: int = 100, next_limit: int = 145
) -> list[str]:
    """Делит длинный перевод на короткий 1-й чанк (~80–100 симв.) и остаток по естественным границам."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= first_limit:
        return [text] if _has_speakable_chars(text) else []

    # Сначала проверяем естественные границы (. ; , :) в пределах first_limit
    punct_re = re.compile(r"(?:[.;](?!\d)|(?<!\d)[,:](?!\d))")
    window = text[: first_limit + 1]
    split_pos = None
    for m in punct_re.finditer(window):
        end = m.end()
        if end >= 25 and _has_speakable_chars(text[:end]):
            split_pos = end

    if split_pos is None:
        space_pos = text.rfind(" ", 0, first_limit + 1)
        if space_pos >= 25 and _has_speakable_chars(text[:space_pos]):
            split_pos = space_pos
        else:
            split_pos = first_limit

    head = text[:split_pos].strip()
    tail = text[split_pos:].strip()
    result = [head] if (head and _has_speakable_chars(head)) else []
    if tail and _has_speakable_chars(tail):
        result.extend(_split_long_piece(tail, limit=next_limit))
    return result


# ---------------------------------------------------------------------------
# RAM-кэш, обрезка тишины и сглаживание (Micro-Fade)
# ---------------------------------------------------------------------------

_CACHE_LOCK = threading.Lock()
_AUDIO_RAM_CACHE: dict[tuple[str, str, str, str], tuple[np.ndarray, int]] = {}
_CACHE_MAX_SIZE = 100

_TRANSLATE_CACHE: dict[str, str] = {}
_TRANSLATE_CACHE_MAX_SIZE = 200


def _trim_silence(
    data: np.ndarray, threshold_db: float = -45.0, pad_samples: int = 240
) -> np.ndarray:
    """Обрезает техническую тишину MP3 по краям чанка по порогу амплитуды."""
    if len(data) == 0:
        return data
    threshold_amp = 10.0 ** (threshold_db / 20.0)
    amp = np.abs(data) if data.ndim == 1 else np.max(np.abs(data), axis=1)

    active = np.flatnonzero(amp > threshold_amp)
    if len(active) == 0:
        return data[:0]

    start = max(0, int(active[0]) - pad_samples)
    end = min(len(data), int(active[-1]) + 1 + pad_samples)
    return np.ascontiguousarray(data[start:end], dtype=np.float32)


def _apply_micro_fade(data: np.ndarray, samplerate: int = 24000, fade_ms: float = 10.0) -> np.ndarray:
    """Сглаживает начало и конец аудио 10 мс окном Ханна (полукосинус) против щелчков."""
    n = len(data)
    if n <= 1:
        return data
    fade_samples = max(1, int(samplerate * (fade_ms / 1000.0)))
    actual_fade = min(fade_samples, n // 2)
    if actual_fade <= 0:
        return data
    out = np.array(data, dtype=np.float32, copy=True)
    t = np.linspace(0.0, np.pi, actual_fade, dtype=np.float32)
    fade_in = (0.5 * (1.0 - np.cos(t))).astype(np.float32)
    fade_out = (0.5 * (1.0 + np.cos(t))).astype(np.float32)
    if out.ndim == 1:
        out[:actual_fade] *= fade_in
        out[-actual_fade:] *= fade_out
    else:
        out[:actual_fade] *= fade_in[:, np.newaxis]
        out[-actual_fade:] *= fade_out[:, np.newaxis]
    return out


def _resample_stereo(data: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Лёгкий ресэмплинг стерео-массива NumPy (например 24000 -> 48000 Hz) без тяжёлых зависимостей."""
    if src_sr == dst_sr or len(data) <= 1 or src_sr <= 0 or dst_sr <= 0:
        return np.ascontiguousarray(data, dtype=np.float32)
    src_len = len(data)
    dst_len = max(1, int(round(src_len * (float(dst_sr) / float(src_sr)))))
    x_old = np.linspace(0.0, float(src_len - 1), num=src_len, dtype=np.float64)
    x_new = np.linspace(0.0, float(src_len - 1), num=dst_len, dtype=np.float64)
    if data.ndim == 1:
        mono = np.interp(x_new, x_old, data).astype(np.float32)
        return np.ascontiguousarray(np.column_stack((mono, mono)), dtype=np.float32)
    ch0 = np.interp(x_new, x_old, data[:, 0]).astype(np.float32)
    ch1 = np.interp(x_new, x_old, data[:, 1] if data.shape[1] > 1 else data[:, 0]).astype(np.float32)
    return np.ascontiguousarray(np.column_stack((ch0, ch1)), dtype=np.float32)


def _decode_and_process_audio(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Декодирует MP3 из памяти (с fallback на tempfile), обрезает тишину и применяет 10 мс Hann fade."""
    try:
        data, samplerate = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    except Exception:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp_path = tmp.name
        try:
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
            data, samplerate = sf.read(tmp_path, dtype="float32")
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    if data.ndim == 1:
        data = np.column_stack((data, data))
    else:
        data = np.ascontiguousarray(data, dtype=np.float32)

    sr_int = int(samplerate)
    data = _trim_silence(data, threshold_db=-45.0, pad_samples=240)
    data = _apply_micro_fade(data, samplerate=sr_int, fade_ms=10.0)
    return data, sr_int


# ---------------------------------------------------------------------------
# Постоянный переиспользуемый TCP/TLS-коннектор для aiohttp / Edge-TTS
# ---------------------------------------------------------------------------

class _ReusableTCPConnector(aiohttp.TCPConnector):
    """Сохраняет TCP/TLS keep-alive соединения между вызовами edge_tts.Communicate."""

    async def close(self):
        # edge_tts.Communicate закрывает ClientSession на каждый чанк; оставляем пул живым
        return None

    async def force_close(self):
        await super().close()


# ---------------------------------------------------------------------------
# Callback-канал аудиовывода с плавным 50 мс Hann fade-out (без резкого abort)
# ---------------------------------------------------------------------------

class _AudioChannel:
    """Постоянный OutputStream с callback-подачей тишины и 50 мс полукосинусным fade-out (Hann)."""

    def __init__(self, device: int, samplerate: int, name: str):
        self.device = device
        self.samplerate = samplerate
        self.name = name
        self._lock = threading.Lock()
        self.chunks: deque[tuple[np.ndarray, threading.Event | None]] = deque()
        self.pos = 0
        self.fade_total = max(1, int(samplerate * 0.050))  # 50 мс = 1200 сэмплов при 24 kHz
        self.active_fade_len = self.fade_total
        self.fade_remaining = 0
        self.fading_out = False
        self.fade_done_event = threading.Event()
        self.fade_done_event.set()
        self.last_active_time = time.monotonic()
        self._last_sample = np.zeros(2, dtype=np.float32)
        self._underrun_fade_len = max(1, int(samplerate * 0.008))  # 8 мс защитный fade-out при underrun
        self._closed = False

        # Pre-roll 30 мс тишины на macOS перед стартом, чтобы динамики просыпались без щелчка
        if sys.platform == "darwin":
            pre_roll = np.zeros((max(1, int(samplerate * 0.030)), 2), dtype=np.float32)
            self.chunks.append((pre_roll, None))

        t0 = time.time()
        stream_kwargs = {
            "device": device,
            "channels": 2,
            "samplerate": samplerate,
            "dtype": "float32",
            "callback": self._callback,
            "latency": "high",
        }
        if sys.platform == "darwin":
            stream_kwargs["blocksize"] = 1024

        try:
            self.stream = sd.OutputStream(**stream_kwargs)
        except Exception:
            self.stream = sd.OutputStream(
                device=device,
                channels=2,
                samplerate=samplerate,
                dtype="float32",
                callback=self._callback,
            )
        self.stream.start()
        _log(f"[AudioOut] {self.name} OutputStream (dev=#{device}, {samplerate} Hz) открыт за {time.time() - t0:.3f}с")

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status):
        outdata.fill(0.0)
        with self._lock:
            written = 0
            while written < frames and self.chunks:
                chunk_arr, done_ev = self.chunks[0]
                avail = len(chunk_arr) - self.pos
                if avail <= 0:
                    self.chunks.popleft()
                    self.pos = 0
                    if done_ev is not None:
                        done_ev.set()
                    continue

                take = min(avail, frames - written)

                if self.fading_out:
                    take = min(take, self.fade_remaining)
                    if take > 0:
                        # Плавная полукосинусная кривая Hann: 0.5 * (1 + cos(pi * t)), t ∈ [0..1]
                        done_samples = self.active_fade_len - self.fade_remaining
                        k = np.arange(done_samples + 1, done_samples + take + 1, dtype=np.float32)
                        t = k / float(self.active_fade_len)
                        ramp = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
                        outdata[written : written + take] = (
                            chunk_arr[self.pos : self.pos + take] * ramp[:, np.newaxis]
                        )
                        self._last_sample = outdata[written + take - 1].copy()
                        self.fade_remaining -= take
                        self.pos += take
                        written += take

                    if self.pos >= len(chunk_arr):
                        self.chunks.popleft()
                        self.pos = 0
                        if done_ev is not None:
                            done_ev.set()

                    if self.fade_remaining <= 0:
                        # Кривая доведена до 0.0: только теперь сбрасываем оставшиеся чанки очереди
                        self.fading_out = False
                        self.fade_remaining = 0
                        self._last_sample.fill(0.0)
                        for _, ev in self.chunks:
                            if ev is not None:
                                ev.set()
                        self.chunks.clear()
                        self.pos = 0
                        self.fade_done_event.set()
                        break
                else:
                    outdata[written : written + take] = chunk_arr[self.pos : self.pos + take]
                    self._last_sample = outdata[written + take - 1].copy()
                    self.pos += take
                    written += take
                    if self.pos >= len(chunk_arr):
                        self.chunks.popleft()
                        self.pos = 0
                        if done_ev is not None:
                            done_ev.set()

            # Защита от щелчка при underrun: если очередь опустела с ненулевым уровнем, плавно сводим в 0
            if written < frames and not self.chunks and float(np.max(np.abs(self._last_sample))) > 1e-5:
                tail_n = min(frames - written, self._underrun_fade_len)
                if tail_n > 0:
                    t = np.linspace(0.0, np.pi, tail_n, dtype=np.float32)
                    ramp = (0.5 * (1.0 + np.cos(t))).astype(np.float32)
                    outdata[written : written + tail_n] = self._last_sample * ramp[:, np.newaxis]
                self._last_sample.fill(0.0)

            if self.fading_out and not self.chunks:
                self.fading_out = False
                self.fade_remaining = 0
                self.fade_done_event.set()

            if written > 0 or self.chunks or self.fading_out:
                self.last_active_time = time.monotonic()

    def enqueue(self, audio_arr: np.ndarray, done_ev: threading.Event | None = None):
        with self._lock:
            if self._closed:
                if done_ev is not None:
                    done_ev.set()
                return
            self.chunks.append((audio_arr, done_ev))
            self.last_active_time = time.monotonic()

    def trigger_fade_out(self) -> bool:
        """Запускает 50 мс Hann fade-out; при коротком остатке в буфере затухает ровно до конца."""
        with self._lock:
            if self._closed or not self.chunks:
                self.fading_out = False
                self.fade_remaining = 0
                self.fade_done_event.set()
                return False
            if self.fading_out and self.fade_remaining > 0:
                return True
            total_avail = sum(len(arr) for arr, _ in self.chunks) - self.pos
            if total_avail <= 0:
                for _, ev in self.chunks:
                    if ev is not None:
                        ev.set()
                self.chunks.clear()
                self.pos = 0
                self.fading_out = False
                self.fade_remaining = 0
                self.fade_done_event.set()
                return False
            self.active_fade_len = min(self.fade_total, total_avail)
            self.fade_remaining = self.active_fade_len
            self.fading_out = True
            self.fade_done_event.clear()
            self.last_active_time = time.monotonic()
            return True

    def wait_fade_done(self, timeout: float = 0.10):
        self.fade_done_event.wait(timeout=timeout)

    def is_idle_for(self, now: float, idle_seconds: float) -> bool:
        with self._lock:
            if self._closed or self.chunks or self.fading_out:
                return False
            return (now - self.last_active_time) >= idle_seconds

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for _, ev in self.chunks:
                if ev is not None:
                    ev.set()
            self.chunks.clear()
            self.fade_done_event.set()
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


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
        self._state_lock = threading.Lock()
        self._devices_ready: bool = False
        self._init_event = threading.Event()
        self.hp_device: int | None = None
        self.bh_device: int | None = None
        self.blackhole_idx: int | None = None
        self.default_out: str = "default"
        self._hp_samplerate: int | None = None
        self._bh_samplerate: int | None = None
        self._device_samplerates: dict[int, int] = {}

        # UI Коллбэки
        self.on_speaking_start: Callable | None = None
        self.on_speaking_done: Callable | None = None

        self._session_id: int = 0
        self._active_tasks: list[tuple[asyncio.AbstractEventLoop, asyncio.Task]] = []
        self._active_queues: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

        self._channels_lock = threading.Lock()
        self._hp_channel: _AudioChannel | None = None
        self._bh_channel: _AudioChannel | None = None
        self._idle_timeout = 9.0

        self._persistent_loops: set[asyncio.AbstractEventLoop] = set()
        self._loop_connectors: dict[asyncio.AbstractEventLoop, _ReusableTCPConnector] = {}
        self._trans_sessions: dict[asyncio.AbstractEventLoop, aiohttp.ClientSession] = {}

        self._synth_lock = AsyncCrossThreadLock()
        self._warmup_lock = AsyncCrossThreadLock()
        self._warmup_tasks: list[tuple[asyncio.AbstractEventLoop, asyncio.Task]] = []
        self._is_speaking = False
        self._shutdown = False

        threading.Thread(target=self._init_devices_worker, daemon=True, name="EchoAudioInit").start()
        threading.Thread(target=self._idle_watchdog, daemon=True).start()

    def _init_devices_worker(self):
        """Фоновое сканирование аудиоустройств без блокировки GUI-потока при старте."""
        t0 = time.time()
        try:
            hp_idx, bh_idx = self._find_devices()
            hp_sr = self._pick_device_samplerate(hp_idx) if hp_idx is not None else None
            bh_sr = self._pick_device_samplerate(bh_idx) if bh_idx is not None else None
        except Exception as err:
            _log(f"[Startup] Ошибка фоновой инициализации аудиоустройств: {err}")
            hp_idx, bh_idx, hp_sr, bh_sr = None, None, None, None

        with self._state_lock:
            self.hp_device = hp_idx
            self.bh_device = bh_idx
            self.blackhole_idx = bh_idx
            self._hp_samplerate = hp_sr
            self._bh_samplerate = bh_sr
            self._devices_ready = True

        self._init_event.set()
        scan_ms = (time.time() - t0) * 1000.0
        cable_label = "VB-Cable" if sys.platform == "win32" else "BlackHole 2ch"
        if bh_idx is not None:
            _log(
                f"[Startup] Опрос устройств завершён за {scan_ms:.0f} мс: "
                f"{cable_label} → #{bh_idx} ({bh_sr} Hz), HP → #{hp_idx} ({hp_sr} Hz)"
            )
        else:
            _log(
                f"[Startup] Опрос устройств завершён за {scan_ms:.0f} мс: "
                f"{cable_label} не обнаружен, HP → #{hp_idx} ({hp_sr} Hz)"
            )

    def get_cached_status(self) -> dict:
        """Мгновенно возвращает кэшированный статус без опроса аудиоустройств."""
        with self._state_lock:
            ready = self._devices_ready
            bh_idx = self.blackhole_idx
        if not ready:
            return {
                "status": "initializing",
                "initializing": True,
                "blackhole_ready": False,
                "blackhole_index": None,
                "default_output": getattr(self, "default_out", "default"),
                "platform": sys.platform,
            }
        return {
            "status": "ready" if bh_idx is not None else "missing",
            "initializing": False,
            "blackhole_ready": bh_idx is not None,
            "blackhole_index": bh_idx,
            "default_output": getattr(self, "default_out", "default"),
            "platform": sys.platform,
        }

    def _pick_device_samplerate(self, dev_idx: int | None, fallback_sr: int = 24000) -> int:
        """Подбирает нативную/поддерживаемую частоту дискретизации устройства с кэшированием."""
        if dev_idx is None or dev_idx < 0:
            return 48000 if sys.platform == "darwin" else fallback_sr

        cached = self._device_samplerates.get(dev_idx)
        if cached is not None:
            return cached

        default_sr = 48000 if sys.platform == "darwin" else fallback_sr
        try:
            info = sd.query_devices(dev_idx)
            raw_sr = info.get("default_samplerate")
            if raw_sr and float(raw_sr) > 0:
                default_sr = int(round(float(raw_sr)))
        except Exception:
            pass

        candidates = (
            [48000, default_sr, 44100, fallback_sr]
            if sys.platform == "darwin"
            else [default_sr, 48000, 44100, fallback_sr]
        )
        seen: list[int] = []
        for sr in candidates:
            if sr > 0 and sr not in seen:
                seen.append(sr)

        chosen = default_sr
        for sr in seen:
            try:
                sd.check_output_settings(device=dev_idx, channels=2, samplerate=sr, dtype="float32")
                chosen = sr
                break
            except Exception:
                continue

        self._device_samplerates[dev_idx] = chosen
        return chosen

    @property
    def session_id(self) -> int:
        with self._state_lock:
            return self._session_id

    def register_persistent_loop(self, loop: asyncio.AbstractEventLoop):
        """Регистрирует постоянный event loop для переиспользования TLS/TCP пула между фразами."""
        with self._state_lock:
            self._persistent_loops.add(loop)

    def _find_devices(self):
        try:
            devices = sd.query_devices()
        except Exception as e:
            _log(f"[Engine] Ошибка опроса аудиоустройств: {e}")
            return None, None

        hostapi_names: dict[int, str] = {}
        try:
            for h_idx, h_info in enumerate(sd.query_hostapis()):
                hostapi_names[h_idx] = str(h_info.get("name", "")).lower()
        except Exception:
            pass

        def _win_hostapi_rank(hostapi_idx: int | None) -> int:
            name = hostapi_names.get(hostapi_idx if hostapi_idx is not None else -1, "")
            if "wasapi" in name:
                return 0
            if "directsound" in name:
                return 1
            if "mme" in name:
                return 2
            if "wdm-ks" in name or "wdm" in name:
                return 99
            return 10

        def _is_virtual_cable(name: str) -> bool:
            if sys.platform == "win32":
                low = name.lower()
                return "cable input" in low or "vb-audio virtual cable" in low
            return "BlackHole 2ch" in name

        hp_idx = None
        try:
            def_dev = sd.default.device
            raw_out = def_dev[1] if def_dev is not None and len(def_dev) > 1 else None
            if raw_out is not None:
                cand = int(raw_out)
                if 0 <= cand < len(devices) and devices[cand].get("max_output_channels", 0) > 0:
                    if sys.platform != "win32" or _win_hostapi_rank(devices[cand].get("hostapi")) < 99:
                        hp_idx = cand
        except Exception:
            hp_idx = None

        bh_candidates = []
        for idx, dev in enumerate(devices):
            if dev.get("max_output_channels", 0) > 0 and _is_virtual_cable(str(dev.get("name", ""))):
                bh_candidates.append((idx, dev))

        bh_idx = None
        if bh_candidates:
            if sys.platform == "win32":
                hp_hostapi = devices[hp_idx].get("hostapi") if hp_idx is not None else None
                non_wdm = [
                    (idx, dev)
                    for idx, dev in bh_candidates
                    if _win_hostapi_rank(dev.get("hostapi")) < 99
                ]
                pool = non_wdm if non_wdm else bh_candidates
                pool.sort(
                    key=lambda item: (
                        _win_hostapi_rank(item[1].get("hostapi")),
                        0 if item[1].get("hostapi") == hp_hostapi else 1,
                        item[0],
                    )
                )
                bh_idx = pool[0][0]
            else:
                bh_idx = bh_candidates[0][0]

        # Безопасный фолбэк, если sd.default.device[1] на Windows вернул None, < 0 или WDM-KS
        if hp_idx is None:
            hp_candidates = [
                (idx, dev)
                for idx, dev in enumerate(devices)
                if dev.get("max_output_channels", 0) > 0
                and idx != bh_idx
                and not _is_virtual_cable(str(dev.get("name", "")))
            ]
            if hp_candidates:
                if sys.platform == "win32":
                    hp_candidates.sort(
                        key=lambda item: (_win_hostapi_rank(item[1].get("hostapi")), item[0])
                    )
                hp_idx = hp_candidates[0][0]

        return hp_idx, bh_idx

    def _idle_watchdog(self):
        """Закрывает открытые каналы вывода только после 9 секунд тишины."""
        while not self._shutdown:
            time.sleep(1.0)
            if self._is_speaking:
                continue
            now = time.monotonic()
            with self._channels_lock:
                for attr in ("_hp_channel", "_bh_channel"):
                    ch = getattr(self, attr)
                    if ch is not None and ch.is_idle_for(now, self._idle_timeout):
                        _log(f"[AudioOut] Закрытие {ch.name} по простою ({self._idle_timeout:.0f}с тишины)")
                        ch.close()
                        setattr(self, attr, None)

    def _ensure_channels(self, src_samplerate: int):
        """Открывает или обновляет постоянные каналы HP и виртуального кабеля в рабочем потоке."""
        if not self._devices_ready:
            self._init_event.wait(timeout=5.0)

        try:
            raw_cur = sd.default.device[1]
            if raw_cur is None or int(raw_cur) < 0:
                current_hp = self.hp_device
            else:
                current_hp = int(raw_cur)
        except Exception:
            current_hp = self.hp_device

        hp_target_sr = (
            self._pick_device_samplerate(current_hp, fallback_sr=src_samplerate)
            if current_hp is not None and current_hp >= 0
            else src_samplerate
        )
        bh_target_sr = (
            self._bh_samplerate
            if self._bh_samplerate is not None
            else (
                self._pick_device_samplerate(self.bh_device, fallback_sr=src_samplerate)
                if self.bh_device is not None and self.bh_device >= 0
                else src_samplerate
            )
        )

        with self._channels_lock:
            if current_hp is not None and current_hp >= 0:
                if (
                    self._hp_channel is None
                    or self._hp_channel.device != current_hp
                    or self._hp_channel.samplerate != hp_target_sr
                ):
                    if self._hp_channel is not None:
                        _log(
                            f"[AudioOut] Смена устройства/частоты HP: "
                            f"dev #{self._hp_channel.device}->{current_hp}, {self._hp_channel.samplerate}->{hp_target_sr}"
                        )
                        self._hp_channel.trigger_fade_out()
                        self._hp_channel.wait_fade_done(timeout=0.10)
                        self._hp_channel.close()
                    self.hp_device = current_hp
                    self._hp_channel = _AudioChannel(current_hp, hp_target_sr, name="HP")

            if self.bh_device is not None and self.bh_device >= 0:
                if (
                    self._bh_channel is None
                    or self._bh_channel.device != self.bh_device
                    or self._bh_channel.samplerate != bh_target_sr
                ):
                    if self._bh_channel is not None:
                        self._bh_channel.trigger_fade_out()
                        self._bh_channel.wait_fade_done(timeout=0.10)
                        self._bh_channel.close()
                    self._bh_channel = _AudioChannel(self.bh_device, bh_target_sr, name="BH")

            return self._hp_channel, self._bh_channel

    def _trigger_soft_fade_out(self):
        """Плавно глушит активный звук за 50 мс (Hann) во всех каналах без abort()."""
        triggered_channels = []
        with self._channels_lock:
            for ch in (self._hp_channel, self._bh_channel):
                if ch is not None and ch.trigger_fade_out():
                    triggered_channels.append(ch.name)
        if triggered_channels:
            _log(f"[AudioOut] Мягкий fade-out (50 мс Hann) запущен для {', '.join(triggered_channels)}")

    def _register_task(self, sid: int, loop: asyncio.AbstractEventLoop, task: asyncio.Task):
        with self._state_lock:
            if sid == self._session_id:
                self._active_tasks.append((loop, task))
                return
        try:
            if not loop.is_closed():
                task.cancel()
        except Exception:
            pass

    def _register_queue(self, sid: int, loop: asyncio.AbstractEventLoop, q: asyncio.Queue):
        with self._state_lock:
            if sid == self._session_id:
                self._active_queues.append((loop, q))

    def _cancel_session(self, speaking: bool, notify_done: bool) -> int:
        """Атомарно переключает session_id, плавно глушит звук и отменяет задачи прошлой сессии."""
        with self._state_lock:
            self._session_id += 1
            new_sid = self._session_id
            self._is_speaking = speaking
            tasks_to_cancel = list(self._active_tasks)
            self._active_tasks.clear()
            queues_to_wake = list(self._active_queues)
            self._active_queues.clear()

        self._trigger_soft_fade_out()

        for loop, task in tasks_to_cancel:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(task.cancel)
            except Exception:
                pass

        for loop, q in queues_to_wake:
            try:
                if not loop.is_closed():
                    def _wake_q(target_q=q):
                        try:
                            target_q.put_nowait(None)
                        except asyncio.QueueFull:
                            pass
                    loop.call_soon_threadsafe(_wake_q)
            except Exception:
                pass

        if notify_done and self.on_speaking_done:
            try:
                self.on_speaking_done()
            except Exception:
                pass

        return new_sid

    def begin_session(self) -> int:
        """Прерывает прошлую сессию и открывает новую до запуска рабочего потока."""
        return self._cancel_session(speaking=True, notify_done=False)

    def stop(self, notify_ui: bool = True):
        """Мягкая остановка воспроизведения (20 мс fade-out) и отмена фоновых загрузок."""
        self._cancel_session(speaking=False, notify_done=notify_ui)

    def shutdown(self):
        """Быстрое завершение работы движка и отмена фоновых прогревов без блокировки выхода."""
        self._shutdown = True
        with self._state_lock:
            warmup_tasks = list(self._warmup_tasks)
            self._warmup_tasks.clear()
        for loop, task in warmup_tasks:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(task.cancel)
            except Exception:
                pass
        self._cancel_session(speaking=False, notify_done=False)

    async def synthesize_and_play(
        self,
        text,
        voice="en-US-AndrewMultilingualNeural",
        rate=0,
        pitch=0,
        hp_vol=1.0,
        bh_vol=1.0,
        translate=False,
        session_id: int | None = None,
    ):
        if not text or not str(text).strip():
            return

        target_text = _normalize(str(text).strip())
        chunks = _split_text(target_text)
        if not chunks:
            if session_id is not None:
                with self._state_lock:
                    if session_id == self._session_id:
                        self._is_speaking = False
                        should_notify = True
                    else:
                        should_notify = False
                if should_notify and self.on_speaking_done:
                    try:
                        self.on_speaking_done()
                    except Exception:
                        pass
            return

        my_session_id = session_id if session_id is not None else self.begin_session()
        if my_session_id != self.session_id:
            return

        async with self._synth_lock:
            if my_session_id != self.session_id:
                return

            with self._state_lock:
                self._is_speaking = True

            t_start = time.time()
            target_voice = voice if voice else "en-US-AndrewMultilingualNeural"

            # Форматирование скорости и тона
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

            hp_vol_f = float(hp_vol) / 100.0 if float(hp_vol) > 1.0 else float(hp_vol)
            bh_vol_f = float(bh_vol) / 100.0 if float(bh_vol) > 1.0 else float(bh_vol)

            _log(
                f"[Engine] Сессия #{my_session_id}: потоковый синтез {len(chunks)} чанков "
                f"({target_voice}, rate={rate_str}, pitch={pitch_str}, translate={translate})..."
            )

            loop = asyncio.get_running_loop()
            is_persistent_loop = loop in self._persistent_loops

            async def _create_tts_connector() -> _ReusableTCPConnector:
                return _ReusableTCPConnector(
                    family=socket.AF_INET, limit=4, keepalive_timeout=12, ttl_dns_cache=300
                )

            if is_persistent_loop:
                connector = self._loop_connectors.get(loop)
                if connector is None or connector.closed:
                    connector = await _create_tts_connector()
                    self._loop_connectors[loop] = connector
            else:
                connector = await _create_tts_connector()

            async def _reset_connector():
                nonlocal connector
                old = connector
                connector = await _create_tts_connector()
                if is_persistent_loop:
                    self._loop_connectors[loop] = connector
                if old is not None:
                    try:
                        await old.force_close()
                    except Exception:
                        pass

            queue: asyncio.Queue = asyncio.Queue(maxsize=4)
            self._register_queue(my_session_id, loop, queue)
            net_sem = asyncio.Semaphore(1)
            net_spacing_lock = asyncio.Lock()
            last_net_ts = 0.0
            inflight_synth: dict[tuple[str, str, str, str], asyncio.Future] = {}
            inflight_trans: dict[str, asyncio.Future] = {}

            trans_session: aiohttp.ClientSession | None = None
            if translate:
                trans_ssl_ctx = _create_ssl_context()
                if is_persistent_loop:
                    trans_session = self._trans_sessions.get(loop)
                    if trans_session is None or trans_session.closed:
                        trans_conn = aiohttp.TCPConnector(
                            family=socket.AF_INET,
                            limit=4,
                            keepalive_timeout=12,
                            ttl_dns_cache=300,
                            ssl=trans_ssl_ctx,
                        )
                        trans_session = aiohttp.ClientSession(
                            connector=trans_conn,
                            timeout=aiohttp.ClientTimeout(total=3.0),
                        )
                        self._trans_sessions[loop] = trans_session
                else:
                    trans_conn = aiohttp.TCPConnector(
                        family=socket.AF_INET,
                        limit=4,
                        keepalive_timeout=12,
                        ttl_dns_cache=300,
                        ssl=trans_ssl_ctx,
                    )
                    trans_session = aiohttp.ClientSession(
                        connector=trans_conn,
                        timeout=aiohttp.ClientTimeout(total=3.0),
                    )

            async def _translate_chunk(src: str, idx: int) -> str:
                # 0 мс пропуск, если в тексте нет кириллицы
                if not _CYRILLIC_RE.search(src):
                    return src

                with _CACHE_LOCK:
                    cached_tr = _TRANSLATE_CACHE.get(src)
                if cached_tr is not None and not _CYRILLIC_RE.search(cached_tr):
                    return cached_tr

                tr_fut = inflight_trans.get(src)
                if tr_fut is not None:
                    try:
                        return await tr_fut
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        return src

                tr_fut = loop.create_future()
                inflight_trans[src] = tr_fut
                tr_t0 = time.perf_counter()

                try:
                    candidate = ""
                    method = "gtx"
                    params = {"client": "gtx", "sl": "ru", "tl": "en", "dt": "t", "q": src}

                    for tr_attempt in range(2):
                        if self.session_id != my_session_id:
                            raise asyncio.CancelledError()
                        try:
                            async with trans_session.get(
                                "https://translate.googleapis.com/translate_a/single",
                                params=params,
                            ) as resp:
                                if resp.status == 200:
                                    data = await resp.json(content_type=None)
                                    if data and data[0]:
                                        joined = "".join(
                                            seg[0] for seg in data[0] if seg and seg[0]
                                        ).strip()
                                        if joined and not _CYRILLIC_RE.search(joined):
                                            candidate = joined
                                            break
                                        if joined:
                                            _log(
                                                f"[Translate] Чанк {idx+1}/{len(chunks)} вернул кириллицу "
                                                f"(попытка {tr_attempt+1}/2): «{joined[:45]}»"
                                            )
                                else:
                                    _log(
                                        f"[Translate] gtx HTTP {resp.status} для чанка {idx+1} "
                                        f"(попытка {tr_attempt+1}/2)"
                                    )
                        except asyncio.CancelledError:
                            raise
                        except Exception as err:
                            _log(
                                f"[Translate] gtx ошибка чанка {idx+1} (попытка {tr_attempt+1}/2): "
                                f"{type(err).__name__}: {err}"
                            )
                        if tr_attempt == 0:
                            await asyncio.sleep(0.25)

                    # Единственный резервный фолбэк при сбое gtx (например, HTTP 429)
                    if not candidate and self.session_id == my_session_id:
                        method = "GoogleTranslator"
                        def _fallback_gt(txt: str) -> str:
                            try:
                                res = GoogleTranslator(source="ru", target="en").translate(txt)
                                return res.strip() if res and res.strip() else ""
                            except Exception:
                                return ""

                        fb = await asyncio.wait_for(
                            loop.run_in_executor(None, _fallback_gt, src),
                            timeout=3.0,
                        )
                        if fb and not _CYRILLIC_RE.search(fb):
                            candidate = fb

                    tr_ms = (time.perf_counter() - tr_t0) * 1000.0
                    if candidate and not _CYRILLIC_RE.search(candidate):
                        with _CACHE_LOCK:
                            if len(_TRANSLATE_CACHE) >= _TRANSLATE_CACHE_MAX_SIZE:
                                _TRANSLATE_CACHE.pop(next(iter(_TRANSLATE_CACHE)))
                            _TRANSLATE_CACHE[src] = candidate
                        _log(
                            f"[Translate] Чанк {idx+1}/{len(chunks)} ({method}) за {tr_ms:.0f} мс: "
                            f"«{src[:35]}» → «{candidate[:60]}»"
                        )
                        res_text = candidate
                    else:
                        _log(
                            f"[Translate] Сбой перевода без кириллицы для чанка {idx+1} за {tr_ms:.0f} мс "
                            f"(в кэш не сохранено)"
                        )
                        res_text = src

                    if not tr_fut.done():
                        tr_fut.set_result(res_text)
                    return res_text
                except asyncio.CancelledError:
                    if not tr_fut.done():
                        tr_fut.cancel()
                    raise
                except Exception as err:
                    _log(f"[Translate] Ошибка чанка {idx+1}: {type(err).__name__}: {err}")
                    if not tr_fut.done():
                        tr_fut.set_result(src)
                    return src
                finally:
                    inflight_trans.pop(src, None)

            bg_pretranslate_started = False

            def _start_bg_pretranslate():
                nonlocal bg_pretranslate_started
                if not translate or bg_pretranslate_started or len(chunks) <= 1:
                    return
                bg_pretranslate_started = True
                tr_sem = asyncio.Semaphore(3)

                async def _bg_job():
                    async def _pre_one(j: int, raw: str):
                        if self.session_id != my_session_id or not _CYRILLIC_RE.search(raw):
                            return
                        async with tr_sem:
                            if self.session_id != my_session_id:
                                return
                            try:
                                await _translate_chunk(raw, j)
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                pass

                    sub_tasks = [
                        asyncio.create_task(_pre_one(j, chunks[j]))
                        for j in range(1, len(chunks))
                    ]
                    for st in sub_tasks:
                        self._register_task(my_session_id, loop, st)
                    await asyncio.gather(*sub_tasks, return_exceptions=True)

                bg_task = asyncio.create_task(_bg_job())
                self._register_task(my_session_id, loop, bg_task)

            async def _prepare_chunk(idx: int, raw_chunk: str):
                nonlocal last_net_ts
                if self.session_id != my_session_id:
                    return None

                synth_text = await _translate_chunk(raw_chunk, idx) if translate else raw_chunk
                if not synth_text or not _has_speakable_chars(synth_text):
                    return None
                if self.session_id != my_session_id:
                    return None

                # Сразу после перевода 1-го чанка запускаем фоновый предперевод chunks[1:]
                if idx == 0 and translate:
                    _start_bg_pretranslate()

                cache_key = (synth_text, target_voice, rate_str, pitch_str)
                with _CACHE_LOCK:
                    cached = _AUDIO_RAM_CACHE.get(cache_key)
                if cached is not None:
                    cached_data, cached_sr = cached
                    _log(f"[Prefetch] Чанк {idx+1}/{len(chunks)} из RAM-кэша (0 мс): «{synth_text[:45]}»")
                    return (cached_data.copy(), cached_sr, synth_text)

                existing_fut = inflight_synth.get(cache_key)
                if existing_fut is not None:
                    _log(f"[Prefetch] Чанк {idx+1}/{len(chunks)} ждёт дубль в полёте: «{synth_text[:45]}»")
                    res = await existing_fut
                    if res is None:
                        return None
                    return (res[0].copy(), res[1], res[2])

                fut = loop.create_future()
                inflight_synth[cache_key] = fut

                retry_delays = (0.4, 1.0)
                first_byte_timeout = (
                    max(10.0, len(synth_text) * 0.08)
                    if idx == 0
                    else max(12.0, len(synth_text) * 0.08)
                )
                stream_total_timeout = max(first_byte_timeout + 8.0, 22.0)
                label_short = synth_text[:45]

                try:
                    async with net_sem:
                        for attempt in range(3):
                            if self.session_id != my_session_id:
                                if not fut.done():
                                    fut.set_result(None)
                                return None

                            if idx > 0 or attempt > 0:
                                async with net_spacing_lock:
                                    now = time.monotonic()
                                    wait_s = 0.18 - (now - last_net_ts)
                                    if wait_s > 0:
                                        await asyncio.sleep(wait_s)
                                    last_net_ts = time.monotonic()
                            else:
                                async with net_spacing_lock:
                                    last_net_ts = time.monotonic()

                            p_start = time.time()

                            async def _single_stream(
                                used_conn: aiohttp.BaseConnector,
                                first_ev: asyncio.Event | None = None,
                            ) -> bytes:
                                communicate = edge_tts.Communicate(
                                    synth_text,
                                    target_voice,
                                    rate=rate_str,
                                    pitch=pitch_str,
                                    connector=used_conn,
                                    connect_timeout=5,
                                    receive_timeout=12,
                                )
                                buf = bytearray()
                                stream_it = communicate.stream().__aiter__()
                                deadline_first = time.monotonic() + first_byte_timeout
                                deadline_total = time.monotonic() + stream_total_timeout
                                try:
                                    while True:
                                        if self.session_id != my_session_id:
                                            raise asyncio.CancelledError()
                                        now_m = time.monotonic()
                                        rem = (deadline_total - now_m) if buf else (deadline_first - now_m)
                                        if rem <= 0:
                                            raise TimeoutError()
                                        try:
                                            msg = await asyncio.wait_for(
                                                stream_it.__anext__(), timeout=rem
                                            )
                                        except StopAsyncIteration:
                                            break
                                        if msg.get("type") == "audio" and msg["data"]:
                                            if not buf and first_ev is not None:
                                                first_ev.set()
                                            buf.extend(msg["data"])
                                finally:
                                    try:
                                        await stream_it.aclose()
                                    except Exception:
                                        pass
                                return bytes(buf)

                            async def _hedged_first_chunk() -> bytes:
                                p_first_ev = asyncio.Event()
                                p_task = asyncio.create_task(_single_stream(connector, p_first_ev))
                                p_ev_task = asyncio.create_task(p_first_ev.wait())
                                h_task = None
                                h_ev_task = None
                                hedge_conn = None
                                hedge_won = False

                                try:
                                    # Ждём до 2.5с первых аудио-байтов от основного запроса
                                    done, _ = await asyncio.wait(
                                        {p_ev_task, p_task},
                                        timeout=2.5,
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )

                                    if p_ev_task in done or (
                                        p_task in done and not p_task.cancelled() and p_task.exception() is None
                                    ):
                                        return await p_task

                                    if p_task in done:
                                        # Основной запрос упал раньше 2.5с — пробуем свежий коннектор немедленно
                                        exc = p_task.exception()
                                        raise exc if exc else TimeoutError()

                                    # Через 2.5с нет первого аудио-байта -> параллельный Hedged Request на свежем коннекторе
                                    _log(
                                        f"[Hedge] Чанк 1/{len(chunks)}: через 2.5с нет аудио — "
                                        f"запуск страховки на свежем коннекторе (force_close=True)"
                                    )
                                    hedge_conn = aiohttp.TCPConnector(
                                        family=socket.AF_INET, force_close=True
                                    )
                                    h_first_ev = asyncio.Event()
                                    h_task = asyncio.create_task(_single_stream(hedge_conn, h_first_ev))
                                    h_ev_task = asyncio.create_task(h_first_ev.wait())

                                    watch: set[asyncio.Task] = {p_ev_task, h_ev_task, p_task, h_task}
                                    while watch:
                                        done, _ = await asyncio.wait(
                                            watch, return_when=asyncio.FIRST_COMPLETED
                                        )
                                        # Проверяем, кто первым получил аудио-байт или завершился успешно
                                        p_ok = p_ev_task in done or (
                                            p_task in done and not p_task.cancelled() and p_task.exception() is None
                                        )
                                        h_ok = h_ev_task in done or (
                                            h_task in done and not h_task.cancelled() and h_task.exception() is None
                                        )

                                        if p_ok:
                                            _log(f"[Hedge] Победил основной запрос за {time.time() - p_start:.2f}с")
                                            for t_lose in (h_task, h_ev_task):
                                                if t_lose is not None and not t_lose.done():
                                                    t_lose.cancel()
                                            return await p_task

                                        if h_ok:
                                            hedge_won = True
                                            _log(f"[Hedge] Победила страховка за {time.time() - p_start:.2f}с")
                                            for t_lose in (p_task, p_ev_task):
                                                if not t_lose.done():
                                                    t_lose.cancel()
                                            return await h_task

                                        # Если один из запросов завершился с ошибкой — ждём оставшийся
                                        for t_done in done:
                                            watch.discard(t_done)
                                            if t_done is p_task:
                                                watch.discard(p_ev_task)
                                            elif t_done is h_task:
                                                watch.discard(h_ev_task)

                                        if p_task not in watch and h_task not in watch:
                                            err_h = h_task.exception() if not h_task.cancelled() else None
                                            err_p = p_task.exception() if not p_task.cancelled() else None
                                            raise (err_h or err_p or TimeoutError())

                                    raise TimeoutError()
                                finally:
                                    for t_rem in (p_ev_task, h_ev_task, p_task, h_task):
                                        if t_rem is not None and not t_rem.done():
                                            t_rem.cancel()
                                    pending_cleanup = [
                                        t for t in (p_ev_task, h_ev_task, p_task, h_task) if t is not None
                                    ]
                                    if pending_cleanup:
                                        await asyncio.gather(*pending_cleanup, return_exceptions=True)
                                    if hedge_conn is not None and not hedge_conn.closed:
                                        try:
                                            await hedge_conn.close()
                                        except Exception:
                                            pass
                                    if hedge_won:
                                        await _reset_connector()

                            try:
                                if idx == 0:
                                    raw_bytes = await _hedged_first_chunk()
                                else:
                                    raw_bytes = await _single_stream(connector)

                                if not raw_bytes:
                                    raise ValueError("NoAudioReceived: empty MP3 stream")

                                t_dec = time.time()
                                data, samplerate = await loop.run_in_executor(
                                    None, _decode_and_process_audio, raw_bytes
                                )
                                dec_dur = time.time() - t_dec
                                if len(data) == 0:
                                    if not fut.done():
                                        fut.set_result(None)
                                    return None

                                with _CACHE_LOCK:
                                    if len(_AUDIO_RAM_CACHE) >= _CACHE_MAX_SIZE:
                                        _AUDIO_RAM_CACHE.pop(next(iter(_AUDIO_RAM_CACHE)))
                                    _AUDIO_RAM_CACHE[cache_key] = (data.copy(), samplerate)

                                p_dur = time.time() - p_start
                                _log(
                                    f"[Prefetch] Чанк {idx+1}/{len(chunks)} готов за {p_dur:.2f}с "
                                    f"(decode={dec_dur:.3f}с, {len(synth_text)} симв.): «{label_short}»"
                                )
                                res_tuple = (data, samplerate, synth_text)
                                if not fut.done():
                                    fut.set_result((data.copy(), samplerate, synth_text))
                                return res_tuple
                            except asyncio.CancelledError:
                                raise
                            except Exception as err:
                                err_desc = f"{type(err).__name__}: {err}" if str(err) else type(err).__name__
                                elapsed_try = time.time() - p_start
                                # Немедленно сбрасываем/пересоздаём коннектор при любом сбое или таймауте
                                await _reset_connector()
                                if attempt < len(retry_delays):
                                    delay = retry_delays[attempt]
                                    _log(
                                        f"[Prefetch] Повтор #{attempt+2} для чанка {idx+1} "
                                        f"после {elapsed_try:.2f}с через {delay}с ({err_desc})"
                                    )
                                    await asyncio.sleep(delay)
                                else:
                                    _log(f"[Prefetch] Сбой чанка {idx+1} после 3 попыток ({err_desc})")
                                    if not fut.done():
                                        fut.set_result(None)
                                    return None
                except asyncio.CancelledError:
                    if not fut.done():
                        fut.cancel()
                    raise
                except Exception as err:
                    _log(f"[Prefetch] Неожиданная ошибка чанка {idx+1}: {err}")
                    if not fut.done():
                        fut.set_result(None)
                    return None
                finally:
                    inflight_synth.pop(cache_key, None)

            # ── TTFA-first + Ordered Prefetch Pipeline ──────────────────────
            async def producer():
                in_flight: deque[asyncio.Task] = deque()
                next_idx = 0
                prefetch_window = 2
                try:
                    # 0. Если translate=True и 1-й чанк > 140 симв., заранее переводим и делим длинный перевод
                    if (
                        self.session_id == my_session_id
                        and translate
                        and len(chunks) > 0
                        and len(chunks[0]) > 140
                    ):
                        en_first = await _translate_chunk(chunks[0], 0)
                        if self.session_id != my_session_id:
                            return
                        if en_first and not _CYRILLIC_RE.search(en_first) and len(en_first) > 105:
                            en_parts = _split_translated_for_fast_start(
                                en_first, first_limit=100, next_limit=145
                            )
                            if len(en_parts) > 1:
                                chunks[0:1] = en_parts
                                _log(
                                    f"[Translate] Длинный перевод ({len(en_first)} симв.) разбит для быстрого старта: "
                                    f"1-й чанк {len(en_parts[0])} симв., всего {len(chunks)} ч."
                                )

                    # 1. Гарантированный старт с 1-го чанка (запрет тихого пропуска начала фразы)
                    if self.session_id == my_session_id and len(chunks) > 0:
                        first_task = asyncio.create_task(_prepare_chunk(0, chunks[0]))
                        self._register_task(my_session_id, loop, first_task)
                        in_flight.append(first_task)
                        next_idx = 1

                        head_task = in_flight.popleft()
                        first_res = await head_task
                        if self.session_id != my_session_id:
                            return
                        if first_res is None:
                            _log("[Prefetch] Прерывание сессии: не удалось синтезировать 1-й чанк после 3 попыток")
                            return
                        await queue.put(first_res)

                    # 2. Фоновая предзагрузка следующих чанков
                    while self.session_id == my_session_id and (
                        next_idx < len(chunks) or in_flight
                    ):
                        while (
                            next_idx < len(chunks)
                            and len(in_flight) < prefetch_window
                            and self.session_id == my_session_id
                        ):
                            t = asyncio.create_task(_prepare_chunk(next_idx, chunks[next_idx]))
                            self._register_task(my_session_id, loop, t)
                            in_flight.append(t)
                            next_idx += 1

                        if not in_flight:
                            break

                        head_task = in_flight.popleft()
                        res = await head_task

                        if self.session_id != my_session_id:
                            break
                        if res is not None:
                            await queue.put(res)
                except asyncio.CancelledError:
                    pass
                finally:
                    for t in in_flight:
                        if not t.done():
                            t.cancel()
                    while True:
                        try:
                            queue.put_nowait(None)
                            break
                        except asyncio.QueueFull:
                            if self.session_id != my_session_id:
                                try:
                                    queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                            else:
                                await asyncio.sleep(0.05)

            # ── Consumer (постоянный callback-вывод, 200 мс тишина в конце, без abort) ──
            async def consumer():
                first_sound = True
                chunks_enqueued = 0
                last_sr = 24000
                pending_events: list[threading.Event] = []

                try:
                    while self.session_id == my_session_id:
                        item = await queue.get()
                        if item is None or self.session_id != my_session_id:
                            break

                        data, samplerate, chunk_text = item
                        last_sr = samplerate

                        # Дожидаемся завершения 50 мс Hann fade-out прошлой сессии, если он идёт прямо сейчас
                        with self._channels_lock:
                            chs_wait = [c for c in (self._hp_channel, self._bh_channel) if c is not None]
                        for ch in chs_wait:
                            ch.wait_fade_done(timeout=0.10)

                        if self.session_id != my_session_id:
                            break

                        hp_ch, bh_ch = self._ensure_channels(samplerate)

                        resampled_cache: dict[int, np.ndarray] = {}

                        def _for_channel(target_sr: int) -> np.ndarray:
                            if target_sr not in resampled_cache:
                                resampled_cache[target_sr] = _resample_stereo(
                                    data, samplerate, target_sr
                                )
                            return resampled_cache[target_sr]

                        if first_sound:
                            first_sound = False
                            _log(f"[Consumer] ▶ TTFA (первый звук): {time.time() - t_start:.2f} сек.")
                            if self.on_speaking_start:
                                try:
                                    self.on_speaking_start()
                                except Exception:
                                    pass

                        if hp_ch is not None:
                            hp_arr = _for_channel(hp_ch.samplerate)
                            d_hp = (
                                np.ascontiguousarray(hp_arr * hp_vol_f, dtype=np.float32)
                                if hp_vol_f > 0
                                else np.zeros_like(hp_arr)
                            )
                            ev_hp = threading.Event()
                            hp_ch.enqueue(d_hp, ev_hp)
                            pending_events.append(ev_hp)

                        if bh_ch is not None:
                            bh_arr = _for_channel(bh_ch.samplerate)
                            d_bh = (
                                np.ascontiguousarray(bh_arr * bh_vol_f, dtype=np.float32)
                                if bh_vol_f > 0
                                else np.zeros_like(bh_arr)
                            )
                            ev_bh = threading.Event()
                            bh_ch.enqueue(d_bh, ev_bh)
                            pending_events.append(ev_bh)

                        chunks_enqueued += 1

                    # В конце обычной фразы дописываем 200 мс тишины (нулей) для полного сброса буфера вывода
                    if chunks_enqueued > 0 and self.session_id == my_session_id:
                        with self._channels_lock:
                            hp_ch = self._hp_channel
                            bh_ch = self._bh_channel
                        if hp_ch is not None:
                            ev_t_hp = threading.Event()
                            hp_tail = np.zeros((int(hp_ch.samplerate * 0.20), 2), dtype=np.float32)
                            hp_ch.enqueue(hp_tail, ev_t_hp)
                            pending_events.append(ev_t_hp)
                        if bh_ch is not None:
                            ev_t_bh = threading.Event()
                            bh_tail = np.zeros((int(bh_ch.samplerate * 0.20), 2), dtype=np.float32)
                            bh_ch.enqueue(bh_tail, ev_t_bh)
                            pending_events.append(ev_t_bh)

                    # Ждём пока аппаратные callback'и доиграют последний чанк + 200 мс тишины
                    for ev in pending_events:
                        while not ev.is_set() and self.session_id == my_session_id:
                            await asyncio.sleep(0.02)
                except asyncio.CancelledError:
                    pass

            prod_task = asyncio.create_task(producer())
            cons_task = asyncio.create_task(consumer())
            self._register_task(my_session_id, loop, prod_task)
            self._register_task(my_session_id, loop, cons_task)

            try:
                await asyncio.gather(prod_task, cons_task, return_exceptions=True)
            finally:
                if not is_persistent_loop:
                    try:
                        await connector.force_close()
                    except Exception:
                        pass
                    if trans_session is not None and not trans_session.closed:
                        try:
                            await trans_session.close()
                        except Exception:
                            pass

                with self._state_lock:
                    is_current = my_session_id == self._session_id
                    if is_current:
                        self._is_speaking = False
                        self._active_tasks.clear()
                        self._active_queues.clear()

                if is_current and self.on_speaking_done:
                    try:
                        self.on_speaking_done()
                    except Exception:
                        pass

                status_tag = "✓ Завершено" if is_current else "⏹ Прервано (Barge-in / Stop)"
                label = target_text[:40] + ("…" if len(target_text) > 40 else "")
                _log(
                    f"[Engine] {status_tag} #{my_session_id}: «{label}» ({time.time() - t_start:.2f} сек)"
                )

    async def warmup_phrases(
        self,
        phrases: list[str],
        voice: str = "en-US-AndrewMultilingualNeural",
        rate: str = "+0%",
        pitch: str = "+0Hz",
        initial_delay: float = 3.0,
    ):
        """Безопасный последовательный фоновый прогрев коротких фраз саундборда в RAM-кэш."""
        if self._shutdown or not phrases:
            return

        loop = asyncio.get_running_loop()
        current_task = asyncio.current_task()
        if current_task is not None:
            with self._state_lock:
                self._warmup_tasks.append((loop, current_task))

        try:
            if initial_delay and initial_delay > 0:
                await asyncio.sleep(initial_delay)
            if self._shutdown:
                return

            target_voice = voice if voice else "en-US-AndrewMultilingualNeural"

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

            chunks_to_warm: list[str] = []
            seen_chunks: set[str] = set()
            eligible_phrases = 0
            for raw in phrases:
                if eligible_phrases >= 12:
                    break
                if not raw:
                    continue
                raw_s = str(raw).strip()
                if not raw_s or len(raw_s) >= 160:
                    continue
                norm = _normalize(raw_s)
                if not norm or len(norm) >= 160 or not _has_speakable_chars(norm):
                    continue
                eligible_phrases += 1
                for ch in _split_text(norm):
                    if ch and _has_speakable_chars(ch) and ch not in seen_chunks:
                        seen_chunks.add(ch)
                        chunks_to_warm.append(ch)

            if not chunks_to_warm:
                return

            _log(
                f"[Warmup] Старт фонового прогрева: {eligible_phrases} фраз "
                f"({len(chunks_to_warm)} чанков, {target_voice}, rate={rate_str}, pitch={pitch_str})"
            )

            async with self._warmup_lock:
                made_net_request = False
                for idx, synth_text in enumerate(chunks_to_warm):
                    while not self._shutdown:
                        cache_key = (synth_text, target_voice, rate_str, pitch_str)
                        with _CACHE_LOCK:
                            already_cached = cache_key in _AUDIO_RAM_CACHE
                        if already_cached:
                            break

                        if made_net_request:
                            await asyncio.sleep(1.2)
                            if self._shutdown:
                                return

                        # Не конкурируем с живой речью пользователя и не захватываем _synth_lock
                        while self._is_speaking and not self._shutdown:
                            await asyncio.sleep(0.25)
                        if self._shutdown:
                            return

                        with _CACHE_LOCK:
                            already_cached = cache_key in _AUDIO_RAM_CACHE
                        if already_cached:
                            break

                        made_net_request = True
                        t_warm = time.time()
                        label_short = synth_text[:45]
                        interrupted_by_speech = False
                        warmup_conn = aiohttp.TCPConnector(family=socket.AF_INET, limit=1, force_close=True)
                        try:
                            communicate = edge_tts.Communicate(
                                synth_text,
                                target_voice,
                                rate=rate_str,
                                pitch=pitch_str,
                                connector=warmup_conn,
                                connect_timeout=5,
                                receive_timeout=12,
                            )
                            buf = bytearray()
                            stream_it = communicate.stream().__aiter__()
                            deadline_first = time.monotonic() + 10.0
                            deadline_total = time.monotonic() + 18.0
                            try:
                                while not self._shutdown:
                                    if self._is_speaking:
                                        # Пользователь начал говорить во время фонового стрима — тихо уступаем
                                        interrupted_by_speech = True
                                        buf.clear()
                                        break
                                    now_m = time.monotonic()
                                    rem = (deadline_total - now_m) if buf else (deadline_first - now_m)
                                    if rem <= 0:
                                        raise TimeoutError("Warmup stream timeout")
                                    try:
                                        msg = await asyncio.wait_for(stream_it.__anext__(), timeout=rem)
                                    except StopAsyncIteration:
                                        break
                                    if msg.get("type") == "audio" and msg["data"]:
                                        buf.extend(msg["data"])
                            finally:
                                try:
                                    await stream_it.aclose()
                                except Exception:
                                    pass

                            if self._shutdown:
                                return
                            if interrupted_by_speech or self._is_speaking:
                                continue
                            if not buf:
                                break

                            data, samplerate = await loop.run_in_executor(
                                None, _decode_and_process_audio, bytes(buf)
                            )
                            if len(data) == 0:
                                break

                            with _CACHE_LOCK:
                                if len(_AUDIO_RAM_CACHE) >= _CACHE_MAX_SIZE:
                                    _AUDIO_RAM_CACHE.pop(next(iter(_AUDIO_RAM_CACHE)))
                                _AUDIO_RAM_CACHE[cache_key] = (data.copy(), samplerate)

                            _log(
                                f"[Warmup] Чанк {idx+1}/{len(chunks_to_warm)} прогрет в RAM-кэш за "
                                f"{time.time() - t_warm:.2f}с ({len(synth_text)} симв.): «{label_short}»"
                            )
                            break
                        except asyncio.CancelledError:
                            raise
                        except Exception as err:
                            _log(f"[Warmup] Тихий пропуск чанка «{label_short}»: {type(err).__name__}: {err}")
                            break
                        finally:
                            if not warmup_conn.closed:
                                try:
                                    await warmup_conn.close()
                                except Exception:
                                    pass
        except asyncio.CancelledError:
            pass
        finally:
            if current_task is not None:
                with self._state_lock:
                    self._warmup_tasks = [
                        (lp, tk) for (lp, tk) in self._warmup_tasks if tk is not current_task
                    ]
