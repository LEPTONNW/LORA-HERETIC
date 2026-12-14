# SPDX-License-Identifier: AGPL-3.0-or-later
"""Full session log with independent follow, scroll and filter state."""

import re
from time import strftime

from prompt_toolkit.utils import get_cwidth

ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))|[\x00-\x08\x0b-\x1f\x7f]")
ERROR = re.compile(r"traceback|\w*error\b|exception|failed|fatal|오류|실패", re.I)
WARN = re.compile(r"warn|memory pressure|retrying|exceeded|OOM|안전 모드|주의|초기화됩니다|휴지통|경고", re.I)
NATIVE = re.compile(r"^(?:llama_|ggml_|gguf_|common_|create_tensor|load_|print_info|alloc_|init_|graph_|sched_|cuda\d)")
FILTERS = ("전체", "주요 로그", "경고·오류")


def wrap(text, width):
    # Korean glyphs occupy two terminal columns. Never cut UTF-8 by bytes.
    start = used = 0
    for i, ch in enumerate(text):
        n = 1 if " " <= ch <= "~" else max(0, get_cwidth(ch))
        if used + n > width and i > start:
            yield text[start:i]
            start, used = i, 0
        used += n
    yield text[start:]


def clip(text, width):
    if width < 2:
        return ""
    if len(text) <= width // 2 or get_cwidth(text) <= width:
        return text
    return next(wrap(text, width - 1)) + "…"


def category(text):
    if ERROR.search(text):
        return "ERROR", "red", 2
    if WARN.search(text):
        return "WARN", "gold", 2
    if NATIVE.match(text.lstrip()):
        return "GGML", "muted", 0
    if "KL" in text:
        return "KL", "violet", 1
    if "Refusals" in text or "tok/s" in text:
        return "EVAL", "green", 1
    if "Trial" in text or "trial " in text or "batch size" in text:
        return "TRIAL", "cyan", 1
    if "GiB" in text or "VRAM" in text:
        return "MEM", "blue", 1
    if "saved" in text or "Writing " in text:
        return "SAVE", "green", 1
    if text.startswith("*") or (text and not text.startswith(" ")):
        return "INFO", "plain", 1
    return " ", "muted", 0


class Log:
    def __init__(self, report):
        self.report = report
        self.lines = []
        self.tail = ""
        self.mode = 0
        self.end = None
        self.width = self.height = 0
        self.rows = []

    def feed(self, chunk, final=False):
        data = self.tail + chunk
        self.tail = ""
        for part in data.splitlines(keepends=True):
            if part.endswith(("\r", "\n")) or final:
                self.add(part.rstrip("\r\n"))
            else:
                self.tail = part

    def add(self, text, label=None):
        text = ANSI.sub("", text).expandtabs(4)
        if label is None:
            self.report(text)
        entry = (strftime("%H:%M:%S"), text, label or category(text))
        self.lines.append(entry)
        if self.width:
            self.rows.extend(self._format(entry))

    def _format(self, entry):
        stamp, text, (tag, color, rank) = entry
        if rank < self.mode:
            return
        pad = 19 if self.width >= 70 else 9
        for i, part in enumerate(wrap(text, max(2, self.width - pad))):
            if i:
                prefix = [("muted", " " * pad)]
            else:
                prefix = [("muted", "  " + stamp + "  " if pad == 19 else "  "),
                          (color, f"{tag:<5}  ")]
            yield prefix + [(color if color in ("muted", "gold", "red") else "plain", part)]

    def scroll(self, n):
        end = len(self.rows) if self.end is None else self.end
        self.end = max(self.height, min(len(self.rows), end + n))
        if self.end >= len(self.rows):
            self.end = None

    def cycle(self):
        self.mode = (self.mode + 1) % len(FILTERS)
        self.width = 0
        self.end = None

    def view(self, width, height):
        if width != self.width:
            self.width = width
            self.rows = [row for entry in self.lines for row in self._format(entry)]
            self.end = None
        self.height = max(1, height - 1)
        if self.end is None:
            transient = []
            if self.tail:
                text = ANSI.sub("", self.tail).expandtabs(4)
                transient = list(self._format((strftime("%H:%M:%S"), text, category(text))))
            body = (self.rows[-self.height:] + transient)[-self.height:]
            position = "실시간"
        else:
            body = self.rows[max(0, self.end - self.height):self.end]
            position = f"{self.end:,}/{len(self.rows):,}  ·  End 실시간"
        title = f"  실행 로그   /   {FILTERS[self.mode]}    {len(self.lines):,}줄    ·    {position}"
        title = clip(title, width)
        return [[("strip", title + " " * (width - get_cwidth(title)))],
                *body, *([[]] * (self.height - len(body)))]
