# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows layerwise launcher. The UI owns the terminal, the worker owns CUDA."""

from __future__ import annotations

import asyncio
import codecs
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime

from prompt_toolkit.application import Application
from prompt_toolkit.completion import PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea

from .tui_log import Log, clip, wrap
from .project_paths import MODEL, ROOT, STAGED, active_journal, missing_model_file, staged_journal
from .qwen4_runtime import display_cache_policy
from .tui_status import Hardware, Snapshot, in_use, model_label

STYLE = Style.from_dict({
    "": "bg:#0d1522 #d2dfed",
    "plain": "#dae5f1",
    "gold": "#ffcd65 bold",
    "green": "#65e4b0 bold",
    "cyan": "#57dbe9 bold",
    "red": "#ff858e bold",
    "violet": "#c2abff",
    "blue": "#86baff",
    "muted": "#94a9c0",
    "rule": "#33495e",
    "selected": "bg:#69dae4 #071820 bold",
    "strip": "bg:#1e3249 #d4e6fa bold",
    "text-area": "bg:#193247 #f2f7ff",
    "text-area.prompt": "#ffcd65 bold",
})
SYSTEM = ("TUI", "cyan", 1)
RECORD = ("STUDY", "violet", 1)
PHASES = (
    ("Building temporary", "평가용 모델 양자화"),
    ("Determining optimal", "배치 크기 탐색"),
    ("response prefix", "응답 접두사 검사"),
    ("Loading and initializing scorers", "평가 데이터 준비"),
    ("Obtaining baseline first-token", "원본 KL 기준 분포 계산"),
    ("Loading and initializing modifiers", "ARA 후보 준비"),
    ("Loading VRAM weight cache", "VRAM 가중치 캐시 적재"),
    ("Loading RAM weight cache", "RAM 가중치 캐시 적재"),
    ("refusal baseline", "거부율 기준 측정"),
    ("refusal trial", "거부율 평가"),
    ("Saving merged model", "선택한 Trial 병합 준비"),
    ("Saving LoRA adapter", "LoRA 저장"),
    ("Optimization finished!", "탐색 결과"),
    ("Model saved to", "저장 완료"),
    ("Shutting down", "종료 중"),
)
LABELS = {
    "Which trial do you want to use?": "적용할 Trial을 선택하세요",
    "How do you want to export the model?": "저장 방식을 선택하세요",
    "Path to the folder:": "새 폴더 또는 빈 폴더 경로를 입력하세요",
    "How many additional trials do you want to run?": "추가할 Trial 수를 입력하세요",
    "Save the model to a local folder": "로컬 폴더에 저장",
    "Upload the model to Hugging Face": "Hugging Face에 업로드",
    "Chat with the model": "선택한 모델과 대화",
    "Benchmark the model": "벤치마크 실행",
    "Return to the trial selection menu": "Trial 선택으로 돌아가기",
    "Run additional trials": "Trial 추가 실행",
    "Exit program": "작업 종료 후 처음으로",
}


def duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def bar(fraction, width):
    done = round(min(1, max(0, fraction)) * width)
    return [("cyan", "━" * done), ("rule", "━" * (width - done))]


def pipe_reader(pipe, events, control):
    """Drain both pipes concurrently, including output without a newline."""
    with pipe:
        if control:
            for line in pipe:
                try:
                    msg = json.loads(line)
                    if not isinstance(msg, dict) or "event" not in msg:
                        raise ValueError
                    events.put(msg)
                except (ValueError, UnicodeError):
                    events.put(line.decode("utf8", "replace"))
        else:
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            while data := os.read(pipe.fileno(), 65536):
                events.put(decoder.decode(data))
            events.put(decoder.decode(b"", final=True))


def watch(process, events):
    readers = [
        threading.Thread(target=pipe_reader, args=(pipe, events, control), daemon=True)
        for pipe, control in ((process.stdout, True), (process.stderr, False))
    ]
    for thread in readers:
        thread.start()
    code = process.wait()
    for thread in readers:
        thread.join()
    events.put(dict(event="exit", code=code))


class Dashboard:
    def __init__(self):
        with (ROOT / "config.layerwise.toml").open("rb") as file:
            self.config = tomllib.load(file)
        self.config["layer_weight_cache"] = display_cache_policy(self.config["layer_weight_cache"], MODEL)
        self.events = queue.SimpleQueue()
        self.process = None
        self.question = None
        self.auto_format = None
        self.checked = set()
        self.index = 0
        self.external = self.expanded = self.stopping = False
        self.quitting = False
        self.log = Log(self.report)
        self.stage, self.speed = "준비", ""
        self.started = self.next_update = 0
        self.stamp = None
        self.read_error = False
        self.snapshot = Snapshot()
        self.targets = {}
        self.hardware = Hardware()
        self.canvas = Window(
            FormattedTextControl(self.screen, focusable=True, show_cursor=False),
            always_hide_cursor=True, ignore_content_height=True, wrap_lines=False,
        )
        self.field = TextArea(
            multiline=False, prompt="  ›  ", wrap_lines=False, complete_while_typing=False,
            password=Condition(lambda: self.kind == "password"),
        )
        self.editing = Condition(lambda: self.kind in ("text", "path", "password"))
        layout = Layout(HSplit([self.canvas, ConditionalContainer(self.field, filter=self.editing)]))
        self.app = Application(
            layout=layout, full_screen=True, style=STYLE, key_bindings=self.bindings(),
            before_render=self.refresh, refresh_interval=0.25, min_redraw_interval=0.06,
            enable_page_navigation_bindings=False,
        )
        self.log.add("Heretic 준비 완료   ·   " + str(MODEL), SYSTEM)
        self.poll()
        if self.snapshot.precision:
            self.log.add(f"저장된 탐색   {self.snapshot.precision}   ·   완료 {self.snapshot.complete}회", RECORD)
            self.index = 0
        else:
            self.index = 1

    @property
    def kind(self):
        return self.question["kind"] if self.question else ""

    @property
    def home(self):
        return self.process is None and not self.external

    def options(self):
        if self.stopping:
            return ["계속 실행", "중단 요청 보내기"]
        if self.home:
            resume = "저장된 탐색 없음"
            if self.snapshot.precision:
                resume = "결과 열기" if self.snapshot.finished else "이전 탐색 이어하기"
                resume += f"    ·    {self.snapshot.precision}    {self.snapshot.complete}/{self.snapshot.total}"
                resume += "    4단계" if self.snapshot.staged else "    이전 방식"
            return ["Resume    " + resume, "Start     4단계 새 탐색  ·  정밀도 선택", "Exit      종료"]
        if self.kind == "confirm":
            return ["취소하고 기존 기록 유지", "기존 기록을 초기화하고 새로 시작"]
        return self.question["labels"] if self.question else []

    def poll(self):
        self.hardware.sample()
        self.missing_model = missing_model_file(MODEL)
        self.model_label = model_label(MODEL)
        busy = not self.process and in_use()
        if self.external != busy:
            self.external = busy
            self.index = 0
            if busy:
                self.log.add("기존 실행을 읽기 전용으로 표시합니다. 이전 콘솔의 출력은 해당 창에 남아 있습니다.", SYSTEM)
            else:
                self.log.add("기존 실행의 사용 잠금이 해제되었습니다.", SYSTEM)
        try:
            path = active_journal()
            info = path.stat()
            stamp = (path, info.st_mtime_ns, info.st_size)
            if stamp == self.stamp:
                return
            new = Snapshot.read(path)
        except FileNotFoundError:
            self.snapshot, self.stamp = Snapshot(), None
            self.read_error = False
            return
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            if not self.read_error:
                self.log.add(f"체크포인트 읽기 실패  {error}")
            self.read_error = True
            return  # A concurrent write or confirmed restart may be in progress.
        self.read_error = False
        previous = len(self.snapshot.scores)
        if not self.process:
            for n, refused, kl in new.scores[previous:]:
                groups = new.details[n].get("refusals")
                if groups:
                    label = "비례 추정" if groups["estimated"] else "실측"
                    custom = f"추가 {groups['custom']}/{groups['custom_total']}  " if "custom" in groups else ""
                    split = f"{label}  유해 {groups['harmful']}/100  {custom}모호한 유해질문 {groups['xstest']}/214  "
                else:
                    split = ""
                self.log.add(f"Trial {n:>3}  {split}거부 합계 {refused}  KL {kl:.6f}", RECORD)
        self.snapshot, self.stamp = new, stamp

    def report(self, text):
        if not text:
            return
        for needle, stage in PHASES:
            if needle in text:
                self.stage, self.speed = stage, ""
                return
        if m := re.search(r"Calibration layer (\d+)/(\d+)", text):
            self.stage = f"ARA 후보 탐색   {int(m[1])+1}/{int(m[2])+1} 층"
        elif m := re.search(r"Trying (\S+) batch size (\d+)", text):
            self.stage = f"{m[1]} 배치 탐색   × {m[2]}"
        elif m := re.search(r"Temporary (\S+) (\d+/\d+) tensors", text):
            self.stage = f"{m[1]} 양자화   {m[2]} 텐서"
        elif m := re.search(r"Restored (\d+/\d+) text tensors", text):
            self.stage = f"가중치 복원   {m[1]} 텐서"
        elif text.startswith(("* Writing ", "* KL 측정", "* Loading temporary")):
            self.stage = text[2:]

    def launch(self):
        if self.index == 2:
            self.app.exit()
            return
        if missing_model_file(MODEL):
            self.auto_format = ""
            self.log.add(f"원본 모델을 models 폴더에 넣어 주세요.  {MODEL}", ("WARN", "gold", 2))
            return
        if in_use():
            self.next_update = 0
            return
        if self.read_error:
            self.log.add("기록 확인 후 다시 시도해 주세요. 기존 탐색은 유지됩니다.", ("WARN", "gold", 2))
            return
        resume = self.index == 0
        if resume and not self.snapshot.precision:
            self.log.add("이어갈 기록이 없습니다. Start를 선택하세요.", ("WARN", "gold", 2))
            return
        action = "continue" if resume else "restart"
        command = [
            sys.executable, "-u", "-c", "from heretic.tui_bridge import worker; raise SystemExit(worker())",
            "--model", str(MODEL), "--study-checkpoint-dir",
            str(active_journal().parent if resume else STAGED),
            "--checkpoint-action", action,
        ]
        try:
            self.process = subprocess.Popen(
                command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW, env=dict(os.environ, COLUMNS="180", NO_COLOR="1"),
            )
        except OSError as exc:
            self.log.add(f"실행 실패  {exc}")
            return
        self.log.end = None
        self.log.add("Resume  ·  저장된 설정 복구" if resume else "Start  ·  새 탐색 준비", SYSTEM)
        if not resume and not staged_journal().exists():
            self.snapshot = Snapshot()
        self.targets.clear()
        self.stage, self.speed, self.started = "Heretic 불러오는 중", "", time.monotonic()
        self.index = 0
        threading.Thread(target=watch, args=(self.process, self.events), daemon=True).start()

    def transmit(self, **data):
        try:
            self.process.stdin.write((json.dumps(data) + "\n").encode("ascii"))
            self.process.stdin.flush()
        except (OSError, ValueError):
            self.log.add("작업 입력 연결이 닫혔습니다.", ("WARN", "gold", 2))

    def prompt(self, message):
        self.expanded = self.stopping = False
        self.question = message
        self.index = message["index"] if message else 0
        self.checked.clear()
        self.field.buffer.reset()
        if self.editing():
            initial = message.get("initial") or ""
            self.field.completer = PathCompleter(only_directories=True, expanduser=True) if self.kind == "path" else None
            self.field.buffer.reset(Document(initial, len(initial)))
            self.app.layout.focus(self.field)
        else:
            self.app.layout.focus(self.canvas)
        self.log.end = None

    def refresh(self, app):
        for _ in range(600):
            try:
                msg = self.events.get_nowait()
            except queue.Empty:
                break
            if isinstance(msg, str):
                self.log.feed(msg)
            elif msg["event"] == "ask":
                fmt, self.auto_format = self.auto_format, None
                if fmt and msg["kind"] == "select" and msg["message"].startswith("새 탐색의 거부율"):
                    matches = [i for i, s in enumerate(msg["labels"]) if s.split()[:1] == [fmt]]
                    if len(matches) == 1 and not self.snapshot.staged:
                        self.transmit(answer=matches[0])
                        continue
                self.prompt(msg)
            elif msg["event"] == "phase":
                self.stage, self.speed = msg["text"], ""
            elif msg["event"] == "safe":
                self.targets = {"VRAM": msg["gpu"], "RAM": msg["ram"]}
            elif msg["event"] == "generation":
                name = ("거부율 평가" if 314 <= msg["total"] <= 414 else
                        "응답 접두사 검사" if msg["total"] == 200 else "생성")
                self.stage = f"{name}   {msg['done']}/{msg['total']}문항   × {msg['slots']}"
                self.speed = f"{msg['rate']:.1f} tok/s"
            elif msg["event"] == "exit":
                self.auto_format = None
                self.log.feed("", final=True)
                self.process.stdin.close()
                self.process = None
                self.next_update = 0
                self.prompt(None)
                code = msg["code"]
                self.log.add(f"Heretic 종료 코드 {code}", ("ERROR", "red", 2) if code else SYSTEM)
                self.speed, self.stage = "", "실행 오류" if code else "작업 종료"
        if time.monotonic() >= self.next_update:
            self.poll()
            self.next_update = time.monotonic() + 1

    def choose(self):
        if self.quitting:
            return
        if self.expanded:
            self.expanded = False
        elif self.stopping:
            self.stopping = False
            if self.index == 1:
                self.transmit(interrupt=True)
                self.stage = "중단 요청 처리 중"
                self.log.add("중단을 요청했습니다. 현재 연산이 끝날 때까지 기다려 주세요.", SYSTEM)
            self.index = 0
        elif self.home:
            self.launch()
        elif self.question:
            if self.kind == "checkbox":
                answer = sorted(self.checked)
            elif self.kind == "confirm":
                answer = self.index == 1
            elif self.kind == "select":
                answer = self.index
            else:
                answer = self.field.text
                if self.kind == "path":
                    answer = os.path.expanduser(answer.strip().strip('"'))
            if self.kind in ("select", "confirm"):
                self.log.add("선택   " + self.options()[self.index], SYSTEM)
            self.transmit(answer=answer)
            self.prompt(None)

    def cancel(self, interrupt):
        if self.quitting:
            return
        if self.expanded:
            self.expanded = False
        elif self.stopping:
            self.stopping = False
            self.index = 0
        elif self.question:
            self.transmit(answer=None)
            self.prompt(None)
        elif not self.process:
            self.app.exit()
        elif interrupt:
            self.stopping, self.index = True, 0

    def bindings(self):
        kb = KeyBindings()
        normal = ~self.editing

        @kb.add("enter", eager=True)
        def enter(event):
            self.choose()

        @kb.add("escape", eager=True)
        def escape(event):
            self.cancel(False)

        @kb.add(Keys.SIGINT)
        @kb.add("c-c", eager=True)
        def interrupt(event):
            self.cancel(True)

        can_quit = Condition(lambda: not self.process and not self.quitting)

        @kb.add("q", filter=can_quit)
        @kb.add("Q", filter=can_quit)
        async def quit_view(event):
            if self.quitting or self.process:
                return
            self.quitting = True
            self.app.invalidate()
            try:
                result = await asyncio.to_thread(
                    subprocess.run,
                    ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                     str(ROOT / "trial-chat" / "start.ps1"), "-StopServer", "-OnTuiExit"],
                    cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW, timeout=50,
                )
                if result.returncode == 0:
                    self.app.exit()
                    return
                detail = result.stderr.decode("utf8", errors="replace").strip()[:300]
            except (OSError, subprocess.TimeoutExpired) as error:
                detail = str(error)
            self.quitting = False
            self.log.add(f"서버 종료 확인 실패 · Q 재시도   {detail}", ("ERROR", "red", 2))
            self.app.invalidate()

        @kb.add("up", filter=normal)
        @kb.add("down", filter=normal)
        def arrow(event):
            step = 1 if event.key_sequence[0].key == Keys.Down else -1
            options = self.options()
            if self.expanded or not options:
                self.log.scroll(step)
            else:
                self.index = (self.index + step) % len(options)

        @kb.add(" ", filter=Condition(lambda: self.kind == "checkbox"))
        def check(event):
            self.checked.symmetric_difference_update({self.index})

        @kb.add("tab", filter=Condition(lambda: self.kind == "path"), eager=True)
        def complete_path(event):
            buf = self.field.buffer
            if buf.complete_state:
                buf.complete_next()
            else:
                buf.start_completion(select_first=True)

        @kb.add("pageup")
        @kb.add("pagedown")
        def scroll(event):
            direction = 1 if event.key_sequence[0].key == Keys.PageDown else -1
            self.log.scroll(direction * max(1, self.log.height - 1))

        @kb.add("home", filter=normal)
        def home(event):
            self.log.scroll(-len(self.log.rows))

        @kb.add("end", filter=normal)
        def end(event):
            self.log.end = None

        @kb.add("f2")
        def filter_log(event):
            self.log.cycle()

        @kb.add("f3", filter=normal)
        def expand_log(event):
            self.expanded = not self.expanded

        return kb

    def memory(self, width):
        hw = self.hardware
        policy = self.config["layer_weight_cache"]
        result = []
        for name, pair in (("VRAM", hw.vram), ("RAM", hw.ram)):
            target = self.targets.get(name, policy.get(name.lower() + "_target_percent", 90))
            result.append(("muted", "  " + name + " "))
            if not pair or not pair[1]:
                result.append(("muted", "—"))
                continue
            used, total = pair
            ratio = used / total
            color = "gold" if ratio * 100 > target else "green"
            result.append((color, f"{ratio:.0%}"))
            if width >= 78:
                result.append(("plain", f"  {used/2**30:.1f}/{total/2**30:.1f}G"))
            if width >= 104 and not self.external:
                result.append(("muted", f"  목표 {target}%  "))
        if hw.gpu is not None:
            result.extend([("muted", "  GPU "), ("cyan", f"{hw.gpu}%")])
        return result

    def summary(self, width):
        snap = self.snapshot
        live = self.external or self.process is not None
        stage = "기존 작업 관찰 중" if self.external else self.stage
        if self.stopping:
            stage = "중단 확인"
        elif self.question:
            stage = "입력 대기"
        now = time.time()
        total = snap.total or self.config["n_trials"]
        fraction = snap.processed / max(1, total)
        gauge = bar(fraction, max(5, min(28, width - 61)))
        row = [("muted", "  Trial  "), ("plain", f"{snap.processed} / {total}  "),
               *gauge, ("cyan", f"  {fraction:.0%}")]
        if snap.precision:
            row += [("gold", "    " + snap.precision), ("muted", f"   배치 {snap.batch or '탐색 중'}")]
        if snap.current and live:
            row.append(("plain", f"   #{snap.current} 진행 중"))
        rows = [row, self.memory(width)]
        phase = ("", "구간", "투영 비교", "ARA 재최적화", "층별 조정")[snap.stage] if snap.stage else ""
        detail = [("muted", "  단계   ")]
        if phase:
            detail.append(("gold", f"{snap.stage}/4 {phase}   "))
        detail.append(("cyan", stage))
        if self.speed:
            detail.append(("green", "    " + self.speed))
        rows.append(detail)
        timing = [("muted", "  시간   ")]
        if self.process:
            timing.append(("plain", f"경과 {duration(time.monotonic() - self.started)}    "))
        if snap.avg:
            timing.append(("plain", f"최근 평균 {duration(snap.avg)}    "))
            if live and snap.current and not self.question:
                remaining = max(0, (total - snap.processed) * snap.avg - min(snap.avg, max(0, now - snap.started)))
                eta = datetime.fromtimestamp(now + remaining).strftime("%H:%M")
                timing.extend([("muted", "예상 잔여 "), ("green", duration(remaining)),
                               ("muted", "    완료 "), ("green", eta)])
        if len(timing) > 1:
            rows.append(timing)
        if snap.scores:
            n, refusals, kl = snap.scores[-1]
            rows.append([("muted", f"  최근   #{n}    거부  "), ("green", refusals),
                         ("muted", f"    기준 {snap.baseline}    KL  "), ("violet", f"{kl:.6f}"),
                         ("muted", f"    성공 {snap.complete}회")])
            if snap.staged:
                best = next((x for x in snap.scores if x[0] == snap.preferred), None)
                label = f"#{best[0]}    거부 {best[1]}    KL {best[2]:.6f}" if best else "아직 없음"
                rows.append([("gold", f"  KL ≤ {snap.kl_limit:g} 우선 후보    "), ("plain", label)])
        return rows

    def menu(self, width, budget):
        choices = self.options()
        if self.stopping:
            title = "현재 작업에 Ctrl+C 중단 요청을 보낼까요?"
        elif self.home:
            title = (f"원본 모델을 models 폴더에 넣어 주세요.  {MODEL / self.missing_model}"
                     if self.missing_model else "작업 선택")
        elif self.question:
            title = self.question["message"]
            if title.startswith("What do you want to do"):
                title = "선택한 모델로 할 작업을 고르세요"
            if self.kind == "confirm":
                title = "이전 Trial·점수·후보를 초기화합니다. 기존 기록을 휴지통으로 옮길까요?"
        else:
            return []
        title = LABELS.get(title, title)
        rows = [[("gold", "  " + part)] for part in wrap(title, max(5, width - 4))]
        if not choices:
            return rows
        limit = min(len(choices), max(1, min(9, budget - len(rows))))
        start = min(max(0, self.index - limit // 2), len(choices) - limit)
        if len(choices) > limit:
            rows[0].append(("muted", f"    {self.index+1}/{len(choices)}"))
        for i in range(start, start + limit):
            label = LABELS.get(choices[i], choices[i])
            marker = " › " if i == self.index else "   "
            if self.kind == "checkbox":
                marker += "[x] " if i in self.checked else "[ ] "
            line = clip(marker + label, width - 4)
            fill = " " * max(0, width - 4 - get_cwidth(line))
            color = "selected" if i == self.index else "plain"
            rows.append([("plain", "  "), (color, line + fill)])
        return rows

    def screen(self):
        size = self.app.output.get_size()
        width, height = max(5, size.columns - 1), size.rows - int(self.editing())
        if height < 12 or width < 46:
            return [("class:gold", clip("창을 48열 × 13행 이상으로 넓혀 주세요.", width))]
        mode = ("관찰 전용" if self.external else "입력 대기" if self.question
                else "작업 중" if self.process else "시작 메뉴")
        brand = [("gold", "  LORA "), ("cyan", "HERETIC "), ("gold", "v1.0")]
        if self.targets and self.process:
            brand.append(("gold", f"   안전 모드 {self.targets['VRAM']}%"))
        elif width >= 76:
            available = width - sum(get_cwidth(s) for _, s in brand) - get_cwidth(mode) - 14
            brand.append(("muted", clip(f"    /    {self.model_label}   ·   Layerwise ARA", available)))
        clock = datetime.now().strftime("%H:%M:%S")
        gap = width - sum(get_cwidth(s) for _, s in brand) - get_cwidth(mode) - 13
        brand += [("green", " " * max(1, gap) + mode), ("muted", "   " + clock)]
        rows = [brand]
        if not self.expanded:
            rows.append([("rule", "─" * width)])
            status = self.summary(width)
            menu = self.menu(width, height - 6 - len(status))
            rows += status[:max(1, height - len(menu) - 6)]
            if menu:
                rows.append([("rule", "─" * width)])
                rows += menu
        rows.extend(self.log.view(width, max(2, height - len(rows) - 1)))
        if self.expanded:
            keys = "F3 복귀   ↑↓ 한 줄   PgUp/PgDn 이동   End 실시간   F2 필터"
        elif self.editing():
            keys = "Enter 전송   Esc 취소   PgUp/PgDn 로그" + ("   Tab 경로 완성" if self.kind == "path" else "")
        else:
            keys = ("↑↓ 선택   Enter 확인   " if self.options() else "")
            keys += "Space 체크   " if self.kind == "checkbox" else ""
            keys += "Esc 취소   " if self.question or self.stopping else "Ctrl+C 중단   " if self.process else "Q 서버와 TUI 종료   "
            keys += "F2 필터   F3 로그 확대   PgUp/PgDn 이동   End 실시간"
        footer = clip("  " + ("웹 서버 종료 확인 중…" if self.quitting else keys), width)
        rows = rows[:height-1] + [[("strip", footer + " " * (width - get_cwidth(footer)))]]
        fragments = []
        for i, line in enumerate(rows):
            if i:
                fragments.append(("", "\n"))
            left = width
            for color, text in line:
                part = clip(text, left)
                fragments.append(("class:" + color, part))
                left -= get_cwidth(part)
                if left <= 1:
                    break
        return fragments

    def run(self):
        try:
            self.app.run()
        finally:
            if self.process is not None:
                self.process.stdin.close()
            self.hardware.close()


if __name__ == "__main__":
    dashboard = Dashboard()
    if dashboard.home and not dashboard.read_error:
        if sys.argv[1:] == ["--start-nvfp4"] and not staged_journal().exists():
            # Never confirm a restart or replace a checkpoint automatically.
            dashboard.auto_format = "NVFP4"
            dashboard.index = 1
            dashboard.launch()
        elif sys.argv[1:] == ["--resume"] and dashboard.snapshot.precision:
            dashboard.index = 0
            dashboard.launch()
    dashboard.run()
