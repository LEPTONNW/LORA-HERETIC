# SPDX-License-Identifier: AGPL-3.0-or-later
"""Interactive prompts over private child pipes. Standalone CLI keeps Questionary."""

import _thread
import json
import os
import queue
import sys
import threading
from functools import partial

import questionary

_events = None
_answers = queue.Queue()


def disk_request():
    if _events is not None:
        return lambda data: send("disk_path", **data)


def send(event, **data):
    if _events is not None:
        _events.write((json.dumps(dict(event=event, **data)) + "\n").encode("ascii"))
        _events.flush()


class _Prompt:
    def __init__(self, kind, message, choices=(), *, default=None, **options):
        self.choices = [questionary.Choice.build(c) for c in choices]
        self.data = dict(
            kind=kind, message=message,
            labels=[str(c.title) for c in self.choices],
            index=next((i for i, c in enumerate(self.choices) if c.value == default), 0),
            initial=default if kind in ("text", "path", "confirm") else None,
        )

    def unsafe_ask(self):
        from .disk_guard import stopped
        if stopped():
            raise KeyboardInterrupt
        send("ask", **self.data)
        while True:
            try:
                value = _answers.get(timeout=.25)
                break
            except queue.Empty:
                if stopped():
                    raise KeyboardInterrupt
        if value is None:
            raise KeyboardInterrupt
        if self.data["kind"] == "select":
            return self.choices[value].value
        if self.data["kind"] == "checkbox":
            return [self.choices[i].value for i in value]
        return value

    def ask(self):
        try:
            return self.unsafe_ask()
        except KeyboardInterrupt:
            return None


class _Prompts:
    def __getattr__(self, kind):
        return getattr(questionary, kind) if _events is None else partial(_Prompt, kind)


prompts = _Prompts()


def _command_bytes():
    # A blocking CRT read on fd 0 can stall native imports (including OpenBLAS)
    # when they query stdin. Read the worker's private pipe through Win32.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    read = ctypes.WinDLL("kernel32", use_last_error=True).ReadFile
    read.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                     ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    read.restype = wintypes.BOOL
    pipe = msvcrt.get_osfhandle(0)
    chunk = ctypes.create_string_buffer(8192)
    size = wintypes.DWORD()
    while read(pipe, chunk, len(chunk), ctypes.byref(size), None) and size.value:
        yield chunk.raw[:size.value]


def _commands():
    buf = bytearray()
    try:
        for data in _command_bytes():
            buf.extend(data)
            while b"\n" in buf:
                line, _, buf = buf.partition(b"\n")
                command = json.loads(line)
                if "checkpoint" in command:
                    from .disk_guard import reply
                    reply(command["checkpoint"])
                elif command.get("interrupt"):
                    _thread.interrupt_main()
                else:
                    _answers.put(command["answer"])
    except (OSError, ValueError, KeyError):
        pass
    from .disk_guard import reply
    reply(None)
    _answers.put(None)
    _thread.interrupt_main()


def worker():
    global _events
    # Save stdout as a separate protocol pipe. Merge both standard streams
    # at the CRT level before loading CUDA, ggml, Transformers or Rich.
    _events = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    from .main import main

    threading.Thread(target=_commands, daemon=True).start()
    return main()
