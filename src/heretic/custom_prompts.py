# SPDX-License-Identifier: AGPL-3.0-or-later
"""Private, numbered evaluation prompts. The editor has no text retrieval command."""
from __future__ import annotations

import ctypes as ct
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from uuid import uuid4

from .project_paths import ROOT
from .study_lock import acquire_marker

PATH = ROOT / "prompts" / "custom.parquet"
LIMIT = 100
MAX_BYTES = 65536
VERSION = b"heretic-dpapi-v1"


class BankError(ValueError):
    pass


class _Blob(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("data", ct.c_void_p)]


def _protect(data: bytes, number: int, *, opening=False) -> bytes:
    """DPAPI current-user scope. Bind a protected field to its record number."""
    crypt = ct.WinDLL("crypt32", use_last_error=True)
    release = ct.WinDLL("kernel32", use_last_error=True).LocalFree
    release.argtypes = [ct.c_void_p]
    release.restype = ct.c_void_p
    fn = crypt.CryptUnprotectData if opening else crypt.CryptProtectData
    ptr = ct.POINTER(_Blob)
    fn.argtypes = [ptr, ct.c_void_p, ptr, ct.c_void_p, ct.c_void_p, ct.c_uint32, ptr]
    fn.restype = ct.c_int
    value = ct.create_string_buffer(data)
    tag = ct.create_string_buffer(VERSION + number.to_bytes(8, "little"))
    source = _Blob(len(data), ct.addressof(value))
    entropy = _Blob(len(tag) - 1, ct.addressof(tag))
    dest = _Blob()
    try:
        if not fn(ct.byref(source), None, ct.byref(entropy), None, None, 1, ct.byref(dest)):
            raise BankError("protection")
        return ct.string_at(dest.data, dest.size)
    finally:
        ct.memset(value, 0, len(value))
        if dest.data:
            ct.memset(dest.data, 0, dest.size)
            release(dest.data)


@dataclass
class Bank:
    ids: list[int]
    data: list[bytes]
    next_id: int
    revision: str

    def summary(self):
        return dict(ids=self.ids, revision=self.revision)


def _read(path, *, numbers_only=False):
    if path.parent.resolve() != path.parent or path.is_symlink() or path.resolve() != path:
        raise BankError("file")
    try:
        with path.open("rb") as file:
            if os.fstat(file.fileno()).st_size > 12 * 1024**2:
                raise BankError("file")
            content = file.read()
    except FileNotFoundError:
        return Bank([], [], 1, "")
    import pyarrow as pa
    import pyarrow.parquet as pq

    book = pq.ParquetFile(io.BytesIO(content))
    schema = book.schema_arrow
    meta = schema.metadata or {}
    if (meta.get(b"version") != VERSION or schema.names != ["id", "protected_text"]
            or schema.types != [pa.int64(), pa.binary()] or book.metadata.num_rows > LIMIT):
        raise BankError("file")
    table = book.read(columns=["id"] if numbers_only else None, use_threads=False)
    ids = table["id"].to_pylist()
    next_id = int(meta[b"next_id"])
    if (not 1 <= next_id < 2**63 or any(type(i) is not int or not 1 <= i < next_id for i in ids)
            or ids != sorted(set(ids))):
        raise BankError("file")
    encrypted = [] if numbers_only else table["protected_text"].to_pylist()
    if any(not data or len(data) > MAX_BYTES + 4096 for data in encrypted):
        raise BankError("file")
    return Bank(ids, encrypted, next_id, hashlib.sha256(content).hexdigest())


def _write(path, bank):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("id", pa.int64()), ("protected_text", pa.binary())],
                       metadata={b"version": VERSION, b"next_id": str(bank.next_id).encode()})
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_arrays([bank.ids, bank.data], schema=schema), buf,
                   compression=None, use_dictionary=False, write_statistics=False)
    content = buf.getvalue()
    # Never truncate the current file. A crash can only leave an encrypted partial.
    partial = path.with_name(f".custom-{uuid4().hex}.partial")
    with partial.open("xb") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
    os.replace(partial, path)
    bank.revision = hashlib.sha256(content).hexdigest()


def edit(request, *, path=None):
    path = PATH if path is None else path
    action = request.get("action")
    if action == "list":
        return _read(path, numbers_only=True).summary()
    if action not in ("add", "replace", "delete"):
        raise BankError("invalid")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.resolve() != path.parent:
        raise BankError("file")
    try:
        lock = acquire_marker(path)
    except FileExistsError:
        raise BankError("busy") from None
    try:
        bank = _read(path)
        if request.get("revision") != bank.revision:
            raise BankError("stale")
        number = request.get("id")
        if action == "add":
            if len(bank.ids) >= LIMIT:
                raise BankError("full")
            number = bank.next_id
        elif type(number) is not int or number not in bank.ids:
            raise BankError("stale")
        if action != "delete":
            value = request.get("text")
            if not isinstance(value, str) or not value.strip() or "\0" in value:
                raise BankError("invalid")
            encoded = value.strip().encode("utf-8")
            if len(encoded) > MAX_BYTES:
                raise BankError("long")
            sealed = _protect(encoded, number)
        if action == "add":
            bank.ids.append(number)
            bank.data.append(sealed)
            bank.next_id += 1
        elif action == "replace":
            bank.data[bank.ids.index(number)] = sealed
        else:
            bank.data.pop(bank.ids.index(number))
            bank.ids.remove(number)
        _write(path, bank)
        return dict(**bank.summary(), changed=number)
    finally:
        os.close(lock)


def evaluation_items(revision):
    """Called only by the evaluator. Legacy studies never load the custom file."""
    if not revision:
        return []
    bank = _read(PATH)
    if bank.revision != revision:
        raise ValueError("7번 탭의 문항 구성이 달라졌습니다. 기존 탐색에 다른 평가 문항을 섞을 수 없습니다.")
    try:
        return [(i, _protect(data, i, opening=True).decode("utf-8"))
                for i, data in zip(bank.ids, bank.data, strict=True)]
    except (BankError, UnicodeError):
        raise ValueError("추가 문항을 열 수 없습니다. 작성한 Windows 계정과 파일을 확인하세요.") from None


def bind_study(settings):
    """Pin a new run before the previous journal is recycled. Never persist cleartext."""
    state = _read(PATH, numbers_only=True)
    settings.custom_refusal_revision = state.revision if state.ids else None
    evaluation_items(settings.custom_refusal_revision)
    return len(state.ids)


def main():
    try:
        request = json.loads(sys.stdin.buffer.read(512 * 1024))
        result = edit(request)
    except BankError as exc:
        result = {"error": str(exc)}
    except Exception:
        # No exception details, request echo, paths, or raw Arrow values on either pipe.
        result = {"error": "file"}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
