# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cooperative scheduling of two independent greedy Qwen4 generations."""

from threading import Condition, Thread

import torch


class PipelineMismatch(RuntimeError):
    """The two decoders no longer visit the same layer boundaries."""


class _PeerFailed(Exception):
    pass


class BatchPipeline:
    """One Python owner at a time, with concurrent CUDA work.

    Keep the original generate() stacks, KV objects, stopping criteria and
    padding separate. Only relinquish the model at a pass boundary or after
    routing. The condition is held even while executing PyTorch operations
    which release the GIL: parameter leases and the page cache are shared.
    """

    def __init__(self, rows):
        self.rows = rows
        self.condition = Condition()
        self.turn = 0
        self.finished = False
        self.failed = False
        self.pending = None
        self.decoding = False
        self.passes = 0
        self.paired = False

    def _wait(self, lane):
        self.condition.wait_for(lambda: self.turn == lane or self.finished)
        if self.failed:
            raise _PeerFailed()

    def exchange(self, key, value, combine):
        """Return both results to their owners, or None once the peer exits."""
        if self.finished:
            return None
        if self.pending is not None:
            other_key, other, mailbox = self.pending
            self.pending = None
            if key != other_key:
                raise PipelineMismatch(f"Qwen4 batch phases diverged: {other_key} / {key}")
            first, second = combine(other, value)
            mailbox.append(first)
            return second
        mailbox = []
        lane = self.turn
        self.pending = (key, value, mailbox)
        self.turn = 1 - lane
        self.condition.notify()
        self._wait(lane)
        return mailbox[0] if mailbox else None

    def begin(self):
        leader = self.exchange("begin", None, lambda a, b: (False, True))
        self.paired = leader is not None
        self.decoding = self.paired and self.passes > 0
        return leader is not False

    def end(self):
        leader = self.exchange("end", None, lambda a, b: (False, True))
        if leader is False:
            return 0
        self.passes += 1
        return 2 if leader else 1

    def run(self, first, second):
        results = [None, None]
        errors = []

        def drive(lane, generate):
            with self.condition:
                try:
                    self._wait(lane)
                    results[lane] = generate()
                except _PeerFailed:
                    pass
                except BaseException as exc:
                    self.failed = True
                    errors.append(exc)
                finally:
                    self.finished = True
                    self.pending = None
                    self.condition.notify_all()

        worker = Thread(target=drive, args=(1, second), name="Qwen4-BF16-batch")
        worker.start()
        try:
            drive(0, first)
        finally:
            # Also wake a parked worker if interrupted before entering drive.
            with self.condition:
                if not self.finished:
                    self.failed = self.finished = True
                    self.condition.notify_all()
            worker.join()
        if errors:
            raise errors[0]
        return results


def generate_pair(stream, first, second, *, rows):
    """Both lanes submit to the caller's stream, including on Windows."""
    pool = stream.expert_pool
    current = torch.cuda.current_stream(stream.device)
    inference = torch.is_inference_mode_enabled()
    pipeline = BatchPipeline(rows)

    def peer():
        with torch.cuda.stream(current), torch.inference_mode(inference):
            return second()

    if pool.pipeline is not None:
        raise PipelineMismatch("Nested Qwen4 pipeline")
    pool.pipeline = pipeline
    try:
        return pipeline.run(first, peer)
    finally:
        pool.pipeline = None
        pool.prefill_floor = 0
