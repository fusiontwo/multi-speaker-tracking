"""Bounded ASR mailbox. Only committed past G mono is serialized."""

import base64
import json
import os
import subprocess
import threading
import time
from queue import Empty, Full, Queue

from .context import Transcript


class Mailbox:
    def __init__(self, python, model, config_path, explicit):
        from pathlib import Path

        from .cli import authorize

        authorize(json.loads(Path(config_path).read_text()), explicit)
        self.process = subprocess.Popen(
            [
                python,
                "-u",
                "v15/whisper_worker.py",
                model,
                str(config_path),
                "--execute",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=dict(
                os.environ,
                OBS4_AUTHORIZED_ASR="1",
                PYTHONPATH="",
                CUDA_VISIBLE_DEVICES="",
            ),
        )
        if self.process.stdout.readline().strip() != "ready":
            self.process.terminate()
            self.process.wait()
            self.process.stdout.close()
            self.process.stdin.close()
            raise RuntimeError("ASR worker initialization failed")
        self.jobs = Queue(4)
        self.results = Queue(8)
        self.generation = 0
        self.dropped = 0
        self.error = None
        self.reset()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def reset(self):
        self.generation += 1
        self.dropped = 0
        for q in (self.jobs, self.results):
            while True:
                try:
                    q.get_nowait()
                except Empty:
                    break
        self.pending = []
        self.last = None

    def submit(self, start, end, key, pcm):
        if self.last != (start, key):
            self.finish_turn()
        self.pending.append(pcm.tobytes())
        self.last = (end, key)
        if len(self.pending) >= 5:
            self.finish_turn()

    def finish_turn(self):
        if len(self.pending) >= 2:
            end, key = self.last
            try:
                self.jobs.put_nowait(
                    (self.generation, end, key, b"".join(self.pending))
                )
            except Full:
                self.dropped += 1
        self.pending = []
        self.last = None

    def _worker(self):
        while True:
            item = self.jobs.get()
            if item is None:
                return
            gen, end, key, data = item
            if gen != self.generation:
                continue
            try:
                self.process.stdin.write(base64.b64encode(data).decode() + "\n")
                self.process.stdin.flush()
                msg = json.loads(self.process.stdout.readline())
                if gen != self.generation:
                    continue
                self.results.put_nowait(
                    (gen, Transcript(end, time.monotonic_ns(), key, *msg))
                )
            except Full:
                self.dropped += 1
            except Exception as exc:
                self.error = str(exc)
                return

    def poll(self):
        if self.process.poll() is not None:
            raise RuntimeError("ASR worker terminated")
        if self.error is not None:
            raise RuntimeError(self.error)
        while True:
            try:
                gen, event = self.results.get_nowait()
            except Empty:
                return
            if gen == self.generation:
                yield event

    def close(self):
        self.process.terminate()
        self.process.wait()
        if self.thread.is_alive():
            try:
                self.jobs.put_nowait(None)
            except Full:
                pass
        self.thread.join()
        self.process.stdin.close()
        self.process.stdout.close()
