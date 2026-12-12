"""ConverterService: background one-time SOLID conversion jobs (`nplus1-moe/scripts/convert.py` subprocess)."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

log = logging.getLogger("tt.converter")

VALID_BITS = ("2p1", "3p1", "4p1", "16p1")
MAX_LOG_LINES = 5000


@dataclass
class ConvertJob:
    id: str
    request: dict
    argv: list[str]
    status: str = "queued"  # queued | running | success | failed | cancelled
    returncode: int | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    lines: list[str] = field(default_factory=list)
    error: str | None = None
    proc: Any = None
    task: Any = None
    _subscribers: list[asyncio.Queue] = field(default_factory=list)

    def public(self) -> dict:
        return {"id": self.id, "request": self.request, "status": self.status, "returncode": self.returncode,
                "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
                "error": self.error, "command": " ".join(self.argv[1:]),
                "last_line": self.lines[-1] if self.lines else None, "line_count": len(self.lines)}

    def emit(self, event: dict) -> None:
        for q in list(self._subscribers):
            q.put_nowait(event)


class ConverterService:
    def __init__(self, settings: Any, python: str | None = None, script: Path | None = None):
        self.settings = settings
        self.python = python or sys.executable
        self.script = script or Path(settings.engine_root) / "scripts" / "convert.py"
        self.jobs: dict[str, ConvertJob] = {}

    def build_argv(self, req: dict) -> list[str]:
        bits = str(req.get("bits") or "4p1")
        if bits not in VALID_BITS:
            raise ValueError(f"bits must be one of {VALID_BITS}")
        if not req.get("repo") and not req.get("gguf"):
            raise ValueError("Provide 'repo' (HuggingFace id) or 'gguf' (local path / glob)")
        argv = [self.python, "-u", str(self.script), "--bits", bits]
        for key, flag in (("repo", "--repo"), ("gguf", "--gguf"), ("gguf_pattern", "--gguf-pattern"),
                          ("hf_config_repo", "--hf-config-repo"), ("out_dir", "--out-dir")):
            val = req.get(key)
            if val:
                argv += [flag, str(val)]
        if req.get("delete_shards"):
            argv.append("--delete-shards")
        return argv

    async def start(self, req: dict) -> dict:
        argv = self.build_argv(req)
        job = ConvertJob(id=uuid.uuid4().hex, request=dict(req), argv=argv)
        self.jobs[job.id] = job
        job.task = asyncio.create_task(self._run(job))
        return job.public()

    async def _run(self, job: ConvertJob) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        job.status, job.started_at = "running", time.time()
        job.emit({"type": "status", "status": job.status, "returncode": None})
        try:
            job.proc = await asyncio.create_subprocess_exec(
                *job.argv, cwd=str(self.settings.repo_root), env=env,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            buf = b""
            while True:
                chunk = await job.proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                parts = buf.replace(b"\r", b"\n").split(b"\n")
                buf = parts.pop()
                for p in parts:
                    self._line(job, p.decode("utf-8", "replace"))
            if buf:
                self._line(job, buf.decode("utf-8", "replace"))
            job.returncode = await job.proc.wait()
            if job.status != "cancelled":
                job.status = "success" if job.returncode == 0 else "failed"
        except Exception as e:  # noqa: BLE001
            job.status, job.error = "failed", str(e)
            self._line(job, f"[error] {e}")
        finally:
            job.finished_at = time.time()
            job.emit({"type": "status", "status": job.status, "returncode": job.returncode})
            job.emit({"type": "_end"})

    @staticmethod
    def _line(job: ConvertJob, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        job.lines.append(line)
        if len(job.lines) > MAX_LOG_LINES:
            del job.lines[: len(job.lines) - MAX_LOG_LINES]
        job.emit({"type": "log", "line": line})

    def list(self) -> list[dict]:
        return [j.public() for j in sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)]

    def get(self, job_id: str) -> ConvertJob | None:
        return self.jobs.get(job_id)

    async def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        if job.status in ("running", "queued"):
            job.status = "cancelled"
            if job.proc is not None and job.proc.returncode is None:
                try:
                    job.proc.terminate()
                    try:
                        await asyncio.wait_for(job.proc.wait(), 10)
                    except asyncio.TimeoutError:
                        job.proc.kill()
                except ProcessLookupError:
                    pass
        else:
            self.jobs.pop(job_id, None)  # finished jobs: DELETE removes them from the list
        return True

    async def logs(self, job_id: str) -> AsyncIterator[dict]:
        """Replays existing lines then follows live output until the job finishes."""
        job = self.jobs.get(job_id)
        if not job:
            return
        q: asyncio.Queue = asyncio.Queue()
        job._subscribers.append(q)
        try:
            for line in list(job.lines):
                yield {"type": "log", "line": line}
            if job.status not in ("running", "queued"):
                yield {"type": "status", "status": job.status, "returncode": job.returncode}
                return
            while True:
                ev = await q.get()
                if ev["type"] == "_end":
                    return
                yield ev
        finally:
            if q in job._subscribers:
                job._subscribers.remove(q)

    async def shutdown(self) -> None:
        for j in list(self.jobs.values()):
            if j.status == "running":
                await self.cancel(j.id)
