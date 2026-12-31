"""Single-worker serialized async job queue invoking the real Phase 3 `run_merge()` runner."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import queue
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from app.config import Settings
from app.engine.runner import CancelledError, MergeProgress, run_merge
from app.schemas.jobs import JobProgressEvent, JobRecord, JobStatus
from app.schemas.recipe import RecipeDocument

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES: frozenset[JobStatus] = frozenset(
    {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}
)


def _device_uses_cuda(requested: str) -> bool:
    req = requested.strip().lower()
    if req == "cuda":
        return torch.cuda.is_available()
    if req == "auto":
        return torch.cuda.is_available()
    return False


def _snapshot_event(record: JobRecord, message: str | None = None) -> JobProgressEvent:
    return JobProgressEvent(
        job_id=record.id,
        status=record.status,
        output_path=record.output_path,
        current_key=record.current_key,
        completed_keys=record.completed_keys,
        total_keys=record.total_keys,
        percent=record.percent,
        eta_seconds=record.eta_seconds,
        message=message if message is not None else record.error,
    )


class JobManager:
    """Thread-safe serialized merge job queue with persistence, cancellation, and WS pub/sub."""

    def __init__(self, settings: Settings, *, max_history: int = 200) -> None:
        self.settings = settings
        self.max_history = max_history
        self._history_path: Path = settings.data_dir / "jobs.json"
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._subscribers: dict[
            str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[JobProgressEvent | None]]]
        ] = {}
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stopping = False
        self._active_cuda_job_id: str | None = None
        self._load_history()

    def _load_history(self) -> None:
        if not self._history_path.exists():
            return
        try:
            raw = json.loads(self._history_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            loaded: dict[str, JobRecord] = {}
            now = datetime.now(UTC)
            for item in raw:
                record = JobRecord.model_validate(item)
                if record.status not in _TERMINAL_STATUSES:
                    record = record.model_copy(
                        update={
                            "status": JobStatus.FAILED,
                            "error": "Interrupted by server restart.",
                            "finished_at": now,
                        }
                    )
                loaded[record.id] = record
            self._jobs = loaded
        except Exception:
            logger.warning("Failed to load job history from %s", self._history_path)

    def _persist_history_locked(self) -> None:
        items = sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)
        trimmed = items[: self.max_history]
        payload = json.dumps(
            [r.model_dump(mode="json") for r in trimmed],
            indent=2,
        )
        self._history_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._history_path.parent / f".jobs.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self._history_path)
        except OSError:
            logger.warning("Failed to persist job history to %s", self._history_path)
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)

    def start(self) -> None:
        """Start the single background execution worker thread if not already running."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stopping = False
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="mergestudio-job-worker",
                daemon=True,
            )
            self._worker.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Request cooperative cancellation of active work and stop the worker thread."""
        with self._lock:
            self._stopping = True
            worker = self._worker
            for ev in self._cancel_events.values():
                ev.set()
            if worker is None:
                return
            self._queue.put(None)
        worker.join(timeout=timeout)
        with self._lock:
            if not worker.is_alive():
                self._worker = None

    def has_active_cuda_job(self) -> bool:
        """Return True while any queued or running merge job targets CUDA."""
        with self._lock:
            if self._active_cuda_job_id is not None:
                return True
            return any(
                rec.status not in _TERMINAL_STATUSES and _device_uses_cuda(rec.device)
                for rec in self._jobs.values()
            )

    def list_jobs(self) -> list[JobRecord]:
        """Return all known jobs sorted newest-first."""
        with self._lock:
            items = [r.model_copy(deep=True) for r in self._jobs.values()]
        items.sort(key=lambda r: r.created_at, reverse=True)
        return items

    def get_job(self, job_id: str) -> JobRecord | None:
        """Return a deep copy of `job_id` or None if unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            return record.model_copy(deep=True) if record is not None else None

    def submit(self, recipe: RecipeDocument) -> JobRecord:
        """Enqueue a recipe for real streaming execution via `run_merge()`."""
        job_id = uuid.uuid4().hex[:12]
        record = JobRecord(
            id=job_id,
            status=JobStatus.QUEUED,
            recipe=recipe.model_copy(deep=True),
            device=recipe.compute.device,
        )
        cancel_event = threading.Event()

        with self._lock:
            self._jobs[job_id] = record
            self._cancel_events[job_id] = cancel_event
            self._persist_history_locked()
            self._queue.put(job_id)
            snapshot = record.model_copy(deep=True)

        self.start()
        return snapshot

    def cancel(self, job_id: str) -> JobRecord:
        """Cooperatively cancel a queued or running job; raises `KeyError` if unknown."""
        terminal_event: JobProgressEvent | None = None
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None:
                cancel_event.set()
            if record.status == JobStatus.QUEUED:
                updated = record.model_copy(
                    update={
                        "status": JobStatus.CANCELLED,
                        "error": "Cancelled while queued.",
                        "finished_at": datetime.now(UTC),
                    }
                )
                self._jobs[job_id] = updated
                self._persist_history_locked()
                terminal_event = _snapshot_event(updated, "Cancelled while queued.")
                snapshot = updated.model_copy(deep=True)
            else:
                snapshot = record.model_copy(deep=True)

        if terminal_event is not None:
            self._broadcast(job_id, terminal_event, close=True)
        return snapshot

    def subscribe(
        self,
        job_id: str,
        loop: asyncio.AbstractEventLoop,
    ) -> tuple[asyncio.Queue[JobProgressEvent | None], JobProgressEvent]:
        """Register a WebSocket subscriber and return `(event_queue, initial_snapshot)`."""
        q: asyncio.Queue[JobProgressEvent | None] = asyncio.Queue()
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            snapshot = _snapshot_event(record)
            if record.status not in _TERMINAL_STATUSES:
                self._subscribers.setdefault(job_id, []).append((loop, q))
        return q, snapshot

    def unsubscribe(
        self,
        job_id: str,
        q: asyncio.Queue[JobProgressEvent | None],
    ) -> None:
        """Remove a previously registered WebSocket subscriber queue."""
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            self._subscribers[job_id] = [(lp, sub_q) for lp, sub_q in subs if sub_q is not q]
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    def _broadcast(
        self,
        job_id: str,
        event: JobProgressEvent,
        *,
        close: bool = False,
    ) -> None:
        with self._lock:
            if close:
                targets = self._subscribers.pop(job_id, [])
            else:
                targets = list(self._subscribers.get(job_id, []))

        def _push(
            target_q: asyncio.Queue[JobProgressEvent | None],
            item: JobProgressEvent | None,
        ) -> None:
            target_q.put_nowait(item)

        for loop, sub_q in targets:
            if loop.is_closed():
                continue
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_push, sub_q, event)
                if close:
                    loop.call_soon_threadsafe(_push, sub_q, None)

    def _update_record(self, job_id: str, **updates: Any) -> JobRecord | None:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                return None
            updated = current.model_copy(update=updates)
            self._jobs[job_id] = updated
            return updated

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                break

            with self._lock:
                if self._stopping:
                    break
                record = self._jobs.get(job_id)
                cancel_event = self._cancel_events.get(job_id)
                if record is None or cancel_event is None:
                    continue
                if record.status == JobStatus.CANCELLED or cancel_event.is_set():
                    if record.status != JobStatus.CANCELLED:
                        updated = record.model_copy(
                            update={
                                "status": JobStatus.CANCELLED,
                                "error": "Cancelled before execution started.",
                                "finished_at": datetime.now(UTC),
                            }
                        )
                        self._jobs[job_id] = updated
                        self._persist_history_locked()
                        ev = _snapshot_event(updated, "Cancelled before execution started.")
                    else:
                        ev = None
                    should_skip = True
                else:
                    uses_cuda = _device_uses_cuda(record.device)
                    if uses_cuda:
                        self._active_cuda_job_id = job_id
                    updated = record.model_copy(
                        update={
                            "status": JobStatus.RUNNING,
                            "started_at": datetime.now(UTC),
                        }
                    )
                    self._jobs[job_id] = updated
                    self._persist_history_locked()
                    ev = _snapshot_event(updated, "Merge started.")
                    recipe = record.recipe.model_copy(deep=True)
                    should_skip = False

            if should_skip:
                if ev is not None:
                    self._broadcast(job_id, ev, close=True)
                continue

            self._broadcast(job_id, ev, close=False)
            started_mono = time.perf_counter()
            last_broadcast_mono = 0.0

            def _on_progress(
                progress: MergeProgress,
                *,
                _job_id: str = job_id,
                _started: float = started_mono,
            ) -> None:
                nonlocal last_broadcast_mono
                now_mono = time.perf_counter()
                elapsed = max(0.0, now_mono - _started)
                eta: float | None = None
                if progress.completed_keys > 0 and progress.total_keys > progress.completed_keys:
                    rate = elapsed / float(progress.completed_keys)
                    eta = rate * float(progress.total_keys - progress.completed_keys)
                elif progress.total_keys > 0 and progress.completed_keys >= progress.total_keys:
                    eta = 0.0

                rec = self._update_record(
                    _job_id,
                    status=JobStatus.RUNNING,
                    current_key=progress.current_key or None,
                    completed_keys=progress.completed_keys,
                    total_keys=progress.total_keys,
                    percent=progress.percent,
                    eta_seconds=eta,
                )
                is_edge_event = progress.completed_keys <= 1 or (
                    progress.total_keys > 0 and progress.completed_keys >= progress.total_keys
                )
                if rec is not None and (is_edge_event or (now_mono - last_broadcast_mono) >= 0.08):
                    last_broadcast_mono = now_mono
                    self._broadcast(_job_id, _snapshot_event(rec), close=False)

            try:
                result = run_merge(
                    recipe,
                    settings=self.settings,
                    job_id=job_id,
                    cancel_event=cancel_event,
                    progress_callback=_on_progress,
                )
                prev_total = (self.get_job(job_id) or record).total_keys
                final_rec = self._update_record(
                    job_id,
                    status=JobStatus.SUCCEEDED,
                    output_path=str(result.output_path),
                    completed_keys=result.keys_written,
                    total_keys=max(result.keys_written, prev_total),
                    percent=100.0,
                    eta_seconds=0.0,
                    finished_at=datetime.now(UTC),
                )
                if final_rec is not None:
                    done_ev = _snapshot_event(final_rec, "Merge succeeded.")
                    self._broadcast(job_id, done_ev, close=True)
            except CancelledError as exc:
                final_rec = self._update_record(
                    job_id,
                    status=JobStatus.CANCELLED,
                    error=str(exc),
                    finished_at=datetime.now(UTC),
                )
                if final_rec is not None:
                    self._broadcast(job_id, _snapshot_event(final_rec, str(exc)), close=True)
            except Exception as exc:
                logger.exception("Merge job %s failed", job_id)
                final_rec = self._update_record(
                    job_id,
                    status=JobStatus.FAILED,
                    error=str(exc),
                    finished_at=datetime.now(UTC),
                )
                if final_rec is not None:
                    self._broadcast(job_id, _snapshot_event(final_rec, str(exc)), close=True)
            finally:
                with self._lock:
                    if self._active_cuda_job_id == job_id:
                        self._active_cuda_job_id = None
                    self._persist_history_locked()
                    self._cancel_events.pop(job_id, None)
