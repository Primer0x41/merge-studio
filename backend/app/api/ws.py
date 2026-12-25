"""WebSocket streaming endpoint for live merge job progress."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.jobs.manager import JobManager
from app.schemas.jobs import JobStatus

ws_router = APIRouter()

_TERMINAL_STATUSES: frozenset[JobStatus] = frozenset(
    {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}
)


@ws_router.websocket("/ws/jobs/{job_id}")
async def job_progress_ws(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    manager: JobManager = websocket.app.state.job_manager
    loop = asyncio.get_running_loop()

    try:
        event_queue, initial_event = manager.subscribe(job_id, loop)
    except KeyError:
        await websocket.send_json({"error": f"Job '{job_id}' not found.", "job_id": job_id})
        await websocket.close(code=4404)
        return

    try:
        await websocket.send_json(initial_event.model_dump(mode="json"))
        if initial_event.status in _TERMINAL_STATUSES:
            await websocket.close(code=1000)
            return

        while True:
            event = await event_queue.get()
            if event is None:
                await websocket.close(code=1000)
                return
            await websocket.send_json(event.model_dump(mode="json"))
            if event.status in _TERMINAL_STATUSES:
                await websocket.close(code=1000)
                return
    except WebSocketDisconnect:
        return
    finally:
        manager.unsubscribe(job_id, event_queue)
