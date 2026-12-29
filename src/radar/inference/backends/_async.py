"""Cancellation-safe execution for blocking provider SDK calls."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, TypeVar

from radar.errors import InferenceError

T = TypeVar("T")


class ThreadedCallManager:
    """Run blocking calls concurrently and drain workers before shutdown."""

    def __init__(self, provider: str) -> None:
        self._provider = provider
        self._state_lock = asyncio.Lock()
        self._workers: set[asyncio.Task[Any]] = set()
        self._closed = False

    async def run(self, function: Callable[..., T], *args: Any) -> T:
        async with self._state_lock:
            if self._closed:
                raise InferenceError(f"{self._provider} backend is closed")
            worker = asyncio.create_task(asyncio.to_thread(function, *args))
            self._workers.add(worker)
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError as cancelled:
            try:
                await asyncio.shield(worker)
            except Exception as exc:
                raise cancelled from exc
            raise
        finally:
            async with self._state_lock:
                self._workers.discard(worker)

    async def close(self) -> None:
        async with self._state_lock:
            self._closed = True
            if not self._workers:
                return
            drain = asyncio.gather(*self._workers, return_exceptions=True)
            cancelled: asyncio.CancelledError | None = None
            while True:
                try:
                    results = await asyncio.shield(drain)
                    break
                except asyncio.CancelledError as exc:
                    cancelled = cancelled or exc
            if cancelled is not None:
                raise cancelled
            worker_errors = [result for result in results if isinstance(result, BaseException)]
            if worker_errors:
                raise InferenceError(
                    f"{self._provider} worker failed during backend close"
                ) from worker_errors[0]
