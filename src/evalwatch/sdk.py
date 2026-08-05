"""Client SDK: send interactions from your chatbot to an evalwatch server.

    from evalwatch.sdk import EvalWatch

    ew = EvalWatch("http://localhost:8000", app="support-bot", version="v1.3", api_key="...")

    @ew.trace(model="medium-chat")
    def answer(question: str) -> str:
        return my_llm(question)

Logging happens on a background thread in batches, so it never slows down the user's request,
and a failure to reach the server never breaks the chatbot (errors are counted, not raised).
"""

from __future__ import annotations

import atexit
import functools
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

import httpx

from evalwatch.schemas import Interaction

log = logging.getLogger("evalwatch")
F = TypeVar("F", bound=Callable[..., Any])


class EvalWatch:
    def __init__(
        self,
        base_url: str,
        app: str,
        version: str,
        api_key: str | None = None,
        batch_size: int = 50,
        flush_interval: float = 2.0,
        max_queue: int = 10_000,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.app, self.version = app, version
        headers = {"X-API-Key": api_key} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=10, transport=transport
        )
        self._q: queue.Queue[Interaction] = queue.Queue(maxsize=max_queue)
        self.batch_size, self.flush_interval = batch_size, flush_interval
        self.sent = self.dropped = self.failed = 0
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._worker = threading.Thread(target=self._run, name="evalwatch-sender", daemon=True)
        self._worker.start()
        atexit.register(self.close)

    # ------------------------------------------------------------------ public

    def log(self, prompt: str, response: str, **fields: Any) -> None:
        """Queue one interaction. Never blocks and never raises."""
        try:
            item = Interaction(app=self.app, version=self.version, prompt=prompt, response=response, **fields)
            self._idle.clear()
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1
        except Exception:  # bad field values must not break the caller
            self.dropped += 1
            log.exception("evalwatch: could not record interaction")

    def trace(self, model: str = "unknown", prompt_arg: int | str = 0) -> Callable[[F], F]:
        """Decorator: records the function's input as the prompt, its return value as the response
        and its wall-clock time as latency. The function may return a string or a dict with
        ``response`` plus any Interaction fields (context, input_tokens, ...)."""

        def deco(fn: F) -> F:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter()
                result = fn(*args, **kwargs)
                ms = (time.perf_counter() - t0) * 1000
                prompt = kwargs[prompt_arg] if isinstance(prompt_arg, str) else args[prompt_arg]
                if isinstance(result, dict):
                    extra = {k: v for k, v in result.items() if k != "response"}
                    self.log(
                        str(prompt), str(result.get("response", "")), model=model, latency_ms=ms, **extra
                    )
                else:
                    self.log(str(prompt), str(result), model=model, latency_ms=ms)
                return result

            return wrapper  # type: ignore[return-value]

        return deco

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until everything queued so far has been sent (or given up on)."""
        return self._idle.wait(timeout)

    def close(self) -> None:
        if not self._stop.is_set():
            self.flush(5)
            self._stop.set()
            self._worker.join(timeout=5)
            self._http.close()

    # ------------------------------------------------------------------ internals

    def _run(self) -> None:
        while not self._stop.is_set():
            batch: list[Interaction] = []
            deadline = time.monotonic() + self.flush_interval
            while len(batch) < self.batch_size and time.monotonic() < deadline:
                try:
                    batch.append(self._q.get(timeout=0.05))
                except queue.Empty:
                    if batch or self._stop.is_set():
                        break
            if batch:
                self._send(batch)
            if self._q.empty():
                self._idle.set()

    def _send(self, batch: list[Interaction], retries: int = 3) -> None:
        payload = [i.model_dump(mode="json") for i in batch]
        delay = 0.5
        for attempt in range(retries + 1):
            try:
                r = self._http.post("/api/v1/interactions", json=payload)
                if r.status_code < 300:
                    self.sent += len(batch)
                    return
                if r.status_code < 500 and r.status_code != 429:
                    break  # a client error will not fix itself
            except httpx.HTTPError:
                pass
            if attempt < retries:
                time.sleep(delay)
                delay *= 2
        self.failed += len(batch)
        log.warning("evalwatch: dropped a batch of %d interactions", len(batch))
