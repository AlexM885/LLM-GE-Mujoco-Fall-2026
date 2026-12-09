"""Bounded client for the repository's existing local LLM HTTP server."""

import json
import math
import threading
import time
import urllib.error
import urllib.request

from agentic_loop.config import AgenticConfig


class ServerUnavailable(RuntimeError):
    """Raised when the configured local server does not recover in time."""


class LocalLLMClient:
    def __init__(self, config: AgenticConfig):
        self.config = config
        self._slots = threading.BoundedSemaphore(
            config.llm.max_concurrent_requests
        )

    def resolve_host(self) -> str:
        if self.config.llm.server_host.strip():
            return self.config.llm.server_host.strip()
        try:
            host = self.config.hostname_file.read_text(
                encoding="utf-8"
            ).strip()
        except OSError as exc:
            raise ServerUnavailable(
                f"Cannot read server hostname file {self.config.hostname_file}: "
                f"{exc}. Start server.sh first."
            ) from exc
        if not host:
            raise ServerUnavailable(
                f"Server hostname file {self.config.hostname_file} is empty. "
                "Start server.sh first."
            )
        return host

    def _url(self, host: str, endpoint: str) -> str:
        return f"http://{host}:{self.config.llm.server_port}{endpoint}"

    def _health_once(
        self,
        timeout_seconds: float,
    ) -> tuple[bool, str, str | None]:
        try:
            host = self.resolve_host()
            request = urllib.request.Request(
                self._url(host, self.config.llm.health_endpoint),
                method="GET",
            )
            with urllib.request.urlopen(
                request,
                timeout=max(
                    0.001,
                    min(
                        self.config.llm.request_timeout_seconds,
                        self.config.llm.health_request_timeout_seconds,
                        timeout_seconds,
                    ),
                ),
            ) as response:
                return 200 <= response.status < 300, host, None
        except (
            OSError,
            TimeoutError,
            urllib.error.URLError,
            ServerUnavailable,
        ) as exc:
            return False, "", str(exc)

    def wait_until_healthy(
        self,
        report: bool = True,
        max_wait_seconds: float | None = None,
    ) -> str:
        wait_seconds = self.config.llm.health_retry_seconds
        if max_wait_seconds is not None:
            wait_seconds = min(wait_seconds, max_wait_seconds)
        deadline = time.monotonic() + wait_seconds
        last_error = "no health response"
        first_attempt = True
        while first_attempt or time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0 and not first_attempt:
                break
            first_attempt = False
            healthy, host, error = self._health_once(
                max(0.001, remaining)
            )
            if healthy:
                if report:
                    print(
                        f"LLM health check: ready at "
                        f"{self._url(host, self.config.llm.health_endpoint)}",
                        flush=True,
                    )
                return host
            last_error = error or "health endpoint returned a non-success status"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(
                self.config.llm.health_check_interval_seconds,
                remaining,
            ))
        message = (
            f"Local LLM server did not become healthy within "
            f"{wait_seconds:g} seconds "
            f"(last error: {last_error}). Start server.sh first."
        )
        if report:
            print(f"LLM health check: failed: {message}", flush=True)
        raise ServerUnavailable(message)

    def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_elapsed_seconds: float | None = None,
    ) -> tuple[str, dict]:
        if model not in self.config.llm.available_models:
            raise ValueError(f"Unsupported local model alias: {model}")
        wait_limit = self.config.llm.request_timeout_seconds
        if max_elapsed_seconds is not None:
            wait_limit = min(wait_limit, max_elapsed_seconds)
        if wait_limit <= 0 or not self._slots.acquire(timeout=wait_limit):
            raise ServerUnavailable("Timed out waiting for a client request slot.")
        try:
            deadline = (
                None
                if max_elapsed_seconds is None
                else time.monotonic() + max_elapsed_seconds
            )
            return self._generate(prompt, temperature, deadline)
        finally:
            self._slots.release()

    def _request(
        self,
        prompt: str,
        temperature: float,
        deadline: float | None,
    ) -> tuple[str, dict]:
        host = self.resolve_host()
        payload = {
            "prompt": prompt,
            "max_new_tokens": self.config.llm.max_new_tokens,
            "top_p": self.config.llm.default_top_p,
            "temperature": temperature,
        }
        timeout = self.config.llm.request_timeout_seconds
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise ServerUnavailable("No configured request budget remains.")
        request = urllib.request.Request(
            self._url(host, self.config.llm.generate_endpoint),
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            result = json.loads(response.read())
        if not isinstance(result, dict):
            raise ValueError("Local LLM server response must be a JSON object.")
        text = result.get("generated_text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Local LLM server returned no generated_text.")
        elapsed = time.monotonic() - started
        reported_seconds = result.get("response_time_sec")
        estimated_server_seconds = (
            isinstance(reported_seconds, bool)
            or not isinstance(reported_seconds, (int, float))
        )
        server_seconds = (
            float(reported_seconds)
            if not estimated_server_seconds
            else elapsed
        )
        if not math.isfinite(server_seconds) or server_seconds < 0:
            raise ValueError(
                "Local LLM server returned invalid response_time_sec."
            )
        ratio = self.config.llm.chars_per_token_estimate
        prompt_tokens = math.ceil(len(prompt) / ratio)
        completion_tokens = math.ceil(len(text) / ratio)
        return text, {
            "tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_estimate": prompt_tokens,
            "completion_tokens_estimate": completion_tokens,
            "token_count_is_estimated": True,
            "server_seconds": server_seconds,
            "server_seconds_is_estimated": estimated_server_seconds,
            "batch_size": result.get("batch_size"),
            "server_host": host,
        }

    def _generate(
        self,
        prompt: str,
        temperature: float,
        deadline: float | None,
    ) -> tuple[str, dict]:
        last_error = "request failed"
        for attempt in range(self.config.llm.retries + 1):
            if deadline is not None and time.monotonic() >= deadline:
                raise ServerUnavailable(
                    f"Generation budget expired before request completed: {last_error}"
                )
            try:
                return self._request(prompt, temperature, deadline)
            except (
                OSError,
                TimeoutError,
                urllib.error.URLError,
                ValueError,
            ) as exc:
                last_error = str(exc)
                if attempt < self.config.llm.retries:
                    print(
                        f"LLM request failed ({attempt + 1}/"
                        f"{self.config.llm.retries + 1}): {last_error}; "
                        "retrying after configured backoff",
                        flush=True,
                    )
                    backoff = self.config.llm.retry_backoff_seconds
                    if deadline is not None:
                        backoff = min(
                            backoff,
                            max(0.0, deadline - time.monotonic()),
                        )
                    time.sleep(backoff)

        print(
            "LLM server unavailable after request retries; waiting for "
            "server recovery.",
            flush=True,
        )
        remaining = (
            None
            if deadline is None
            else max(0.0, deadline - time.monotonic())
        )
        host = self.wait_until_healthy(max_wait_seconds=remaining)
        try:
            return self._request(prompt, temperature, deadline)
        except (
            OSError,
            TimeoutError,
            urllib.error.URLError,
            ValueError,
        ) as exc:
            raise ServerUnavailable(
                f"Server at {host} recovered its health endpoint but generation "
                f"still failed: {exc}"
            ) from exc
