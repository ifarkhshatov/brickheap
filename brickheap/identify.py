"""Optional part identifier: Brickognize API (https://brickognize.com).

Free and keyless; **one request = one crop** (no batch). Measured 2026-12-20:
~0.1 s per request, ~15 requests/s sustained with 4–8 workers and a retry on
HTTP 429 (the response carries ``retry-after``).

Terms of service: personal, non-commercial use; uploaded images are licensed to
the service (incl. training ML models). This connector is optional — the
matcher itself never calls it.

Stdlib only (urllib + threads).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

API_URL = "https://api.brickognize.com/predict/parts/"
USER_AGENT = "brickheap/0.1 (+https://github.com/ifarkhshatov/brickheap)"


class BrickognizeError(RuntimeError):
    pass


def _multipart(field: str, filename: str, content: bytes, content_type: str = "image/png"):
    boundary = "----brickheap" + uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    return head + content + tail, boundary


class BrickognizeClient:
    """Identify one part per crop. Thread-safe, with an in-memory crop cache."""

    def __init__(self, url: str = API_URL, workers: int = 4, retries: int = 3,
                 timeout: float = 60.0):
        self.url = url
        self.workers = max(1, int(workers))
        self.retries = int(retries)
        self.timeout = timeout
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()

    # -- one request -----------------------------------------------------
    def _request(self, png: bytes) -> dict:
        body, boundary = _multipart("query_image", "crop.png", png)
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(
                self.url, data=body, method="POST",
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "User-Agent": USER_AGENT,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 429:
                    # the API sends retry-after (seconds) and x-retry-in (ms)
                    try:
                        wait = float(exc.headers.get("retry-after", 1))
                    except (TypeError, ValueError):
                        wait = 1.0
                    time.sleep(max(0.2, min(wait, 10.0)))
                    continue
                if exc.code in (500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise BrickognizeError(f"Brickognize HTTP {exc.code}: {exc.reason}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise BrickognizeError(f"Brickognize request failed: {exc}") from exc
        raise BrickognizeError(f"Brickognize gave up after {self.retries + 1} attempts: {last_err}")

    # -- cached single crop ----------------------------------------------
    def identify_png(self, png: bytes) -> dict:
        key = hashlib.sha1(png).hexdigest()
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        result = self._request(png)
        with self._lock:
            self._cache[key] = result
        return result

    # -- many crops --------------------------------------------------------
    def identify_many(self, crops: list[bytes]) -> list[dict | Exception]:
        """Identify all crops concurrently. Returns a list aligned with ``crops``;
        failed items are ``BrickognizeError`` instances (not raised)."""
        if not crops:
            return []

        def job(png: bytes):
            try:
                return self.identify_png(png)
            except Exception as exc:  # noqa: BLE001 - returned to the caller
                return exc

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(job, crops))
