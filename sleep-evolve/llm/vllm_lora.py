"""Runtime LoRA adapter loading on the vLLM server (infra/modal_vllm.py with SERVE_RUNTIME_LORA=1).

vLLM's OpenAI server exposes two admin endpoints when started with --enable-lora and
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True:
    POST /v1/load_lora_adapter    {"lora_name": <id>, "lora_path": <dir inside the server>}
    POST /v1/unload_lora_adapter  {"lora_name": <id>}
A loaded adapter is then an ordinary model name on /v1/chat/completions, so the agent switches to
it with LLMClient.with_model(<id>): every completion still goes through LLMClient and the Budget.

These are admin calls, not LLM calls: they cost no tokens and are never charged. Stdlib only (this
module must not import openai; llm/client.py is the only one that may).

Volume freshness: infra/modal_train.py commits the adapter to the sleep-evolve-adapters volume; the
serving container reloads that volume periodically (SERVE_LORA_RELOAD_S), so a load right after a
training can 404 until the next reload. `load` therefore retries for up to `retries * retry_wait_s`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable
from urllib import error as urlerror
from urllib import request as urlrequest

ADAPTER_ROOT = "/adapters"  # mount point of the sleep-evolve-adapters volume in infra/modal_vllm.py


class AdapterLoadError(RuntimeError):
    pass


def server_root(base_url: str) -> str:
    """https://host/v1 -> https://host (admin endpoints live under /v1 themselves)."""
    u = base_url.rstrip("/")
    return u[: -len("/v1")] if u.endswith("/v1") else u


class VLLMAdapterLoader:
    def __init__(self, base_url: str, api_key: str, *, adapter_root: str = ADAPTER_ROOT, retries: int = 6,
                 retry_wait_s: float = 15.0, timeout_s: float = 120.0,
                 sleep_fn: Callable[[float], None] = time.sleep, opener: Callable | None = None):
        self.root = server_root(base_url)
        self._key = api_key
        self.adapter_root = adapter_root.rstrip("/")
        self.retries = retries
        self.retry_wait_s = retry_wait_s
        self.timeout_s = timeout_s
        self._sleep = sleep_fn
        self._open = opener or urlrequest.urlopen

    @classmethod
    def from_env(cls, **kw) -> "VLLMAdapterLoader":
        missing = [k for k in ("LLM_BASE_URL", "LLM_API_KEY") if not os.environ.get(k)]
        if missing:
            raise RuntimeError(f"missing env vars for adapter loading: {', '.join(missing)}")
        return cls(os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"], **kw)

    def _post(self, path: str, body: dict) -> tuple[int, str]:
        req = urlrequest.Request(f"{self.root}{path}", data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        try:
            with self._open(req, timeout=self.timeout_s) as resp:
                return int(getattr(resp, "status", 200)), resp.read().decode("utf-8", "replace")
        except urlerror.HTTPError as e:
            return int(e.code), e.read().decode("utf-8", "replace") if e.fp else str(e)
        except (urlerror.URLError, TimeoutError, ConnectionError) as e:
            return 0, str(e)

    def load(self, adapter_id: str) -> None:
        """Load /adapters/<id> under the name <id>; already loaded counts as success."""
        body = {"lora_name": adapter_id, "lora_path": f"{self.adapter_root}/{adapter_id}"}
        last = ""
        for attempt in range(self.retries + 1):
            status, text = self._post("/v1/load_lora_adapter", body)
            if 200 <= status < 300 or "already been loaded" in text:
                return
            if status in (401, 403):
                raise AdapterLoadError(f"load_lora_adapter refused (HTTP {status}): {text[:300]}")
            last = f"HTTP {status}: {text[:300]}"
            if attempt < self.retries:
                self._sleep(self.retry_wait_s)
        raise AdapterLoadError(f"could not load adapter {adapter_id!r}: {last}")

    def unload(self, adapter_id: str) -> None:
        """Best effort: free the adapter slot (rejected / rolled-back adapters). Never raises."""
        self._post("/v1/unload_lora_adapter", {"lora_name": adapter_id})


__all__ = ["ADAPTER_ROOT", "AdapterLoadError", "VLLMAdapterLoader", "server_root"]
