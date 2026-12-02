"""Optional: serve an open-weight model on Modal with vLLM's OpenAI-compatible server.

The model, GPU, vLLM version, and context length come from the `serve:` section of a
run config (default configs/example.yaml; override the path with SERVE_CONFIG). Set
SERVE_MODEL to override just the model.

One-time secret (the server's API key):
    uv run modal secret create sleep-evolve-vllm VLLM_API_KEY=<random string>
Deploy:
    uv run modal deploy infra/modal_vllm.py
Then point the harness at it:
    LLM_BASE_URL=https://<workspace>--sleep-evolve-vllm-serve.modal.run/v1
    LLM_API_KEY=<same random string>
    LLM_MODEL=<serve.model>

Serving a trained adapter: set SERVE_LORA to the adapter_id trained by
infra/modal_train.py (mounted from the sleep-evolve-adapters volume) and redeploy.
The adapter is then reachable as LLM_MODEL=<adapter_id>; the base model still
answers at its own name, so both stay available for champion/challenger runs.
    SERVE_LORA=se-a1b2c3d4 uv run modal deploy infra/modal_vllm.py

Runtime adapter loading (Qwen + LoRA track, sleep/lora.py): SERVE_RUNTIME_LORA=1 starts vLLM with
--enable-lora and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True, so adapters trained during a run are loaded
WITHOUT a redeploy via POST /v1/load_lora_adapter (llm/vllm_lora.py). The serving container reloads
the adapters volume every SERVE_LORA_RELOAD_S seconds (default 30) to see newly committed adapters,
and is pinned to one container (runtime-loaded adapters live in that one vLLM process).
    SERVE_CONFIG=configs/lora_qwen.yaml SERVE_RUNTIME_LORA=1 uv run modal deploy infra/modal_vllm.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "sleep-evolve-vllm"
PORT = 8000
MINUTES = 60

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from harness.config import load_config

    _cfg_path = os.environ.get("SERVE_CONFIG", str(Path(__file__).resolve().parents[1] / "configs" / "example.yaml"))
    _serve = load_config(_cfg_path).serve
    SERVE = {
        "SERVE_MODEL": os.environ.get("SERVE_MODEL", _serve.model),
        "SERVE_GPU": _serve.gpu,
        "SERVE_VLLM_VERSION": _serve.vllm_version,
        "SERVE_MAX_MODEL_LEN": str(_serve.max_model_len),
        # adapter_id of a promoted LoRA checkpoint on the sleep-evolve-adapters
        # volume, or empty. Multiple: "id1,id2".
        "SERVE_LORA": os.environ.get("SERVE_LORA", ""),
        # "1": runtime LoRA loading (see the module docstring); seconds between adapter-volume reloads
        "SERVE_RUNTIME_LORA": os.environ.get("SERVE_RUNTIME_LORA", ""),
        "SERVE_LORA_RELOAD_S": os.environ.get("SERVE_LORA_RELOAD_S", "30"),
    }
else:  # inside the container: values were baked into the image env at deploy time
    SERVE = {k: os.environ[k] for k in ("SERVE_MODEL", "SERVE_GPU", "SERVE_VLLM_VERSION", "SERVE_MAX_MODEL_LEN", "SERVE_LORA")}
    SERVE.update({k: os.environ.get(k, d) for k, d in (("SERVE_RUNTIME_LORA", ""), ("SERVE_LORA_RELOAD_S", "30"))})
RUNTIME_LORA = SERVE["SERVE_RUNTIME_LORA"] == "1"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={SERVE['SERVE_VLLM_VERSION']}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", **SERVE})
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
# Trained LoRA checkpoints written by infra/modal_train.py (read-only here).
adapters_volume = modal.Volume.from_name("sleep-evolve-adapters", create_if_missing=True)


@app.function(
    image=image,
    gpu=SERVE["SERVE_GPU"],
    scaledown_window=15 * MINUTES,
    timeout=24 * 60 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache,
             "/adapters": adapters_volume},
    secrets=[modal.Secret.from_name("sleep-evolve-vllm")],
    max_containers=1 if RUNTIME_LORA else None,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=20 * MINUTES)
def serve():
    model = os.environ["SERVE_MODEL"]
    cmd = [
        "vllm", "serve", model,
        "--served-model-name", model,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--api-key", os.environ["VLLM_API_KEY"],
        "--max-model-len", os.environ["SERVE_MAX_MODEL_LEN"],
    ]
    lora_ids = [a.strip() for a in os.environ.get("SERVE_LORA", "").split(",") if a.strip()]
    if lora_ids:
        cmd += [
            "--enable-lora",
            "--lora-modules",
            *[f"{a}=/adapters/{a}" for a in lora_ids],
        ]
    env = None
    if RUNTIME_LORA:
        if not lora_ids:
            cmd.append("--enable-lora")
        env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
        _start_adapter_reloader(float(os.environ.get("SERVE_LORA_RELOAD_S", "30")))
    subprocess.Popen(cmd, env=env)


def _start_adapter_reloader(every_s: float) -> None:
    """Background thread: reload the adapters volume so adapters committed by modal_train.py after
    this container started become visible to /v1/load_lora_adapter. Reload errors are ignored
    (e.g. a file still open); the next tick retries."""
    import threading
    import time

    def loop():
        while True:
            time.sleep(max(5.0, every_s))
            try:
                adapters_volume.reload()
            except Exception as e:  # noqa: BLE001 - keep serving whatever happens
                print(f"adapters volume reload failed: {e}", flush=True)

    threading.Thread(target=loop, daemon=True).start()
