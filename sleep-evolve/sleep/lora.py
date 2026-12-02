"""In-run LoRA learning for the Qwen + LoRA track: sleep trains an adapter on the run's own validated
discoveries and hot-swaps it in for later agent steps, only after it wins a paired A/B.

Enabled per policy with FullSleep(lora_train=True, lora={...}) (keys: LORA_DEFAULTS). Each sleep of an
eligible depth (`train_on`, cadence `every_k_sleeps`, `min_steps_between`, at most `max_trainings` per
run) runs ONE training event:

  1. collect examples (sleep/trainer.py collect_examples: verified memory items, dream-derived ones
     included, plus the run's best distinct valid programs); fewer than `min_examples` -> skip
  2. training tokens = sum over examples of (proxy tokens of every message + per-message overhead)
     x epochs (`training_tokens`; harness/context.py count_tokens = ceil(utf8 bytes / 3) as the
     documented proxy for the Qwen tokenizer, which it over-counts on code: conservative).
     Budget.check_training (BudgetExhausted if nothing remains); a job whose tokens do not fit in
     `remaining - min_budget_tokens` is skipped (reason "low_budget")
  3. launch through the LoraTrainer protocol (train(spec) -> {adapter_id, train_loss, gpu_seconds,
     train_tokens?}); GPU seconds and estimated dollars (harness/cost.py gpu_dollars) are recorded
     separately from tokens
  4. charge the tokens: Budget.charge_training(role="sleep") — the trainer's own count if it reports
     one, else the proxy. An overshoot raises BudgetExhausted and the adapter is discarded
  5. trainer.publish(adapter_id) makes it servable (vLLM runtime load, llm/vllm_lora.py), and it is
     registered in a CheckpointRegistry
  6. paired A/B on agent proposals: for `ab_pairs` parents (the run's best distinct valid programs),
     the CURRENT agent model (base or champion adapter) and the candidate each propose one program
     from the same agent prompt (the loop's `propose` hook: identical prompt format to an agent step,
     LLM calls role "sleep" through LLMClient + Budget); both are evaluated through the bound,
     sleep-tagged evaluator (EvalBudget, sleep role). wins = pairs where the candidate scored higher
     (invalid = -inf, ties within `ab_rel_tol` count for neither)
  7. promotion through the registry: control win-rate and candidate win-rate are recorded as evals
     and CheckpointRegistry.promote_if_better(min_delta=promote_min_delta) decides (default: promote
     iff wins > losses). The base model is registered as the first champion, so rollback can always
     return to it. Promoted -> `agent_model` = adapter id, which the loop applies with
     LLMClient.with_model(adapter_id) from the next agent step; rejected -> trainer.unload.

Rollback: `rollback_window` agent steps after a promotion, the agent's valid-program rate on the
adapter is compared with the same number of steps before it; a drop of more than
`rollback_valid_drop` rolls back to the previous champion, ultimately the base model (an explicit
champion stack + CheckpointRegistry.restore; CheckpointRegistry.rollback is not used because it
re-picks the most recently registered retired adapter, i.e. the one just rolled back from).
`rollback(reason, step)` forces one.

Every event is logged in the sleep line's details["lora"] (history.jsonl); per-run totals are in
summary.metrics["lora"] (`summary()`), which also covers an event cut short by BudgetExhausted.

No Tinker paths. Nothing here imports modal at module load; ModalLoraTrainer imports it lazily.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Callable, Protocol, runtime_checkable

from harness.budget import BudgetExhausted
from harness.context import count_tokens
from harness.cost import gpu_dollars
from harness.evals import EvalExhausted
from sleep.trainer import CheckpointRegistry, TrainingExample, build_training_spec, collect_examples

LORA_DEFAULTS: dict[str, Any] = {
    "base_model": "Qwen/Qwen3-8B",   # registry id of the base when the client reports no model (mock)
    "trainer": "modal",              # modal | mock (or inject: FullSleep.lora.trainer = <LoraTrainer>)
    "train_on": ["nrem_rem"],        # sleep depths that may train: forget | nrem | nrem_rem
    "every_k_sleeps": 1,             # train on every k-th eligible sleep
    "min_steps_between": 10,         # agent steps between two trainings
    "max_trainings": 2,              # training jobs per run (attempts, failed ones included)
    "min_examples": 4,               # skip below this many examples
    "max_examples": 32, "best_k": 5, "include_dreams": True,
    "lora_rank": 8, "epochs": 1, "lr": 1e-4, "max_len": 4096,
    "message_overhead_tokens": 4,    # chat-template tokens per message added to the proxy count
    "min_budget_tokens": 16384,      # skip a job that would leave less than this much budget
    "ab_pairs": 2,                   # paired A/B proposals (each: 2 sleep LLM calls + <= 2 evals)
    "ab_rel_tol": 1e-9,
    "promote_min_delta": 0.0,        # candidate win-rate must beat control win-rate by more than this
    "rollback": True, "rollback_window": 5, "rollback_valid_drop": 0.3,
    "registry_path": None,           # JSON CheckpointRegistry; None = in memory (per run)
    "adapter_prefix": "se",
    "train_gpu": "L40S:1",           # for dollars (harness/cost.py GPU_HOURLY_USD); = TRAIN_GPU on Modal
    "modal_app": "sleep-evolve-train", "modal_function": "train",
}
TRAIN_DEPTHS = ("forget", "nrem", "nrem_rem")


# ---- trainer interface ------------------------------------------------------------------------

@runtime_checkable
class LoraTrainer(Protocol):
    """Small trainer interface. train() runs a job and returns at least {"adapter_id"}; optional
    "train_loss", "gpu_seconds" (billed GPU time), "train_tokens" (exact count if known), "dollars".
    publish() makes the adapter servable under its id; unload() frees it (best effort)."""

    def train(self, spec: dict) -> dict: ...

    def publish(self, adapter_id: str) -> None: ...

    def unload(self, adapter_id: str) -> None: ...


class MockLoraTrainer:
    """Offline trainer: no GPU, no network. Returns the spec's adapter id and a fixed gpu_seconds."""

    def __init__(self, gpu_seconds: float = 0.0, train_tokens: int | None = None, fail: bool = False):
        self.gpu_seconds = gpu_seconds
        self.train_tokens = train_tokens
        self.fail = fail
        self.specs: list[dict] = []
        self.published: list[str] = []
        self.unloaded: list[str] = []

    def train(self, spec: dict) -> dict:
        self.specs.append(spec)
        if self.fail:
            raise RuntimeError("mock training failure")
        out = {"adapter_id": spec["adapter_id"], "train_loss": 0.0, "gpu_seconds": self.gpu_seconds}
        if self.train_tokens is not None:
            out["train_tokens"] = self.train_tokens
        return out

    def publish(self, adapter_id: str) -> None:
        self.published.append(adapter_id)

    def unload(self, adapter_id: str) -> None:
        self.unloaded.append(adapter_id)


class ModalLoraTrainer:
    """Real trainer: infra/modal_train.py's `train` on a Modal GPU (PAID), then a runtime load into
    the vLLM server (llm/vllm_lora.py). Needs `modal deploy infra/modal_train.py` (deploying bills
    nothing; each train() call bills GPU time) and the vLLM app deployed with SERVE_RUNTIME_LORA=1.
    gpu_seconds = wall-clock of the remote call (includes cold start, which Modal also bills)."""

    def __init__(self, app_name: str = "sleep-evolve-train", function: str = "train", loader: Any = None):
        self.app_name, self.function = app_name, function
        self._loader = loader

    @property
    def loader(self):
        if self._loader is None:
            from llm.vllm_lora import VLLMAdapterLoader

            self._loader = VLLMAdapterLoader.from_env()
        return self._loader

    def train(self, spec: dict) -> dict:
        import modal  # lazy: tests and API-model runs never import it here

        fn = modal.Function.from_name(self.app_name, self.function)
        t0 = time.monotonic()
        res = fn.remote(spec)
        secs = time.monotonic() - t0
        return {"adapter_id": res.get("adapter_id", spec["adapter_id"]), "train_loss": res.get("train_loss"),
                "gpu_seconds": secs, "train_tokens": res.get("train_tokens")}

    def publish(self, adapter_id: str) -> None:
        self.loader.load(adapter_id)

    def unload(self, adapter_id: str) -> None:
        try:
            self.loader.unload(adapter_id)
        except Exception:  # pragma: no cover - best effort
            pass


def make_trainer(p: dict) -> LoraTrainer:
    name = p["trainer"]
    if name == "mock":
        return MockLoraTrainer()
    if name == "modal":
        return ModalLoraTrainer(p["modal_app"], p["modal_function"])
    raise ValueError(f"unknown lora trainer {name!r} (modal | mock, or inject a LoraTrainer)")


# ---- accounting helpers -----------------------------------------------------------------------

def training_tokens(examples: list[TrainingExample], epochs: int, message_overhead: int = 4) -> int:
    """Tokens a training job processes: (proxy tokens + overhead per message) summed, x epochs."""
    per_epoch = sum(count_tokens(str(m.get("content", ""))) + int(message_overhead)
                    for e in examples for m in e.messages)
    return per_epoch * max(1, int(epochs))


class _MemoryRegistry(CheckpointRegistry):
    """CheckpointRegistry that never touches disk (registry_path None: per-run, in memory)."""

    def __init__(self):  # noqa: D401 - no path
        self.path = None
        self._data = {"champion": None, "adapters": {}}

    def load(self) -> dict:
        return self._data

    def save(self) -> None:
        pass


def _finite(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


# ---- the learner ------------------------------------------------------------------------------

ProposeFn = Callable[[Any, dict, str], "str | None"]  # (LLMClient, parent step record, memory block) -> code


class LoraLearner:
    def __init__(self, params: dict | None = None, trainer: LoraTrainer | None = None):
        params = dict(params or {})
        unknown = set(params) - set(LORA_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown lora params: {sorted(unknown)}; known: {sorted(LORA_DEFAULTS)}")
        self.p = {**LORA_DEFAULTS, **params}
        bad = set(self.p["train_on"]) - set(TRAIN_DEPTHS)
        if bad:
            raise ValueError(f"lora.train_on must be among {TRAIN_DEPTHS}, got {sorted(bad)}")
        for k in ("every_k_sleeps", "epochs", "lora_rank"):
            if int(self.p[k]) <= 0:
                raise ValueError(f"lora.{k} must be positive")
        if self.p["trainer"] not in ("modal", "mock"):
            raise ValueError(f"lora.trainer must be modal or mock, got {self.p['trainer']!r}")
        self._trainer = trainer
        self.registry: CheckpointRegistry = (CheckpointRegistry(self.p["registry_path"]) if self.p["registry_path"]
                                             else _MemoryRegistry())
        self.llm = None
        self.propose: ProposeFn | None = None
        self.run_id = ""
        self.agent_model: str | None = None  # None = the base model; else the promoted adapter id
        self.events: list[dict] = []
        self._eligible = 0
        self._attempts = 0
        self._last_train_step: int | None = None
        self._promoted_at: int | None = None
        self._rollback_checked = True
        self._champions: list[str] = []  # promotion stack (base first); rollback pops it
        self.totals = {"trainings": 0, "promotions": 0, "rejections": 0, "rollbacks": 0, "failures": 0,
                       "train_examples": 0, "train_tokens": 0, "gpu_seconds": 0.0, "est_dollars": 0.0,
                       "ab_pairs": 0, "ab_evaluations": 0, "skipped": {}}

    # ---- wiring ---------------------------------------------------------------------------
    @property
    def trainer(self) -> LoraTrainer:
        if self._trainer is None:
            self._trainer = make_trainer(self.p)
        return self._trainer

    @trainer.setter
    def trainer(self, value: LoraTrainer) -> None:
        self._trainer = value

    def bind(self, *, llm, propose: ProposeFn, run_id: str = "") -> None:
        self.llm, self.propose, self.run_id = llm, propose, run_id or ""

    @property
    def base_id(self) -> str:
        return (getattr(self.llm, "model", None) if self.llm is not None else None) or self.p["base_model"]

    def client_for(self, model: str | None):
        """LLMClient for a registry id: the base client for the base model, else with_model(id)."""
        if model is None or model == self.base_id:
            return self.llm
        return self.llm.with_model(model)

    # ---- one sleep ------------------------------------------------------------------------
    def on_sleep(self, *, task: str, history: list[dict], store, budget, evaluator, depth: str, step: int,
                 block: str = "") -> dict:
        """Rollback check, then maybe one training event. Returns this sleep's lora log block.
        BudgetExhausted / EvalExhausted propagate (the event is still in `events`)."""
        start = len(self.events)
        self._maybe_rollback(history, step)
        if self._eligible_now(depth, step):
            self._train(task=task, history=history, store=store, budget=budget, evaluator=evaluator,
                        step=step, depth=depth, block=block)
        return {"events": self.events[start:], "agent_model": self.agent_model or self.base_id,
                "adapter_active": self.agent_model is not None}

    def _eligible_now(self, depth: str, step: int) -> bool:
        if depth not in self.p["train_on"] or self._attempts >= int(self.p["max_trainings"]):
            return False
        if self._last_train_step is not None and step - self._last_train_step < int(self.p["min_steps_between"]):
            return False
        self._eligible += 1
        return (self._eligible - 1) % int(self.p["every_k_sleeps"]) == 0

    def _skip(self, ev: dict, reason: str) -> None:
        ev.update(outcome="skipped", reason=reason)
        self.totals["skipped"][reason] = self.totals["skipped"].get(reason, 0) + 1

    def _train(self, *, task, history, store, budget, evaluator, step, depth, block) -> None:
        p = self.p
        ev: dict[str, Any] = {"event": "lora_train", "step": step, "depth": depth}
        self.events.append(ev)
        if self.llm is None or self.propose is None:
            self._skip(ev, "not_bound")
            return
        examples = collect_examples(task, store, history, max_examples=int(p["max_examples"]),
                                    best_k=int(p["best_k"]), include_dreams=bool(p["include_dreams"]))
        ev["examples"] = len(examples)
        ev["example_sources"] = {s: sum(1 for e in examples if e.source == s)
                                 for s in sorted({e.source for e in examples})}
        if len(examples) < int(p["min_examples"]):
            self._skip(ev, "too_few_examples")
            return
        tokens = training_tokens(examples, int(p["epochs"]), int(p["message_overhead_tokens"]))
        ev["train_tokens_est"] = tokens
        ev["token_count"] = "proxy: harness/context.count_tokens (utf8 bytes / 3) + overhead per message, x epochs"
        budget.check_training(tokens)  # BudgetExhausted before training if nothing remains
        if tokens > budget.remaining - int(p["min_budget_tokens"]):
            ev["budget_remaining"] = budget.remaining
            self._skip(ev, "low_budget")
            return

        digest = hashlib.sha256("|".join([self.run_id, str(step), str(len(examples))] +
                                         [e.to_jsonl() for e in examples]).encode("utf-8")).hexdigest()[:12]
        adapter_id = f"{p['adapter_prefix']}-{digest}"
        spec = build_training_spec(examples, base_model=p["base_model"], lora_rank=int(p["lora_rank"]),
                                   epochs=int(p["epochs"]), lr=float(p["lr"]), max_len=int(p["max_len"]),
                                   adapter_id=adapter_id)
        ev.update(adapter_id=adapter_id, lora_rank=spec["lora_rank"], epochs=spec["epochs"])
        self._attempts += 1
        self._last_train_step = step
        try:
            res = self.trainer.train(spec) or {}
        except Exception as e:  # a failed job never stops the run; it is logged and counted
            ev.update(outcome="train_failed", error=f"{type(e).__name__}: {e}"[:500])
            self.totals["failures"] += 1
            return
        adapter_id = str(res.get("adapter_id") or adapter_id)
        secs = _finite(res.get("gpu_seconds")) or 0.0
        dollars = _finite(res.get("dollars"))
        if dollars is None:
            dollars = gpu_dollars(p["train_gpu"], secs) or 0.0
        charged = int(res["train_tokens"]) if isinstance(res.get("train_tokens"), int) else tokens
        ev.update(adapter_id=adapter_id, train_loss=_finite(res.get("train_loss")), gpu_seconds=round(secs, 3),
                  est_dollars=round(dollars, 6), train_tokens=charged, train_gpu=p["train_gpu"])
        t = self.totals
        t["trainings"] += 1
        t["train_examples"] += len(examples)
        t["gpu_seconds"] += secs
        t["est_dollars"] += dollars
        t["train_tokens"] += charged
        try:
            budget.charge_training(charged, role="sleep", meta={"adapter_id": adapter_id, "step": step,
                                                                "examples": len(examples), "epochs": spec["epochs"]})
        except BudgetExhausted:
            ev["outcome"] = "discarded_budget"
            raise
        try:
            self.trainer.publish(adapter_id)
        except Exception as e:
            ev.update(outcome="publish_failed", error=f"{type(e).__name__}: {e}"[:500])
            t["failures"] += 1
            return
        self._ensure_base_champion()  # base first: registration order is CheckpointRegistry.rollback's order
        self.registry.register(adapter_id, base_model=p["base_model"],
                               train_meta={k: v for k, v in spec.items() if k != "examples_jsonl"})
        ev["outcome"] = "ab_incomplete"  # overwritten below unless the A/B is cut short
        ab = self._ab(adapter_id, history, evaluator, block, step)
        ev["ab"] = ab
        self._decide(ev, adapter_id, ab, history, step)

    # ---- validation and promotion ----------------------------------------------------------
    def _parents(self, history: list[dict]) -> list[dict]:
        recs = [h for h in history if h.get("event", "step") == "step" and h.get("valid") and h.get("program")
                and _finite(h.get("score")) is not None]
        recs.sort(key=lambda h: (-h["score"], h.get("step") or 0))
        out, seen = [], set()
        for h in recs:
            key = " ".join(str(h["program"]).split())
            if key not in seen:
                seen.add(key)
                out.append(h)
        return out

    def _score(self, evaluator, code: str | None) -> tuple[float, int]:
        """(score, evaluator calls); invalid / no program = -inf. EvalExhausted propagates."""
        if not code:
            return float("-inf"), 0
        try:
            r = evaluator.evaluate(code)
        except EvalExhausted:
            raise
        except Exception:
            return float("-inf"), 1
        return (float(r.score) if r.valid and math.isfinite(r.score) else float("-inf")), 1

    def _ab(self, adapter_id: str, history: list[dict], evaluator, block: str, step: int) -> dict:
        """Paired A/B: control = current agent model, treatment = candidate (module docstring, step 6)."""
        control_id = self.agent_model or self.base_id
        ctrl, treat = self.client_for(control_id), self.client_for(adapter_id)
        parents = self._parents(history)
        n = int(self.p["ab_pairs"])
        rec: dict[str, Any] = {"control": control_id, "treatment": adapter_id, "pairs": [], "wins": 0,
                               "losses": 0, "ties": 0, "evaluations": 0}
        if not parents or n <= 0:
            rec["note"] = "no valid parent program" if not parents else "ab_pairs = 0"
            return rec
        tol = float(self.p["ab_rel_tol"])
        for i in range(n):
            parent = parents[i % len(parents)]
            c_code = self.propose(ctrl, parent, block)
            t_code = self.propose(treat, parent, block)
            self.totals["ab_pairs"] += 1
            cs, ce = self._score(evaluator, c_code)
            ts, te = self._score(evaluator, t_code)
            rec["evaluations"] += ce + te
            self.totals["ab_evaluations"] += ce + te
            if ts == cs or (math.isfinite(ts) and math.isfinite(cs) and abs(ts - cs) <= tol * max(1.0, abs(cs))):
                outcome = "tie"
                rec["ties"] += 1
            elif ts > cs:
                outcome = "win"
                rec["wins"] += 1
            else:
                outcome = "loss"
                rec["losses"] += 1
            rec["pairs"].append({"parent": parent.get("program_id"), "control_score": _finite(cs),
                                 "treatment_score": _finite(ts), "outcome": outcome})
        return rec

    def _ensure_base_champion(self) -> None:
        reg = self.registry
        base = self.base_id
        if base not in reg._data["adapters"]:
            reg.register(base, base_model=base, train_meta={"base": True})
        if not self._champions:
            self._champions.append(base)

    def _decide(self, ev: dict, adapter_id: str, ab: dict, history: list[dict], step: int) -> None:
        n = len(ab["pairs"])
        if n == 0:
            ev.update(outcome="rejected", reason=ab.get("note") or "no A/B pairs")
            self.totals["rejections"] += 1
            self.trainer.unload(adapter_id)
            return
        reg = self.registry
        self._ensure_base_champion()
        control_id = ab["control"]
        reg.record_eval(control_id, ab["losses"] / n, n_runs=n, note=f"A/B control vs {adapter_id} at step {step}")
        if reg.champion() is None:
            reg.promote_if_better(control_id)  # the base becomes the first champion (rollback target)
        reg.record_eval(adapter_id, ab["wins"] / n, n_runs=n, note=f"A/B treatment vs {control_id} at step {step}")
        res = reg.promote_if_better(adapter_id, min_delta=float(self.p["promote_min_delta"]))
        ev["decision"] = res
        if res["promoted"]:
            ev["outcome"] = "promoted"
            self.totals["promotions"] += 1
            self.agent_model = adapter_id
            self._champions.append(adapter_id)
            self._promoted_at = step
            self._rollback_checked = False
        else:
            ev["outcome"] = "rejected"
            self.totals["rejections"] += 1
            self.trainer.unload(adapter_id)

    # ---- rollback ----------------------------------------------------------------------------
    def _maybe_rollback(self, history: list[dict], step: int) -> None:
        if not self.p["rollback"] or self._rollback_checked or self._promoted_at is None or self.agent_model is None:
            return
        w = int(self.p["rollback_window"])
        agent = [h for h in history if h.get("event", "step") == "step" and (h.get("step") or 0) > 0]
        after = [h for h in agent if h["step"] > self._promoted_at]
        if len(after) < w:
            return
        before = [h for h in agent if h["step"] <= self._promoted_at][-w:]
        after = after[:w]
        self._rollback_checked = True
        if not before:
            return
        rate_b = sum(1 for h in before if h.get("valid")) / len(before)
        rate_a = sum(1 for h in after if h.get("valid")) / len(after)
        if rate_b - rate_a > float(self.p["rollback_valid_drop"]):
            self.rollback(f"valid rate fell from {rate_b:.2f} to {rate_a:.2f} over {w} steps on the adapter", step)

    def rollback(self, reason: str, step: int) -> dict:
        """Restore the previous champion (ultimately the base model). Logged as an event."""
        ev: dict[str, Any] = {"event": "lora_rollback", "step": step, "from": self.agent_model, "reason": reason}
        self.events.append(ev)
        if self.agent_model is None:
            ev.update(outcome="noop", note="already on the base model")
            return ev
        self._ensure_base_champion()
        if len(self._champions) > 1:
            self._champions.pop()
        target = self._champions[-1] if self._champions else self.base_id
        res = self.registry.restore(target, reason=reason)
        old = self.agent_model
        champ = res["champion"]
        self.agent_model = None if champ in (None, self.base_id) else champ
        self._promoted_at = step if self.agent_model is not None else None
        self._rollback_checked = self.agent_model is None
        self.totals["rollbacks"] += 1
        ev.update(outcome="rolled_back", to=self.agent_model or self.base_id, registry=res)
        self.trainer.unload(old)
        return ev

    # ---- reporting ---------------------------------------------------------------------------
    def summary(self) -> dict:
        t = self.totals
        return {"trainings": t["trainings"], "training_attempts": self._attempts, "promotions": t["promotions"],
                "rejections": t["rejections"], "rollbacks": t["rollbacks"], "failures": t["failures"],
                "skipped": dict(t["skipped"]), "train_examples": t["train_examples"],
                "train_tokens": t["train_tokens"], "gpu_seconds": round(t["gpu_seconds"], 3),
                "est_dollars": round(t["est_dollars"], 6), "ab_pairs": t["ab_pairs"],
                "ab_evaluations": t["ab_evaluations"], "base_model": self.base_id,
                "final_agent_model": self.agent_model or self.base_id, "train_gpu": self.p["train_gpu"],
                "token_count": "proxy (utf8 bytes / 3 + per-message overhead) x epochs, charged to the sleep role",
                "events": list(self.events)}


__all__ = ["LORA_DEFAULTS", "LoraLearner", "LoraTrainer", "MockLoraTrainer", "ModalLoraTrainer", "make_trainer",
           "training_tokens"]
