"""Stand-ins for N5.1's CPU tests: a small OpenAI-compatible chat server that answers PubMedQA-shaped prompts with
the answer JSON, and a synthetic question set in PQA-L's slim format. Every answer and number is a stand-in.

The server picks a label from a hash of the question and the served model, so two precisions of one model agree on
most questions and disagree on a few; it can drop requests (HTTP 500) or answer with broken JSON on purpose. Run it
in its own process with `python tests/n51_support.py --port N --model M [--fail-every K] [--bad-json-every K]`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

from aiohttp import web

LABELS = ("yes", "no", "maybe")


def synthetic_rows(n: int = 30) -> list[dict]:
    """PQA-L slim rows (pubid, question, contexts, final_decision), labels in PQA-L's rough shares."""
    rows = []
    for i in range(n):
        label = "yes" if i % 10 < 5 else ("no" if i % 10 < 8 else "maybe")
        rows.append({"pubid": 10_000 + i, "question": f"Does treatment {i} help?",
                     "contexts": [f"Study {i} enrolled patients.", f"Outcome {i} improved.", "Limits apply."],
                     "final_decision": label})
    return rows


def pick(question: str, model: str, truth_share: int = 70) -> str:
    """A label for a question: the 'truth' for most questions (by hash), the same for every precision of a model
    except on questions whose hash with the model name falls in a small band."""
    h = int(hashlib.sha256(question.encode()).hexdigest(), 16)
    m = int(hashlib.sha256((question + model).encode()).hexdigest(), 16)
    base = LABELS[h % 3]
    return LABELS[(h + 1) % 3] if m % 100 < 8 else base


def app(model: str, fail_every: int = 0, bad_json_every: int = 0, seen: list | None = None,
        die_after: int = 0) -> web.Application:
    state = {"n": 0}

    async def models(_request):
        return web.json_response({"object": "list", "data": [{"id": model, "object": "model"}]})

    async def chat(request):
        state["n"] += 1
        n = state["n"]
        if die_after and n > die_after:
            os._exit(3)                       # an engine that dies mid-run
        body = await request.json()
        if seen is not None:
            seen.append(body)
        if fail_every and n % fail_every == 0:
            return web.json_response({"error": {"message": "stand-in failure"}}, status=500)
        prompt = body["messages"][-1]["content"]
        q = re.search(r"Question: (.*)", prompt)
        label = pick(q.group(1) if q else prompt, body.get("model", model))
        text = ("{not json" if bad_json_every and n % bad_json_every == 0 else
                json.dumps({"label": label, "answer": "The sentences say so.", "citations": [1, 2]}))
        return web.json_response({"id": f"sb-{n}", "object": "chat.completion", "model": body.get("model", model),
                                  "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                               "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": 24,
                                            "total_tokens": len(prompt.split()) + 24}})

    a = web.Application()
    a.router.add_get("/v1/models", models)
    a.router.add_get("/health", models)
    a.router.add_post("/v1/chat/completions", chat)
    return a


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fail-every", type=int, default=0)
    ap.add_argument("--bad-json-every", type=int, default=0)
    ap.add_argument("--die-after", type=int, default=0)
    a, _rest = ap.parse_known_args(argv)        # a stand-in for vLLM: its other flags are ignored
    web.run_app(app(a.model, a.fail_every, a.bad_json_every, die_after=a.die_after), host=a.host, port=a.port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------- a filled plan and its prereg (for guard tests)

def base_prereg() -> str:
    """The committed docs/prereg.md without the N5.1 amendment (and anything after it): what the amendment is
    appended to."""
    from pathlib import Path

    from ibench import prereg

    text = (Path(__file__).resolve().parents[1] / "docs" / "prereg.md").read_text()
    i = text.find("\n" + prereg.N51_AMENDMENT + "\n")
    return text if i < 0 else text[:i].rstrip("\n") + "\n"


def filled_plan(tmp, *, prereg_base: str | None = None, change=None, sessions=None, before=None):
    """A copy of the built-in N5.1 plan with `owner:` set to the proposal, a repo whose docs/prereg.md is the
    committed prereg plus the amendment written from it, and the plan pinned to that file; `change(raw)` is applied
    to the plan last, after the amendment and the pin.
    Returns (plan_path, repo_root)."""
    from pathlib import Path

    import yaml

    from ibench import n51, prereg

    raw = yaml.safe_load((n51.PLAN_DIR / "n51.yaml").read_text())
    raw["owner"] = json.loads(json.dumps(raw["proposal"]))
    if sessions is not None:
        raw["owner"]["kaggle"]["sessions"] = sessions
        raw["owner"]["kaggle"]["order"] = sorted(sessions)
    if before is not None:                 # before the amendment: part of what the owner answered
        before(raw)
    plan_path = Path(tmp) / "n51.yaml"
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    plan = n51.load_plan(plan_path)
    d = n51.decisions(plan, "owner")
    repo = Path(tmp) / "repo"
    (repo / "docs").mkdir(parents=True, exist_ok=True)
    base = prereg_base if prereg_base is not None else base_prereg()
    text = base.rstrip("\n") + "\n\n" + n51.amendment_text(plan, d)
    (repo / "docs" / "prereg.md").write_text(text)
    raw["prereg_sha256"] = hashlib.sha256(prereg.prereg_through(text, prereg.N51_AMENDMENT).encode()).hexdigest()
    if change is not None:                 # after the amendment is written: a change the prereg does not know
        change(raw)
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return plan_path, repo


# ---------------------------------------------------------------- a vLLM stand-in for `ibench quality run`

SUPPORT = __file__


def config_line(spec) -> str:
    """The config line vLLM 0.34 prints at start (shape as tests/n31_session.py), built from the engine spec."""
    from ibench import server

    q = server.PRECISION_QUANTIZATION[spec.precision]
    logged = {"awq": "awq_marlin", "gptq": "gptq_marlin"}.get(q, q)
    return ("INFO 01-02 00:00:00 core.py:1] Initializing a V1 LLM engine (v0.34.0-standin) with config: "
            f"model={spec.model!r}, speculative_config=None, revision={spec.revision}, dtype=torch.float16, "
            f"tensor_parallel_size={spec.tp_size}, quantization={logged}, "
            f"enable_prefix_caching={spec.prefix_cache}, enable_chunked_prefill=True")


def standin_class(fail_every: int = 0, bad_json_every: int = 0, die: bool = False, die_after: int = 0):
    """An EngineServer that launches this file's chat server in place of vLLM, after printing vLLM's config line."""
    import shlex

    from ibench.server import EngineServer

    class Standin(EngineServer):
        def __init__(self, spec, log_path, *a, **k):
            super().__init__(spec, log_path, *a, **k)
            serve = [sys.executable, SUPPORT, "--port", str(spec.port), "--model", spec.model,
                     "--fail-every", str(fail_every), "--bad-json-every", str(bad_json_every), "--die-after", str(die_after)]
            body = f"printf '%s\\n' {shlex.quote(config_line(spec))}; "
            body += "exit 3" if die else f"exec {shlex.join(serve)}"   # die: before it is ever healthy
            self.command = ["sh", "-c", body]

        def start(self):
            url = super().start()
            self.version = "0.34.0-standin"
            return url

    return Standin


def t4s(use=None):
    from ibench import gpu

    n = use or 1
    return gpu.GpuInfo("Tesla T4", n, "580.00-standin", "13.0", indices=tuple(range(n)), host_count=2)
