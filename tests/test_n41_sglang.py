"""N4.1, first slice (CPU): SGLang's launch command, its reserved flags, and the refusal of every measured SGLang run
until N4.1's prereg amendment 3 is filled and its sweep plan exists. The flags are SGLang v1.0.0's (spec.md, "SGLang
on a T4"); every setting ibench records is explicit on the command line, never left to an SGLang default (L-9, L-14)."""
from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

import pytest

from ibench import cli, server
from ibench.prereg import N41_AMENDMENT, N41_SLOTS, n41_prereg_unfilled
from ibench.server import EngineSpec, engine_command

ROOT = Path(__file__).resolve().parents[1]
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _spec(**kw) -> EngineSpec:
    base = {"engine": "sglang", "model": MODEL, "revision": REV, "port": 8123, "max_model_len": 4096,
            "gpu_memory_utilization": 0.85}
    base.update(kw)
    return EngineSpec(**base)


def test_the_sglang_command_makes_every_recorded_setting_explicit():
    assert engine_command(_spec()) == [
        sys.executable, "-m", "sglang.launch_server", "--model-path", MODEL, "--served-model-name", MODEL,
        "--host", "127.0.0.1", "--port", "8123", "--tp-size", "1", "--dtype", "float16",
        "--sampling-defaults", "openai", "--attention-backend", "triton", "--disable-radix-cache",
        "--revision", REV, "--context-length", "4096", "--mem-fraction-static", "0.85"]


def test_prefix_caching_on_is_sglangs_default_and_is_recorded_as_such():
    off, on = engine_command(_spec()), engine_command(_spec(prefix_cache=True))
    assert "--disable-radix-cache" in off and "--disable-radix-cache" not in on
    assert server.prefix_cache_flag(off) == "--disable-radix-cache"
    assert server.prefix_cache_flag(on) == server.SGLANG_RADIX_ON
    # the vLLM path is unchanged
    assert server.prefix_cache_flag(["x", "--no-enable-prefix-caching"]) == "--no-enable-prefix-caching"
    assert server.prefix_cache_flag(["x"]) is None


@pytest.mark.parametrize(("precision", "quant"), [
    ("fp16", None), ("awq-int4", "awq"), ("gptq-int4", "gptq_marlin"), ("gptq-int8", "gptq_marlin")])
def test_each_precision_names_sglangs_quantisation_and_float16(precision, quant):
    cmd = engine_command(_spec(precision=precision))
    assert cmd[cmd.index("--dtype") + 1] == "float16"
    assert (cmd[cmd.index("--quantization") + 1] if "--quantization" in cmd else None) == quant
    assert set(server.SGLANG_PRECISION_ARGS) == {"fp16", "awq-int4", "gptq-int4", "gptq-int8"}


def test_an_unknown_precision_is_refused_on_the_sglang_path():
    with pytest.raises(ValueError, match="not supported on the sglang path"):
        engine_command(_spec(precision="awq"))


def test_tensor_parallel_2_reaches_the_sglang_command():
    cmd = engine_command(_spec(tp_size=2))
    assert cmd[cmd.index("--tp-size") + 1] == "2"


def test_a_vllm_speculative_method_is_refused_on_the_sglang_path():
    with pytest.raises(ValueError, match="not an SGLang speculative method"):
        engine_command(_spec(speculative_config={"method": "ngram", "num_speculative_tokens": 4}))


def test_the_sglang_path_needs_a_pinned_revision():
    with pytest.raises(ValueError, match="pins the model"):
        engine_command(_spec(revision=None))


@pytest.mark.parametrize("flag", server.SGLANG_RESERVED_ENGINE_ARGS)
def test_each_flag_ibench_sets_on_sglang_is_refused_through_engine_arg(flag):
    with pytest.raises(ValueError, match="is a flag ibench sets itself"):
        engine_command(_spec(extra_args=[f"{flag}=1"]))
    with pytest.raises(ValueError, match="is a flag ibench sets itself"):
        engine_command(_spec(extra_args=[flag.replace("-", "_").replace("__", "--", 1)]))


def test_the_reserved_sglang_flags_cover_every_flag_the_command_sets():
    cmd = engine_command(_spec(precision="awq-int4"))
    set_flags = {a for a in cmd[3:] if a.startswith("--")}
    assert set_flags <= set(server.SGLANG_RESERVED_ENGINE_ARGS)
    assert {"--speculative-algorithm", "--speculative-draft-model-path", "--prefill-attention-backend",
            "--decode-attention-backend", "--model", "--tp", "--tensor-parallel-size"} <= set(
        server.SGLANG_RESERVED_ENGINE_ARGS)


def test_an_unreserved_extra_argument_passes_through_at_the_end():
    assert engine_command(_spec(extra_args=["--log-level", "info"]))[-2:] == ["--log-level", "info"]


def test_sglangs_version_and_sampling_defaults_are_recorded(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: {"sglang": "1.0.0"}[name])
    assert server.engine_version("sglang") == "1.0.0"
    assert _spec().recorded_generation_config() == "sglang:sampling-defaults=openai"
    assert EngineSpec("vllm", MODEL).recorded_generation_config() == "vllm"


# ---------------------------------------------------------------- the measured-run guard (prereg amendment 3)

def _base_prereg() -> str:
    """This repo's prereg through amendment 2: the text a test adds its own amendment 3 to."""
    from ibench.prereg import N31_AMENDMENT, prereg_through
    return prereg_through((ROOT / "docs" / "prereg.md").read_text(), N31_AMENDMENT)


def _amendment3(values: dict[str, str] | None = None) -> str:
    slots = {label: f"filled value {i}" for i, label in enumerate(N41_SLOTS)}
    slots.update(values or {})
    return "\n".join([N41_AMENDMENT, ""] + [f"- **{lb}**: {v}" for lb, v in slots.items() if v is not None]) + "\n"


def _repo(tmp_path: Path, text: str) -> Path:
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "prereg.md").write_text(text)
    return repo


def _measured_sglang(tmp_path: Path, repo: Path, *extra: str) -> None:
    cli.main(["bench", "--engine", "sglang", "--model", MODEL, "--revision", REV, "--cell", "short",
              "--results", str(tmp_path / "r"), "--repo-root", str(repo), *extra])


def test_a_prereg_without_amendment_3_refuses_every_measured_sglang_run(tmp_path):
    repo = _repo(tmp_path, _base_prereg())
    assert n41_prereg_unfilled(repo) == [(f"docs/prereg.md has no '{N41_AMENDMENT[3:]}' (write it from the N4.1 "
                                          "plan: ibench sweep prereg --plan n41)")]
    with pytest.raises(SystemExit, match="refusing a measured SGLang run: the N4.1 prereg is not filled"):
        _measured_sglang(tmp_path, repo)
    assert not (tmp_path / "r").exists()
    assert n41_prereg_unfilled(ROOT) == []                       # the committed prereg has amendment 3, filled


@pytest.mark.parametrize("label", list(N41_SLOTS))
def test_each_missing_slot_refuses_sglang_runs(label, tmp_path):
    repo = _repo(tmp_path, _base_prereg() + "\n" + _amendment3({label: None}))
    assert n41_prereg_unfilled(repo) == [f"amendment 3 has no '{label}' slot ({N41_SLOTS[label]})"]
    with pytest.raises(SystemExit, match="the N4.1 prereg is not filled"):
        _measured_sglang(tmp_path, repo)


@pytest.mark.parametrize("label", list(N41_SLOTS))
def test_each_slot_left_owner_to_set_refuses_sglang_runs(label, tmp_path):
    repo = _repo(tmp_path, _base_prereg() + "\n" + _amendment3({label: "OWNER TO SET"}))
    assert n41_prereg_unfilled(repo) == ["OWNER TO SET"]          # the base guard sees the placeholder first
    with pytest.raises(SystemExit, match=r"refusing a measured run: prereg is not filled \(OWNER TO SET\)"):
        _measured_sglang(tmp_path, repo)


@pytest.mark.parametrize("label", list(N41_SLOTS))
def test_each_empty_slot_refuses_sglang_runs(label, tmp_path):
    repo = _repo(tmp_path, _base_prereg() + "\n" + _amendment3({label: ""}))
    assert n41_prereg_unfilled(repo) == [f"amendment 3 slot '{label}' ({N41_SLOTS[label]}) is empty"]


@pytest.mark.parametrize("value", ["[X]", "TBD", "TODO", "<N>", "{value}", "XX%", "____", "(date)", "OWNER TO SET", ""])
def test_every_placeholder_kind_in_a_slot_refuses_sglang_runs(value, tmp_path):
    repo = _repo(tmp_path, _base_prereg() + "\n" + _amendment3({"Hardware": value}))
    assert n41_prereg_unfilled(repo)


def test_a_slot_outside_amendment_3_does_not_fill_it(tmp_path):
    first = next(iter(N41_SLOTS))
    text = (_base_prereg() + f"\n- **{first}**: filled outside\n\n" + _amendment3({first: None})
            + f"\n## Later section\n- **{first}**: filled after\n")
    assert n41_prereg_unfilled(_repo(tmp_path, text)) == [f"amendment 3 has no '{first}' slot ({N41_SLOTS[first]})"]


def test_a_filled_amendment_3_still_refuses_a_run_outside_a_planned_block(tmp_path):
    repo = _repo(tmp_path, _base_prereg() + "\n" + _amendment3())
    assert n41_prereg_unfilled(repo) == []
    with pytest.raises(SystemExit, match="runs only as a planned block of the N4.1 sweep"):
        _measured_sglang(tmp_path, repo)
    assert not (tmp_path / "r").exists()


def test_amendment_2_still_reads_as_before_with_amendment_3_after_it(tmp_path):
    """Appending amendment 3 later must not change what the N3.1 guard reads from amendment 2."""
    from ibench.prereg import N31_SLOTS, amendment_slots
    two = amendment_slots(_base_prereg())
    assert set(two) == set(N31_SLOTS)
    assert amendment_slots(_base_prereg() + "\n" + _amendment3()) == two
    assert amendment_slots(_base_prereg() + "\n" + _amendment3(), N41_AMENDMENT) == {
        lb: f"filled value {i}" for i, lb in enumerate(N41_SLOTS)}


def test_a_measured_sglang_run_needs_a_pinned_revision(tmp_path):
    with pytest.raises(SystemExit, match="a measured SGLang run pins the model"):
        cli.main(["bench", "--engine", "sglang", "--model", MODEL, "--cell", "short",
                  "--results", str(tmp_path / "r"), "--repo-root", str(ROOT)])


def test_a_measured_sglang_run_with_a_vllm_speculative_config_is_refused_before_anything_starts(tmp_path):
    with pytest.raises(SystemExit, match="not a speculative method of sglang"):
        _measured_sglang(tmp_path, ROOT, "--spec-decode", "ngram", "--speculative-config",
                         '{"method":"ngram","num_speculative_tokens":4}')
    assert not (tmp_path / "r").exists()


def test_amendment_3_is_in_the_prereg_with_every_slot_and_the_draft_is_gone():
    from ibench.prereg import amendment_slots
    slots = amendment_slots((ROOT / "docs" / "prereg.md").read_text(), N41_AMENDMENT)
    assert list(slots) == list(N41_SLOTS) and all(slots.values())
    assert not (ROOT / "docs" / "prereg-n41-draft.md").exists()
