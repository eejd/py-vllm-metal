# Upstream and adopted work (`local` branch)

Primary upstream: `vllm-project/vllm-metal` (GitHub fork parent). Secondary upstreams tracked: none.

## Adopted from other repos

None. (Commits adopted from other repos would be listed here with `Source: <repo>@<sha>` and
`Co-authored-by` trailers on the commit.)

## Topic branches

| Topic | Upstream PR | Status |
|---|---|---|
| `topic/request-lifecycle` | none yet | **dropped 2026-11-14, not in `local` since v0.33.0** (superseded; see below). Historical: not-submitted (found and soak-tested via macports-ports-local#1196; checked 2026-10-16 that upstream `main` @ `468b0c8` has no equivalent: the patch applies unchanged to `main` and to `v0.31.0`) |
| `topic/gloo-loopback` | none yet | not-submitted (upstream #633 "Use loopback for default UniProc rendezvous" sets `VLLM_HOST_IP`, not `GLOO_SOCKET_IFNAME`; `main` only sets it in `tools/*.py`) |
| `topic/gemma4-assistant-probe` | none yet | **dropped 2026-11-14, not in `local` since v0.33.0** (obsolete; see below). Historical: not-submitted (compat probe only catches ValueError; transformers 5.20 raises StrictDataclassError) |

## Origin

The first two topics were developed as `files/` patches of the MacPorts port `python/py-vllm-metal-devel`
(`eejd/macports-ports-local`, patches `patch-runner-request-lifecycle.diff`,
`patch-gloo-loopback-interface.diff`, `patch-runner-lifecycle-tests.diff`) and moved here on
2026-10-16 (ADR-0008).

## Merge of upstream v0.33.0 (2026-11-14)

`local` now contains upstream `v0.33.0` (2026-11-04) by a merge commit (branch `merge/upstream-v0.33.0`; history kept, no force-push, no tag cut). Differences from pure `v0.33.0` are `topic/gloo-loopback` and these docs only. The other two topics are **not carried** on this base:

- `topic/gemma4-assistant-probe`: obsolete. Upstream deleted the Gemma4 assistant config shim in `compat.py` that the probe patched; with vLLM 0.33.0+local01 and transformers 5.21, `vllm_metal.register()` returns `MetalPlatform` without it.
- `topic/request-lifecycle`: **dropped, superseded on v0.33.0** (eejd/py-vllm-metal#5). The symptom it fixed (macports-ports-local#1196: a `json_schema` request killing EngineCore with "Scheduled cached request(s) have no RequestState", seen on vLLM 0.27.1) does not reproduce on bare v0.33.0 with a real model (Llama-3.2-1B-Instruct-4bit): sequential and 24-way concurrent `json_schema`/plain/aborted requests, and a chunked-prefill (256-token chunks) run on a 100-block KV pool that forced 37 preemptions with structured output, all HTTP 200, engine alive. Our lifecycle tests still fail 7 of 11 on bare v0.33.0 (admission-timing assertions and three invariant probes), which only shows upstream's design differs. Not covered: async scheduling, speculative decoding, other models. The branch tip is kept as tag `archive/topic-request-lifecycle-v0.31` (a92df6f); `v0.31.0-local02` also contains it.

Packaging for MacPorts is not here (Python 3.14 metadata, system MLX build overrides): upstream `v0.33.0` still declares `requires-python >=3.12,<3.14` and `mlx==0.32.4`, so the port patchfiles need refreshing separately. Building the native extension from source against the installed MLX needed two workarounds on this host: `nanobind` in the build environment and a patched copy of MLX's `extension.cmake` (the installed one hardcodes a Metal toolchain path, `MetalToolchain-v27.1.266.1`, that no longer exists after the macOS update).

## Merge of upstream v0.35.0 (2026-12-15)

`local` now contains upstream `v0.35.0` by a merge commit (branch `update/2094-v0.35.0`; history kept, no force-push). Differences from pure `v0.35.0` are `topic/gloo-loopback` (re-cut publicly as `topic/gloo-loopback-0.35` in `eejd-macports/py-vllm-metal`, integrated in `macports/0.35`) and these docs only.

- `topic/sampler-compile-failure`: **dropped, superseded on v0.35.0**. Upstream vllm-project/vllm-metal#1498 (`e1fc6bc`) removed `@torch.compile` from `batched_count_greater_than`, so the `BackendCompilerFailed`/`CppCompileError` failure the topic worked around cannot occur; `MetalSampler` and `tests/test_sampler_compile_fallback.py` are removed with the sampler stack they patched (upstream vendored it under `vllm_metal/v1/sampling/`). Equivalent regression: upstream `tests/test_sampling.py::test_gather_logprobs_runs_eagerly_without_torch_compile`.

## Preview of upstream main: `v0.35.99-local01` (2026-12-17)

On-demand exception to the release-tags-only rule (owner decision 2026-12-17): `v0.35.0` (2026-12-12) predates Qwen4 support. PR #1533 (`qwen4_moe` config patch + Qwen4 hybrid family) merged 2026-12-14, and Qwen4 `[2/2]` (#1585) landed after it.

- Branch `local-main-2026-12`, tag `v0.35.99-local01`, from upstream `main` @ `1340078` (2026-12-15, contains PR #1533) plus the non-CI upstream commits through `a83db87`, with `topic/gloo-loopback` re-applied.
- The CI-only workflow file added by `9c7b1b6` (`.github/workflows/benchmark.yml`) is omitted because the publishing token lacks `workflow` scope; the commit's other files (`tools/benchmark/serving_benchmark.py`, `tests/test_parity_tool.py`, `tools/check_parity.py`) are applied in a separate commit. No engine code differs from `a83db87` at the `v0.35.99-local01` tag.
- After that tag (#20): backport of the batch-invariant-decode fix from upstream `302a26e` (vllm-project/vllm-metal#1636), `hybrid.py` and its Qwen4 tests only, without that commit's `mlx-vlm` 0.8.5 bump or docs. `Source: vllm-project/vllm-metal@302a26e1a95da0de1d763d8a496d7095f4040266`.
- `99` encodes a main preview below a future `v0.36.0-local01`. Retire this tag at the 0.36.0 repin.
