# Local patches (`local` branch)

`local` = upstream release `v0.35.0` (merged 2026-12-15) + the `topic/*` branches below. Earlier topics are gone from this tree: `request-lifecycle` (superseded on v0.33.0; tip archived as tag `archive/topic-request-lifecycle-v0.31`), `gemma4-assistant-probe` (obsolete; upstream deleted the shim) and `sampler-compile-failure` (superseded on v0.35.0: upstream #1498 removed `@torch.compile` from the logprob rank op, so no compile failure can occur; upstream test `tests/test_sampling.py::test_gather_logprobs_runs_eagerly_without_torch_compile`). `v0.33.0-local02` and older tags still contain them. See `UPSTREAM.md`.

Preview tag `v0.35.99-local01` (branch `local-main-2026-12`, on-demand exception for Qwen4 support, retired at the 0.36.0 repin) = upstream `main` @ `1340078` + the non-CI commits through `a83db87` + `topic/gloo-loopback`. The CI-only workflow file from `9c7b1b6` is omitted (publishing token lacks `workflow` scope); its non-workflow files are present.
It is the source of the MacPorts port `py-vllm-metal-local` (tag `v<base>-local<NN>`).
`main` is a fast-forward mirror of `vllm-project/vllm-metal` `main` and is never edited; the topics
are written against `main` and applied to the release base. Each topic is ONE upstreamable change
and is the only source of upstream PRs. Packaging-only patches (Python 3.14 metadata, system-MLX
build overrides, dependency bounds relaxed to MacPorts versions) are NOT here: they stay
`patchfiles` of the MacPorts port.

| Behaviour | Topic | Files | Tests | Upstream |
|---|---|---|---|---|
| `GLOO_SOCKET_IFNAME=lo0` for single-node, single-process serving (TP=PP=DP=1) when unset; explicit values (even empty) and every multi-process / multi-node topology untouched. Avoids gloo resolving the host name (tens of seconds, or a VPN tunnel). | `topic/gloo-loopback` | `vllm_metal/platform.py` | `tests/test_platform.py`, `tests/conftest.py` (env restore fixture), `tests/test_kv_offload_config.py` | not submitted (macports-ports-local#1196); related but different: upstream #633 sets `VLLM_HOST_IP` |

Rebasing: archive the old tip as `archive/local-pre-rebase-<sha>`, re-apply the topics on the new
release base, keep these rows, run `pytest tests` (some tests need network: compare with the base).
