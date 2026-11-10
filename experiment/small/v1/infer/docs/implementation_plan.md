# JitRL-VQ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Implement the approved frozen-vector, inference-only JitRL-VQ experiment in `experiment/small/v1/infer`.
**Architecture:** Keep pretrained tensors and fitted heads immutable. A reversible VQ forward adapter applies a bounded memory-derived logit correction; a separate reconstruction probe adds unlabelled contextual-bandit experiences only after the current prediction. Independent task loops save predictions, logits, metrics and atomic causal resume state.
**Tech Stack:** Existing Python 3.11, torch, numpy, sklearn/joblib; no new packages.
**Spec:** User-approved design in this chat; durable specification below.

## Global Constraints
- Only new nested `infer/` files; do not alter training source or existing downstream outputs.
- Freeze all parameters and code vectors; no optimizer/backward; memory isolated per job.
- Reference logits are FP32 negative squared distance; Jit correction is beta times max-abs-normalized retrieved Q minus V. Cold/unsupported queries fall back.
- Only actually observed input can enter policy/probe. Main prediction precedes reward update. No TEST labels, future targets or hidden imputation values in adaptation.
- Default candidate count 4, patch masking .125, changed patch cap .05; KL/distance/similarity/support guards. Classification feature drift guard; anomaly adaptation disabled by default.
- Main-state probe experiences use canonical unmasked observed latent, with separate masked reconstruction forward and matching frozen pretrained head.
- Per-case checkpoint cursor, memory/RNG/metric state and immutable log chunks commit together. Top-4 FP32 logs default, full logits optional. Save original codebook and checksums.
- Build in existing isolated project copy in this workspace; integrate only completed reviewed infer files into D baseline. No Git commit/push or server execution.

## Review Focus
- Hidden TEST imputation values are sanitized before RevIN, not only before quantization.
- M3 shares its corresponding fitted M4 head and cannot fit a new head during TEST.
- Failed or interrupted log writes cannot double-update memory on resume.
- SVC binary/multiclass margins are logged with class order; predict uses SVC.predict.
- Probe RevIN must finish outside the main model forward; no reentrant normalizer state.

### Task 1: Memory and bounded policy
Files: infer/experience.py, vq_policy.py, tests/test_policy.py.
Interfaces: PolicyConfig; ExperienceMemory.add/query/state_dict/load_state_dict; VQPolicy.select(latents, codebook, valid_mask) -> (indices, diagnostics). Independent numpy/torch CPU memory with bounded capacity and deterministic resume.
- [ ] Write failing tests for reference equality, retrieval rewards, guards, reset and resume.
- [ ] Implement reference-anchored policy and memory; run tests.

### Task 2: Frozen VQ hook and independent proxy
Files: infer/vq_runtime.py, proxy_reward.py, tests/test_runtime.py.
Interfaces: VQRuntime(model, policy); runtime.mode='static'/'adaptive'; runtime.last captures flattened canonical latents, valid mask, base/adapt logits/indices; runtime.forced patch override for probe; close restores original forward. ProxyReward.observe(x [N,C,512], observed [N,512]) -> summary, adding bounded experiences after main inference. Constructor takes separate reconstruction model/runtime, same policy, config, own torch.Generator. State save/load.
- [ ] Failing tests for beta0 equality, persistent tensors unchanged, separate normalizer and canonical-state reward storage.
- [ ] Implement reversible runtime and proxy; verify no gradient or persistent buffer mutation.

### Task 3: Independent tasks, recorder, CLI
Files: infer/task_adapter.py, recorder.py, run.py, configs/jitrl_v1.json, tests/test_execution.py.
Interfaces: read verified source plan/context/FIT, build frozen task and reconstruction model from exact checkpoint. Process one TEST case/origin at a time; snapshot chunks and rolling metrics. CLI plan/run/collect, filters by job/task/dataset and --limit-cases smoke marker. Output only infer-* sibling of source downstream.
- [ ] Failing tests for transactional resume, source isolation and target-value independence.
- [ ] Implement five task metrics and artifact formats; static/adaptive modes, no fitting/cached embedding reuse.
- [ ] Actual tiny pipeline integration with fitted forecast and classification artifacts and reconstruction cases; verify source checksum and resume.

### Task 4: Review, integration, delivery
Files: infer/README.md, docs/design.md, docs/implementation_plan.md; outputs archive and manifest.
- [ ] Independent review of policy/runtime/task causality and Linux CLI compatibility; fix actionable findings.
- [ ] Run targeted unit and actual tiny model integration tests; check Python 3.11 syntax and archive paths.
- [ ] Package infer-only add-on with checksums; request precise D infer write permission, copy and verify no unrelated changes.
- [ ] Deliver Chinese server commands and state clearly that actual A800 metric improvement is not yet measured.

Ruling: Reuse the existing isolated full project copy, without Git operations, because the user explicitly wants integration in baseline and the active workspace is not a Git checkout.
Ruling: Execute the approved design now; no additional workflow approval is required by the user. Skill handoff prompts are superseded by the user's approval and developer continuous-execution instruction.
