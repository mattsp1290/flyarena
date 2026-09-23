# DGX counterfactual lab
Status: Ready. Two independent reviews and one fresh adversarial review completed; accepted findings are incorporated. Implementation had not occurred at plan completion.

## Application context
```json
{
  "application_context": {
    "has_active_users": false,
    "backward_compatibility_required": false,
    "feature_flags": "not-applicable",
    "confirmed_at": "2026-09-23T21:56:50.205676+00:00",
    "confirmation_digest": "c30d1dd45ed368d376678081d25bb9bd9ac87f9bb5dc8f79c8b8cd9b2ca8d5e1"
  }
}
```
The user explicitly confirmed no users and no backward compatibility consideration. No feature flags, migrations, or legacy API adapters are needed.

## Outcome
Build an interactive circuit intervention lab: train an authored recurrent controller in parallel synthetic foraging worlds on the DGX Spark, freeze its weights, and measure paired changes from circuit silencing on held-out seeds. Show training progress, replay trajectories, intervention effects, and downloadable reproducibility evidence in the Svelte app.

## Facts and constraints
- This branch starts at fe9d1d8. The independent worktree is on feat/dgx-counterfactual-lab. Other agents own browser neural execution and Three.js rendering. Do not alter their worktrees or depend on their unmerged work.
- Existing src/App.svelte is a scaffold. src/lib/arena contains deterministic browser physics and sensors; docs/architecture.md currently describes a client-only product.
- This is a new backend and experimental UI, not a port of existing world semantics. A distinct authored task must be named and documented; do not imply compatibility with browser arena replays.
- scripts/deploy.sh publishes a static site and .agents/deployment.md describes separate backend placement. Do not run deployment, contact deployment destinations, or use Beans for any part of this work.
- Hardware inspection found aarch64 NVIDIA GB10, CUDA driver capability 13.0, 119 GiB system RAM, initially about 22 GiB available and another GPU process using about 89 GiB; after the user freed resources a recheck showed about 43 GiB available and 62 GiB GPU use. Do not stop or alter other services.
- Host Python lacks torch. Docker GPU matrix multiplication succeeded on GB10 using local nvcr.io/nvidia/vllm:26.04-py3 (torch 2.12.0a0 NVIDIA build, CUDA 13.2). Pin its verified immutable digest for the initial runtime: sha256:98494fdaea68ad892c107180b0be41c99caa3c77683175becc4e202b2cb75b27. It is a large existing image, but avoids an unverified ARM64 wheel/runtime combination; a leaner PyTorch image is a future optimization.
- NVIDIA documents ARM64 containers and unified memory at https://docs.nvidia.com/dgx/dgx-spark/ngc.html and https://docs.nvidia.com/dgx/dgx-spark/hardware.html . Confirm the selected runtime works on GB10 with a local smoke test.

## Decisions and scope
Use PyTorch batched tensors for both the recurrent circuit and synthetic world. Evolve output weights with a bounded population search; do not claim biology or guaranteed learning improvement. Train on fixed training seeds and evaluate a disjoint held-out seed set. Freeze the same weights across baseline, sham, each silenced group, and disconnected recurrence controls. Report paired score differences and uncertainty rather than declaring a winner from training fitness.

The synthetic circuit has 64 recurrent units in eight named groups, seeded fixed recurrent and sensory weights, and trained motor readout weights. All circuit provenance is Authored. No measured connectome artifact exists on this checkout. Measured connectome import, LLM commentary, whole-brain simulation, and competitive multiplayer are out of scope.

Data flow: browser → bounded job API → one worker → GPU training → held-out interventions → immutable JSON result → browser atlas and replay. CPU uses identical equations for verification and local exploration. Device selection is explicit; requesting CUDA must never silently fall back.

## Success criteria and gates
1. A real browser submits a job, observes progress, cancels a running job, and displays a completed experiment with replay and paired effects.
2. A real GB10 run completes training and held-out interventions with finite results, reports actual CUDA device and timings, and stays below a documented 2 GiB tensor allocation ceiling. Measure CPU/GPU timings without promising speedup.
3. Same-runtime fixed-seed repeatability, CPU/CUDA small-run numerical agreement, disjoint seeds, sham equivalence, and persistent silencing are tested.
4. Result export contains model version, task equations identifier, seeds, complete circuit/readout weights, training history, intervention definitions, per-seed metrics, sampled replay, runtime versions, device and timing. A CLI can reevaluate saved weights without retraining.
5. Frontend checks/tests/build, backend tests, real browser smoke, and shell/package verification pass. No deployment occurs.

## Risks and unresolved decisions
No blocking product decisions remain. User preference for the precise experiment remains non-blocking; this is the evidence-based proposed direction. Large existing GPU workloads constrain memory and may distort timings. Start tiny and cap jobs. CPU/GPU floating point equality is tolerance-based; stochastic training rankings can diverge. Do not claim identical training across devices. An unauthenticated public GPU endpoint is unacceptable: default loopback with an explicit bearer token for API calls, no embedded production secrets, no wildcard CORS. Public reverse proxy and TLS setup remain operator work and are documented without being executed.

## Document map
- [01-engine.md](01-engine.md): authored task, training, intervention controls, reproducibility.
- [02-service-ui.md](02-service-ui.md): bounded service and interactive evidence UI.
- [03-runtime-verification.md](03-runtime-verification.md): Spark execution, packaging and final checks.
- [04-execution-handoff.md](04-execution-handoff.md): ordered packages and definition of done.
