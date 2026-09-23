# Execution handoff
Planning deliverable only; implementation has not occurred at plan authoring time.

1. Review gate: two independent reviews followed by one fresh adversarial review, incorporate evidence-backed findings, reread all files. No implementation before this gate.
2. Engine: implement 01-engine.md, run CPU numerical and export tests, verify local GB10 execution before committing to runtime packaging.
3. Service: implement bounded authenticated API in 02-service-ui.md and test concurrency, cancellation, failures and retention.
4. Browser: implement interactive controls, atlas and replay; run UI tests and live service integration. No parallel agent implementation is required.
5. Runtime: complete 03-runtime-verification.md, offline deployment packaging and documentation. No deployment.
6. Final audit: inspect all success criteria in overview, run checks, record actual hardware/browser evidence, review diff, commit only this worktree's related files. Do not merge or push without an explicit task need.

Definition of done: new isolated branch/worktree; reviewed complete plan; real CUDA-backed experiment engine; usable browser training/intervention/replay/export journey; verified reproducibility and bounded lifecycle; optional backend packaging from deployment entry point; no Beans usage; no deployment; documented exact provenance and limitations. Performance measurements must report actual numbers rather than assumed GPU superiority.

Deferred: measured graph import, integration with other agents' worker/renderer, public deployment and TLS/proxy operations, multi-user scheduling and persistent job storage. These are not prerequisites for the local single-operator DGX lab.
