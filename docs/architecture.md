# Architecture

FlyArena's current UI is a synthetic circuit intervention lab. Vite builds the Svelte browser application into `dist/`. An optional local Python service performs training and intervention evaluation on CPU or the DGX Spark GPU. Neither service has accounts, a database or a claim of biological emulation.

## Boundaries

- `src/App.svelte` mounts `src/lib/lab/Lab.svelte`, which owns experiment controls and serial polling. The bearer token exists only in page memory.
- `src/lib/lab/api.ts` owns the versioned HTTP client. Requests are explicit; submissions are never automatically retried.
- `src/lib/lab/Replay.svelte` displays sampled trajectories. Scrubbing, selection and viewport size never affect numerical results.
- `backend/flyarena_lab/model.py` owns batched synthetic worlds, egocentric sensors and recurrent dynamics. It has no web or rendering dependencies.
- `backend/flyarena_lab/experiment.py` validates bounds, evolves the readout, freezes it for matched held-out interventions, and produces evidence exports.
- `backend/flyarena_lab/service.py` owns authentication, one compute thread, cancellation, terminal-job retention and the `/api/v1` HTTP boundary. Run exactly one ASGI worker; there is no shared job store.
- `backend/flyarena_lab/cli.py` runs experiments and reevaluates exports without a server.

The original `src/lib/arena/` deterministic two-agent browser model remains independently tested. Its physics, configuration and snapshots are not the GPU task's contract. Other worktrees' renderer and browser neural integrations are not dependencies of this lab.

## Control flow

For every fixed GPU task tick: observe → authored sensory projection → recurrent update → persistent intervention mask → frozen motor readout → bounded action → world step → scores. Absolute coordinates never enter the neural controller. During training, readout candidates share seeds and rewards; during evaluation, arms share weights and held-out seeds.

One request creates one ephemeral job. Progress is protected by a lock. Completion, cancellation and failures produce distinct terminal states. The service rejects new work while its worker is alive. Completed result data is immutable after publication. Restart loses jobs; JSON export is the persistence boundary.

## Operation

`scripts/lab.sh` builds and starts a local container, binding the host port only on loopback. `scripts/deploy.sh --package-backend` creates an offline source/runtime bundle. Backend operations remain independent of static-site release activation. Public access requires an operator-managed authenticated TLS proxy and explicit CORS origins. This work does not configure infrastructure or deploy services.

See [experimental contract](counterfactual-lab.md), [validation evidence](lab-validation.md), and [deployment guide](../.agents/deployment.md).
