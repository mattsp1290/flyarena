# FlyArena — Circuit intervention lab

Train an authored recurrent controller, freeze its weights, then inspect what changes when groups of neurons are silenced. The DGX Spark backend runs batched synthetic foraging worlds; the Svelte UI shows paired held-out effects, replay trajectories and downloadable evidence.

This is an engineering experiment, **not a measured fly connectome or brain emulation**. The original deterministic browser arena remains in `src/lib/arena/`; this lab uses a separate, explicitly documented task.

## Run locally

Requires Node 22.22.2+ within Node 22, npm 10, Docker and (for GPU mode) NVIDIA Container Toolkit on ARM64 GB10. The initial image reuses a pinned NVIDIA runtime and is large (about 19 GB).

```bash
npm ci
./scripts/lab.sh --build
export LAB_TOKEN=$(openssl rand -hex 24)
./scripts/lab.sh --cuda
```

In another terminal run `npm run dev -- --host 127.0.0.1`. Open the URL, enter `http://127.0.0.1:8765` and the token from your backend terminal into **Backend connection**, then select **Train & probe circuit**. The default run evaluates 11 arms across 16 held-out seeds. Quick validation settings run a tiny smoke experiment; they are not a meaningful learning benchmark.

`--cpu` starts without GPU access; select **CPU reference** in the UI. A requested CUDA job fails explicitly if CUDA is unavailable. `LAB_PORT`, `LAB_CONTAINER_NAME`, and comma-separated `LAB_ORIGINS` configure local launch. Tokens are never stored by the UI or included in evidence exports.

## Verify

```bash
npm run check
npm test -- --run
npm run build
# Against the running backend, with its same token:
LAB_TEST_TOKEN="$LAB_TOKEN" npm run test:e2e
# CUDA numerical tests (includes CPU reference and API tests):
docker run --rm --network none --gpus all \
  -v "$PWD/backend/tests:/tests:ro" --entrypoint python \
  flyarena-lab:local -m unittest discover -s /tests -v
```

Without `LAB_TEST_TOKEN`, the live browser test is explicitly skipped. See [validation results](docs/lab-validation.md) for actual hardware and browser evidence.

## Inspect and reproduce

- [Task equations, experimental controls and limitations](docs/counterfactual-lab.md)
- [Architecture](docs/architecture.md)
- [Model-ledger vocabulary](docs/model-ledger.md)
- [Deployment and offline backend packaging](.agents/deployment.md)
- [Reviewed implementation plan](.agents/plans/dgx-counterfactual-lab/00-overview.md)

`./scripts/deploy.sh --package-backend` creates a backend source bundle without contacting a host. Static deployment and backend activation are separate operations. For private deployments, the page reads its backend URL from generated `lab-config.json`; enter the backend access token at runtime. See the deployment guide for the active Tailscale configuration.
