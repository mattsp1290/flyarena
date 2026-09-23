# Deployment

The preferred deployment entry point is `./scripts/deploy.sh`. Run it from any
directory with Node 22 (at least 22.22.2), npm, Bash, tar, OpenSSH, and curl on PATH.
If Node is installed with nvm, run `nvm use 22` first.

Copy `.env.example` to `.env`, restrict it with `chmod 600 .env`, and fill in the
deployment URL, SSH destination, and confirmed dedicated app directory. `.env`
is trusted shell configuration and is ignored by Git. Never put actual hostnames,
IP addresses, or SSH destinations in tracked documentation, scripts, or `VITE_*`
variables. The backend placement requested by the owner is recorded as
`BACKEND_SSH` in `.env`. The original static app needed no backend. The optional circuit lab backend is
described below; use the designated machine for any future backend activation.

## Hosting contract

Consult `~/.agents/` on the infrastructure SSH destination before configuring
`DEPLOY_ROOT`. It must be a dedicated directory ending in `/flyarena`, beneath
`/srv`, `/var/www`, `/opt`, or `/home`, writable by the deployment SSH account.
The static web server must map `/fly/` to `DEPLOY_ROOT/current/` and redirect
`/fly` to `/fly/`. The latter ensures relative browser URLs work correctly.
Configure that route in the authoritative infrastructure configuration; this
script does not guess or overwrite web-server configuration.

The current host uses Apache in Kubernetes. Its deployment has a read-only
hostPath mount of `DEPLOY_ROOT` at `/usr/local/apache2/flyarena`. Mount the entire
app directory, not `current` as a subPath, so release switches remain visible.
The Apache configuration includes:

```apache
LoadModule alias_module modules/mod_alias.so
RedirectMatch 301 ^/fly$ /fly/
Alias /fly/ /usr/local/apache2/flyarena/current/
<Directory "/usr/local/apache2/flyarena">
  Options -Indexes +FollowSymLinks
  AllowOverride None
  Require all granted
</Directory>
```

The initial setup updated the existing Apache deployment manifest on the
infrastructure host as well as the live ConfigMap and Deployment. Original
configuration backups are in `~/.agents/deploy-backups/flyarena-initial/` on that
host. No Kubernetes access or web-server restart is needed for routine deploys.

The SSH host key must already be trusted, and key-based authentication must work
without prompts. SSH aliases and IdentityFile settings in `~/.ssh/config` may be
used. Do not disable host-key verification.

## Build and publish

```bash
./scripts/deploy.sh --build-only
./scripts/deploy.sh
```

Both modes install locked dependencies, run Svelte/TypeScript checks, and build
with the configured `/fly/` base path. The package is `dist/flyarena.tar.gz` and
contains only the built static site. `--build-only` needs no remote access.
Deployment uploads a unique release, extracts it, and atomically switches the
`current` symlink. Older releases remain available. Concurrent deploys should be
avoided because each activation changes the same symlink.

The script then fetches the public HTML and every emitted asset and compares
them with the local build. A failed check exits nonzero; the release remains
active for inspection. A successful upload alone is not verified deployment.

## Rollback

On the infrastructure host, inspect the dedicated app directory's `releases/`
and select a previously verified release. From that app directory, create a
temporary symlink and atomically replace `current`:

```bash
ln -s releases/SELECTED_RELEASE .rollback-current
mv -Tf .rollback-current current
```

Verify the public page and its assets after rollback. Release cleanup is manual;
retain the current release and at least one known-good predecessor.

## Verified deployment

On 2026-09-23, the script completed a live deployment and byte-for-byte public
HTML/asset verification. A Chromium smoke check confirmed the `/fly` redirect,
rendered application, and absence of failed resources or JavaScript errors.
The existing homepage continued to return HTTP 200. Svelte/TypeScript checks
and all 58 unit tests passed. Sensitive connection details remain in `.env`.

## Optional DGX circuit lab backend

The circuit lab now has a separate Python backend. The historical static deployment above does not launch it. The development work for this lab does not run deployment or contact infrastructure destinations.

Create an offline bundle, without `.env` or remote actions:

```bash
./scripts/deploy.sh --package-backend
```

`dist/flyarena-backend.tar.gz` contains only the Dockerfile, Python project metadata/source and local launcher. Extract it in a dedicated checkout/release directory on the intended ARM64 machine. The operator can build with `./scripts/lab.sh --build` and start with a securely supplied `LAB_TOKEN` using `./scripts/lab.sh --cuda`. Default host binding is `127.0.0.1:8765`; the ASGI server binds `0.0.0.0:8000` inside the container. `--cpu` omits GPU access. Run one ASGI worker only.

The verified initial image pins an NVIDIA ARM64 runtime by immutable digest. It is about 19 GB and contains more software than the lab needs. NVIDIA Container Toolkit and a functioning compatible driver are required for GPU execution. The application runs unprivileged with a read-only root filesystem, writable temporary cache, a 6 GiB RAM limit and a 2 GiB PyTorch allocator limit. These limits do not fully isolate DGX unified memory; leave room for other workloads.

The unauthenticated `/api/v1/health` route returns only model and health status. All job routes require `Authorization: Bearer <token>`. Browser tokens must be entered at runtime, never compiled into static assets. The default allowed origins are the loopback development and preview URLs. Set `LAB_ORIGINS` to exact approved origins if they differ. Wildcard origins are rejected.

For a remote browser, loopback refers to the browser machine, so use a tunnel or an operator-managed HTTPS reverse proxy to the backend. Restrict access at that proxy, set a request-body limit and connection/time limits, and forward the authorization header. Avoid exposing the raw Docker port. Do not enter the token into an untrusted frontend or an unencrypted remote URL. Proxy/TLS configuration is outside this development change.

For a future release, tag the built image with a release identifier, retain the previous image, stop only the lab container, then start the selected version using the same token/origins. Verify health, authenticated job completion and the browser journey before calling the release operational. On failure, stop the new lab container and restart the retained image. Active jobs are lost during restart. Static assets and the backend roll back independently; export results first. The initial development validation did not deploy or exercise production rollback; the later private activation is recorded below.


## Private Tailscale activation

The lab is deployed privately over Tailscale. The frontend release includes
`lab-config.json`, generated from `LAB_PUBLIC_URL` in the ignored deployment
`.env`; it contains only the backend URL. The UI loads it at startup, so visitors
do not need to replace a loopback address. Bearer tokens are never published.

The Spark runs the named `flyarena-lab` Docker container with restart policy
`unless-stopped`, bound only to loopback and its Tailscale address on port 8765.
Its mode-0600 configuration is `~/.config/flyarena-lab/.env`; it holds `LAB_TOKEN`
and the exact allowed frontend origin. This is a private HTTP connection carried
over Tailscale, not a public Internet endpoint. No ingress, Apache, firewall or
unrelated service configuration was changed for this activation.

To retrieve the access token locally, read the `LAB_TOKEN` entry from that file
and enter it into the deployed page's Access token field. To stop the deployed
backend intentionally, use `docker stop flyarena-lab`. To resume it, use
`docker start flyarena-lab`. Export any results before restarting it. The image
is retained as `flyarena-lab:70e0e80`; do not replace another application's
container or publish this backend on all interfaces.


Private deployment verified on 2026-09-23: static release
`20260923T222531Z-e0f393d1646d`, including byte-for-byte verification of HTML,
assets and runtime metadata. A real Chromium session on the deployed site ran a
CUDA experiment on NVIDIA GB10 (16 held-out seeds, 11 arms; training 2.52 seconds),
selected and scrubbed a replay, downloaded valid evidence, and cancelled a second
job. Unauthenticated job access returned 401, no browser errors occurred, and the
existing homepage returned 200. The container was left running with automatic
restart enabled. No existing web-host routes or other containers were changed.
