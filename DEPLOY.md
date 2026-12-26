# Deploying modelmap

modelmap is one container: a FastAPI app that serves the built web app and the
graph API, plus short-lived extraction worker processes. It needs **no GPU, no
model weights, and no secrets** — the only outbound traffic is Hub metadata.

## Quick local production run

```bash
docker compose up --build        # http://127.0.0.1:7860
```

`compose.yaml` runs the image the way it should run anywhere: non-root,
read-only root filesystem, all capabilities dropped, memory + pid limits, and a
single named volume at `/data` for the graph cache and HF metadata cache.

## Sizing (measured)

| | |
|---|---|
| Server parent process | ~50 MB RSS (torch-free) |
| Each extraction worker | ~350–450 MB RSS (torch + transformers); vision-language models add a transient ~100–300 MB while a depth-1 twin of the vision tower runs on the CPU |
| Uncached extraction | 1–5 s typical, ~15 s for 100+-shard repos (Hub I/O bound) |
| Cached hit | pre-gzipped bytes from disk; ~1 ms of CPU, ETag/304 aware |
| Cache footprint | ~5–25 KB per model; ~1 MB per 100 models |
| Image size | ~2.2 GB (CPU torch dominates) |

Rule of thumb: **1 GB RAM per worker + 0.5 GB headroom.** A 1 GB box runs
`MODELMAP_WORKERS=1` comfortably; the default is 2 for local use.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `MODELMAP_HOST` / `MODELMAP_PORT` | `127.0.0.1` / `7860` | bind address (image sets host `0.0.0.0`) |
| `MODELMAP_WORKERS` | `2` | extraction worker processes (image default `1`) |
| `MODELMAP_TIMEOUT` | `180` | seconds per extraction before the worker is abandoned (504) |
| `MODELMAP_MAX_INFLIGHT` | `8` | distinct extractions queued+running before `429 Retry-After` |
| `MODELMAP_RATE_PER_MIN` / `MODELMAP_RATE_BURST` | `20` / `10` | per-client budget for *uncached* extractions and Hub searches (cached hits are never limited) |
| `MODELMAP_TRUST_PROXY` | `0` | set `1` behind a reverse proxy so `X-Forwarded-For` identifies clients |
| `MODELMAP_WORKER_MEM_MB` | `4096` | `RLIMIT_AS` (virtual) for each worker; a hostile repo can at worst kill its own worker, and the pool rebuilds itself. Workers are recycled every 16 tasks, and exit when the server process does (a watcher on the parent process — not `PR_SET_PDEATHSIG`, which is tied to the spawning *thread* and killed warm workers at every quiet spell). Measured peaks: ~0.7 GB (text), ~2.2 GB (27B VLM twin) |
| `MODELMAP_WARM` | `0` | pre-extract the landing gallery in a background thread on startup |
| `MODELMAP_CACHE` | `~/.cache/modelmap` (image: `/data/graphs`) | graph cache directory |
| `MODELMAP_CACHE_SEED` | unset | read-only directory consulted when `MODELMAP_CACHE` misses. Point `MODELMAP_CACHE` at a volume or bucket that outlives the image and set this to the image's baked gallery (`/data/graphs`): reads fall through to it, writes and refreshes only ever land in the cache |
| `MODELMAP_CACHE_TTL_DAYS` | `30` | how long a cached map is trusted before it is re-extracted behind the next request for it (`0` = never). The stale copy is served meanwhile, and a refresh never replaces a better map with a worse one. Fallback views are looked at again sooner: after 24 h, and at once when the deployment's transformers or modelmap version differs from the one that produced them |
| `MODELMAP_CACHE_MAX_AGE` | `300` | `Cache-Control: max-age` for cached graphs (a `revision=main` repo can move) |
| `HF_HOME` | (image: `/data/hf`) | where `config.json` metadata is cached |
| `HF_TOKEN` | unset | **do not set on a public deployment** — visitors send their own token per request (`X-HF-Token`), which bypasses the shared cache in both directions |
| `MODELMAP_HF_TOKEN` | unset | server-side token for Hub *metadata* calls (search, trending, config/header reads): authenticated requests carry a much higher rate limit than a shared egress IP, which matters once real traffic arrives. Use a **fine-grained read token with access to no repos**. Caveat: any gated repo the token's account has accepted becomes mappable by every visitor — that is why this is a separate, explicit opt-in and the generic `HF_TOKEN` is never used: off loopback, the server also turns off huggingface_hub's own fallback to `HF_TOKEN` or a saved `hf auth login` (a loopback server is its owner's, and keeps it) |
| `MODELMAP_ALLOW_LOCAL` | `0` | accept `local:/path` ids (read checkpoints from the server's disk). `modelmap serve` on loopback turns it on automatically (`--no-local` to refuse); **never set it on a public deployment** — it would let visitors map any readable file on the host |
| `MODELMAP_TRUST_REMOTE_CODE` | `0` | let extraction execute repos' own modeling Python (`serve --trust-remote-code`). Arbitrary code execution by construction — **never on a public deployment**; the drag-and-drop graph viewer is the hosted answer for such repos |
| `MODELMAP_PUBLIC_URL` | `https://modelmap.cc` | absolute origin used in `og:url` / `og:image` tags, the README badge links and the sitemap — set it to your own host when self-hosting |

## Public API surface

Everything is `GET`, read-only, CORS-open: `/api/graph`, `/api/summary`, `/api/export`, `/api/plan`, `/api/compare`,
`/api/gallery`, `/api/search`, `/api/health`, plus OpenAPI at `/docs`. The SPA may be framed anywhere (`?embed=1`
embeds); API responses send `X-Frame-Options: SAMEORIGIN`. Export/summary/plan/compare endpoints reuse the graph
cache and the same rate limiting as `/api/graph` for uncached ids (see [docs/API.md](docs/API.md)).

## Security model (design doc §05)

Extraction handles **attacker-chosen input** (any public repo id), so:

- Repos requiring `trust_remote_code` are refused server-side, unconditionally; they get the
  structural weights view built from safetensors headers alone. Only the CLI (`modelmap dump
  --trust-remote-code`) can opt in, on a machine you control.
- Each extraction runs in a **spawned worker process** with `RLIMIT_AS`, one thread, and a
  hard wall-clock timeout; a timed-out or crashed worker is abandoned and the pool rebuilt
  (there is deliberately no `RLIMIT_CPU`: it is a per-process lifetime cap, wrong for a pool
  worker that serves many tasks). Faults never reach the API process.
- The container runs **non-root, read-only rootfs, `cap_drop: ALL`, `no-new-privileges`**,
  with the only writable path a data volume. Nothing in the image is a secret.
- Egress needed: `huggingface.co` and its CDN (`*.hf.co`) only. If your platform supports
  egress policies, allow just those hosts.
- Per-client rate limiting and global back-pressure bound the cost of abuse; put a real
  limiter/WAF at the edge for anything internet-facing at scale.
- Search proxies the Hub's public model search; it is rate-limited like extraction.
- A Hub `429` comes back as `503` + `Retry-After` within milliseconds: every worker installs a
  huggingface_hub client hook that raises instead of sleeping out the Hub's `Retry-After`
  (45–281 s observed from Cloud Run's shared egress — longer than `MODELMAP_TIMEOUT`, so the
  visitor would otherwise get a 504 for a two-second model). Waits of ≤ 20 s are absorbed in
  place. The log line `rate-limited extracting <model>: … GET <url>` says which quota ran out: `/api/…` is
  the small one (500 per 5 min and IP), `/resolve/…` the large one (3,000). Only `MODELMAP_HF_TOKEN` gives
  the server a quota of its own.
- Search does not go through the server on a hosted site: the visitor's browser asks huggingface.co, which
  sees their address and what they typed (no cookies, referrer or token). `/api/search` is the fallback, and
  what a loopback server and API clients use. A `Content-Security-Policy` in front of modelmap needs
  `connect-src 'self' https://huggingface.co https://*.hf.co`.

What this is *not*: a syscall sandbox. The trust boundary is "transformers' own model
classes instantiated from a config dict"; if you need stronger isolation, run the worker
tier under gVisor/Firecracker at the platform level.

## Reverse proxy notes

- Terminate TLS at the proxy; forward to `:7860`.
- Set `MODELMAP_TRUST_PROXY=1` and make sure the proxy sets `X-Forwarded-For`.
- Pass `Accept-Encoding` through unchanged — cached graphs are served pre-gzipped and the
  server negotiates on it.
- `/assets/*` and `/fonts/*` are immutable (hashed / stable); `index.html` is `no-cache`.

## Google Cloud Run (deployed 2026-08-17, free tier; v0.2.0 M7/M8 redeployed 2026-08-19 with the same recipe — build with `gcloud builds submit --tag …/modelmap:latest .` then `gcloud run deploy modelmap --image …`)

What was run, in a fresh project linked to a billing account (the free tier still needs one):

```bash
gcloud projects create modelmap-XXXXXX && gcloud billing projects link modelmap-XXXXXX --billing-account=…
gcloud config set project modelmap-XXXXXX
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create cloud-run-source-deploy --repository-format=docker --location=us-central1
# new projects: Cloud Build runs as the compute default SA, which starts with no permissions
SA="$(gcloud projects describe modelmap-XXXXXX --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
for r in roles/cloudbuild.builds.builder roles/run.builder roles/artifactregistry.writer roles/storage.objectViewer roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding modelmap-XXXXXX --member="serviceAccount:$SA" --role="$r"; done
gcloud run deploy modelmap --source . --region us-central1 --allow-unauthenticated \
  --memory 1Gi --cpu 1 --concurrency 40 --timeout 300 --min-instances 0 --max-instances 2 --port 7860 \
  --set-env-vars MODELMAP_WORKERS=1,MODELMAP_TRUST_PROXY=1,MODELMAP_MAX_INFLIGHT=4
```

Measured there (1 vCPU, request-based CPU, `min-instances 0`):

| | |
|---|---|
| Cached graph (gallery baked into the image) | ~120 ms end to end |
| Landing + gallery interactive, first visit | ~5 s (2 MB app download; immutable-cached after) |
| Gallery card → rendered graph | ~0.8 s |
| **First** uncached extraction on a fresh instance | **30–40 s** — the worker's first `import torch` streams ~1 GB of image layers (Cloud Run lazy-loads the image) |
| Subsequent uncached extractions on that instance | 4.5–7.5 s (~2× local; 1 slow vCPU) |
| VLM (shallow twin) on a warm instance | ~7 s |

Custom domain: `modelmap.cc` is mapped with `gcloud beta run domain-mappings create --service modelmap
--domain modelmap.cc --region us-central1` (after a one-time Search Console verification of the domain
for the deploying Google account); DNS at the registrar carries Google's four A / four AAAA records
for `@` and `CNAME www → ghs.googlehosted.com`. Google issues and renews the TLS certificate.

The image bake (`modelmap warm` at build time) covers the classics *and* whatever is trending on the Hub at build time; the landing page refreshes the trending list hourly at runtime, and newer entries extract on first visit.

Notes: instances keep their cache while alive (`cache_entries` grows), but every new instance
starts with only the baked gallery. Runtime warming (`MODELMAP_WARM`) does not help here — CPU is
throttled between requests — which is why the Dockerfile bakes the warmed gallery in. To remove
the first-extraction penalty you'd pay for `--min-instances 1 --no-cpu-throttling` (~$10–15/mo);
for a free trial, accept it. `--max-instances 2` caps any surprise spend. Tear down with
`gcloud run services delete modelmap --region us-central1` or delete the project.

## Keeping the cache across instances and deploys

By default the graph cache lives on the instance's own disk: every cold start and every deploy begins
again from the gallery baked into the image, and a burst of first visits re-extracts the same models —
which is exactly when the Hub rate-limits a shared egress IP (in one month of production logs, 32 of
43 failed requests were Hub `429`s surfacing as `503`). A cache that outlives the instance removes most
of those Hub calls. On Cloud Run that is a Cloud Storage bucket mounted as a volume:

```bash
gcloud storage buckets create gs://modelmap-XXXXXX-graphs --location us-central1 --uniform-bucket-level-access
SA="$(gcloud projects describe modelmap-XXXXXX --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
gcloud storage buckets add-iam-policy-binding gs://modelmap-XXXXXX-graphs \
  --member="serviceAccount:$SA" --role=roles/storage.objectUser
gcloud run services update modelmap --region us-central1 --execution-environment gen2 \
  --add-volume name=graphs,type=cloud-storage,bucket=modelmap-XXXXXX-graphs \
  --add-volume-mount volume=graphs,mount-path=/data/shared \
  --update-env-vars MODELMAP_CACHE=/data/shared,MODELMAP_CACHE_SEED=/data/graphs
```

`MODELMAP_CACHE_SEED` keeps the image's baked gallery readable underneath, so a fresh bucket costs
nothing and each new image's freshly baked trending models are there from the first request. Entries
carry the transformers and modelmap versions that produced them (`extractor` in the sidecar and in
`/api/health`), so a bucket shared across deploys does not pin yesterday's fallback views: they are
re-extracted behind the next request once the deployment is newer.

Status and caveats: the flags above are checked against `gcloud` 559's help, and the cache code is
covered by tests on a local disk — **this recipe has not been run against the live service yet**. A
bucket mount is Cloud Storage FUSE: every read is an object GET (expect tens of ms instead of
microseconds per cached graph), renames are copy-then-delete (the cache's temp-file-then-rename
writes stay correct, just not atomic), and the `/models` catalog reads every entry when it rebuilds
(once per 5 minutes at most) — fine for hundreds of entries, worth measuring past a few thousand.
Roll back with `--remove-volume-mount /data/shared --remove-volume graphs --remove-env-vars
MODELMAP_CACHE_SEED --update-env-vars MODELMAP_CACHE=/data/graphs`. On platforms with real volumes (Fly, a VPS) none of this is needed:
mount the volume at `/data` as before.

The other half of the same problem is `MODELMAP_HF_TOKEN` (see the table above): a fine-grained read
token **with access to no repos**, stored as a secret —

```bash
gcloud services enable secretmanager.googleapis.com
printf %s "$TOKEN" | gcloud secrets create modelmap-hf-token --data-file=-
gcloud secrets add-iam-policy-binding modelmap-hf-token --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor
gcloud run services update modelmap --region us-central1 --update-secrets MODELMAP_HF_TOKEN=modelmap-hf-token:latest
```

## Staying current with the Hub

How many of today's trending models get a real map is decided almost entirely by how old the pinned
transformers is. Measured on one day's top 20: 3 full maps of 18 mappable under transformers 5.16.1,
8 of 17 under 5.26.0 — the same code, ten releases apart. Deployed, with GGUF repos taking their
architecture from the model they quantize, the next day's list read 10 of 16.

- **`/api/health` → `extractor`** says which transformers and modelmap a deployment maps with.
- **The daily canary** (`.github/workflows/canary.yml`, `scripts/canary.py`) reports *coverage* —
  `(full + structural) / (full + structural + weights)` over the Hub's trending list — and a table of
  why each fallback happened (unknown model type, custom code, GGUF architecture, …). It exits 1 on
  any broken row and 2 when coverage is under `--min-coverage` (the workflow uses `0.25`), so a quiet
  slide into "the site answers, but with the fallback view" is a red run.
- **The weekly bump** (`.github/workflows/bump.yml`) re-locks transformers / huggingface-hub /
  tokenizers, runs the test suite, runs the canary against both production and a server built from
  the new lock, and opens a pull request whose body is that before/after comparison. The pull request
  needs *Settings → Actions → General → "Allow GitHub Actions to create and approve pull requests"*;
  without it the branch is still pushed and an issue carries the same numbers with a link to open the
  pull request by hand. It never deploys: merging and `gcloud run deploy` stay manual.

## Other platforms

Any host that runs a container works. Notes per popular target:

- **Fly.io / Railway / Render**: `Dockerfile` as-is; attach a 1 GB volume at `/data`;
  set `MODELMAP_WARM=1`; 1 GB RAM machine → `MODELMAP_WORKERS=1`.
- **Hugging Face Space (Docker)**: fits the theme; port 7860 already; `scripts/deploy_space.py`
  creates and updates it. Docker Spaces now require a PRO subscription ($9/mo) — the free tier
  only hosts static Spaces.
- **VPS**: `docker compose up -d` behind Caddy/nginx; Caddy gives TLS for free.

## Publishing the CLI

```bash
uv build            # dist/*.whl includes the built SPA (run `cd web && npm run build` first)
```
The name `modelmap` on PyPI belongs to an unrelated project (since 2026-11-25), so `uv publish` needs another
`[project] name` first; the import package and the `modelmap` command can keep theirs. Until then people run it
from GitHub — `uvx --index https://download.pytorch.org/whl/cpu --from git+https://github.com/lizhaoliu/modelmap modelmap` —
which has no web UI, because the build is not in the repository.
The `--index` flag pins the CPU torch wheel (~200 MB) instead of the CUDA build (~2.5 GB).
CI builds the wheel on every push and attaches it to GitHub releases.
