---
name: coralnet-scraping
description: Use for the live CoralNet (coralnet.ucsd.edu) scraper — running or tuning `coralnet-refresh` image_list jobs, choosing shard / worker / browse-worker counts, checking whether CoralNet is up before launching, or diagnosing why a scrape fails (page-1 browse timeouts, large sources, "scrape_failed_or_empty", no-HTTP-response outages, throttling under concurrency). Captures how the CoralNet website responds to image size and load. Trigger whenever a CoralNet scrape times out, fails on big sources, or you're deciding how many parallel workers are safe — the defaults are NOT safe at high concurrency. CoralNet-specific — NOT for generic web scraping. For reading the ETL parquet OUTPUTS (audit counts, image_list sizes, which AWS profile/path) use the /coralnet-etl skill instead.
---

# CoralNet scraping: image size & load behavior

CoralNet (`coralnet.ucsd.edu`) is a slow, shared research site. The scraper's
throughput and failure modes are dominated by **how the website responds under
load**, not by our code's CPU. This skill captures the operational behavior
learned during the issue #130 `image_list.csv` remediation so you don't relearn
it the hard way. The repo-side companion is the `coralnet-refresh` section
("Image-list refresh") in `wiki/CoralNet-ETL.md`.

## TL;DR — safe defaults

- **Confirm CoralNet is responding before you launch anything** (see next
  section). The site has availability dips where it accepts TCP connections but
  returns no HTTP response — every job then dies at login. This is the single
  most common reason a batch fails wholesale, and no amount of tuning fixes it.
- **Use 2–3 shards (`workers`), not 7+.** When CoralNet *is* up, concurrency is
  the main lever; piling on shards makes page-1 timeouts worse, not better.
- **Budget runtime by source size:** per-source ≈ `pages × ~5 s`, 20 images/page.
  A 79 k-image source ≈ 5.5 h. Set `max_runtime_hours` to ~12 and keep each huge
  source on its own shard.
- **A failed scrape is usually CoralNet (down or slow page 1), not a code bug.**
  Check site reachability and the `page=1 browse … ReadTimeout` logs before
  changing anything.

## Before you launch: is CoralNet even up?

CoralNet is a shared academic site that periodically becomes unresponsive —
including site-wide, not just for our egress IP. The tell: TCP connects in
milliseconds but **no HTTP response ever comes back** (TTFB never arrives). Probe
it first from anywhere:

```bash
curl -s -o /dev/null \
  -w "http=%{http_code} connect=%{time_connect}s ttfb=%{time_starttransfer}s total=%{time_total}s\n" \
  --max-time 100 https://coralnet.ucsd.edu/accounts/login/
```

- `http=200 … ttfb<5s` → site is healthy, go ahead.
- `connect` fast but `ttfb=0.000 … total=100s timeout … http=000` → **CoralNet is
  down/degraded.** Do NOT launch — jobs will fail at login. Wait and re-probe
  later; hammering a struggling site only makes it worse (and may get the IP
  throttled). This was observed during #130: a low-concurrency (2-shard) test
  failed at login because the site went unresponsive *site-wide* mid-test, which
  a local `curl` confirmed.

Because the network path from SageMaker differs from your laptop, a local probe
that *succeeds* doesn't fully guarantee the job will — but a local probe that
*fails* is a hard stop.

## Why page 1 is the bottleneck

`CoralNetDownloader.get_images` must fetch **page 1 first** — it reads the page
size from page 1, then fans out `?page=2..N` in parallel. (The fan-out happens only when
`browse_workers > 1` and `total_images_hint` exceeds page 1's size; otherwise it follows next-page
links one at a time. `coralnet-refresh` passes the S3 file count as the hint.) CoralNet renders the
browse listing server-side, and for a large source that first render can exceed
the client read timeout (`_PAGE_GET_TIMEOUT`, 90 s). When page 1 times out, the
**entire source fails** (`scrape_failed_or_empty`) before the fast parallel phase
even begins. Everything downstream depends on page 1 returning.

## It's load-dependent, not a clean size cutoff

Don't assume "small = safe." Page-1 latency tracks CoralNet's *current load*, so
the same source can succeed one run and fail the next. Observed in #130:

| Source | Images | Outcome |
|--------|--------|---------|
| s3371  | 30,598 | ✅ succeeded |
| s373   | 29,485 | ❌ page-1 timeout |
| s4957  | 15,634 | ✅ succeeded |
| s3496  | 8,999  | ❌ page-1 timeout |

A 30 k source beat a 29 k one; a 9 k lost to a 16 k. Size raises the *odds* of a
timeout but does not determine it. Treat large sources (> ~20 k images) as
timeout-prone and expect to iterate.

## Thundering herd — the trap

Launching many shards makes ~N heavy browse requests hit CoralNet at the same
instant. Because failures **fail fast (~6 min/source) in lockstep**, the shards
stay synchronized and keep colliding on each next source. A refresh batch made up
*only* of previously-failed (already timeout-prone) sources can fail close to
100 % at 7 workers — exactly what happened in #130. Fewer shards = less
simultaneous load = page 1 actually returns.

## Retries don't rescue a slow page 1

The `_with_retry` wrapper (3 attempts; 30 s / 60 s backoff; covers `Timeout`,
`ConnectionError`, `ChunkedEncodingError`, and 5xx) fixes *transient* blips. It
does **not** help when page-1 latency consistently exceeds 90 s — all three
attempts hit the same wall. Fixed backoff also means concurrent shards retry in
lockstep and re-collide. So "add more retries" is not the fix; reducing
concurrency (and, in code, a longer page-1 timeout) is.

## Running a refresh job

The job is the `coralnet-refresh` SageMaker processing task, sharded over a source
CSV. Keep concurrency low:

```yaml
# sagemaker/runs/<run>.yaml
processing:
  container_args: [--task=coralnet-refresh, --browse-workers=10, --verbose]
  shard:
    items_from: coralnet_refresh_sources.csv
    items_column: source_id
    workers: 2          # 2–3, NOT 7+
    per_worker_arg: --source-ids
```

`--browse-workers` is the *intra-source* page fan-out (parallel `?page=N` once
page 1 is in); `workers` is the *inter-source* shard count that determines load on
CoralNet. They are different knobs — turn `workers` down, leave `--browse-workers`
around 10.

Launch (credentials come from `.env` via `${VAR}` expansion — see
`wiki/CoralNet-ETL.md`):

```bash
set -a && . ./.env && set +a
AWS_PROFILE=wcs-launcher uv run --extra sagemaker python scripts/launch_processing.py \
  --run-config sagemaker/runs/<run>.yaml \
  --config-dir sagemaker/configs/coralnet-refresh/ --no-wait
```

## Monitoring & triage

Per-source results (the `Done`/summary lines the script emits):

```bash
P=<job-name-prefix>   # e.g. mermaidseg-coralnet-refresh-2w-20260621T213610Z
aws logs filter-log-events --profile wcs-launcher --region us-east-1 \
  --log-group-name /aws/sagemaker/ProcessingJobs --log-stream-name-prefix "$P" \
  --filter-pattern '"uploaded="' --query 'events[].message' --output text \
  | tr '\t' '\n' | grep -oE 's[0-9]+: existing.*' | sort -u
```

Is page 1 the problem? Look for page-1 timeouts and whether the fan-out ever
started (highest page index > 0 means page 1 loaded):

```bash
aws logs filter-log-events ... --filter-pattern '"page=1 browse"' ...   # timeouts
aws logs filter-log-events ... --filter-pattern '"Fetching images"' ... \
  | grep -oE 'Fetching images: [0-9]+page' | grep -oE '[0-9]+' | sort -rn | head -1
```

Build the re-run list (failed = all sources minus the ones that logged
`uploaded=True`), then relaunch with low `workers`.

Per-source image counts (S3 vs CoralNet) come from the **audit parquet**, not the
job logs — read it with the `mermaid-core` profile (the `wcs-launcher` launcher
role can't read it). See `/coralnet-etl` → "Reading the ETL parquets on S3" for
paths and columns (`n_images_s3`, `n_unique_images_annotated`, etc.).

## Cost / runtime sanity

`ml.m5.xlarge` ≈ $0.23/instance-hour, billed per-second. Total cost ≈ (sum of all
shard runtimes) × rate — sharding cuts wall-clock, not total billed compute. A
full refresh of the large sources is single-digit dollars; the binding constraint
is the `max_runtime_hours` ceiling, not money.

## Robustness already shipped (issue #130)

The scraper now has these built in — know they exist so you don't re-diagnose
already-solved failure modes:

- **Login retry** — the login GET+POST round-trip is wrapped in `_with_retry`, so
  a brief CoralNet blip at startup no longer instakills the job. Invalid
  credentials still fail fast (not retried).
- **Broadened transient set** — `_with_retry` retries `Timeout` (connect + read),
  `ConnectionError`, `ChunkedEncodingError`, and 5xx; 4xx propagates.
- **Jittered backoff** — retry sleeps are randomized over `[0.5×, 1.5×]` so
  concurrent shards desync instead of stampeding.
- **Pre-flight reachability gate** — `refresh` `main()` calls
  `downloader.is_coralnet_reachable()` and exits 2 (no login, no scrape) when the
  site is down/5xx. **Exit code 2 means "CoralNet was down" — wait and retry, it's
  not a code bug.**
- **Per-shard startup jitter** — `--startup-jitter-seconds` (default 30) sleeps a
  random 0..N before the first request so simultaneously-launched shards desync.
- **Per-page graceful degradation** — in the parallel fan-out, a page that
  exhausts retries is skipped (not fatal); the coverage guard rejects a short list.

## Still pending (mention if asked to "fix it properly")

- **Size-aware page-1 timeout** — scale `get_images`'s page-1 read timeout with
  `total_images_hint`, mirroring `export_prep_timeout_seconds` (note the hint is currently the S3
  file count, which is low for exactly the truncated sources this targets), so a big source's
  slow first render isn't cut off at the flat 90 s. This is the remaining gap for
  the largest sources when CoralNet is merely slow (not down).

## Is there a faster way to scrape? (investigated — no)

A history sweep (branches, 25+ stashes, worktrees) found **no faster or
alternative scraping path**: no GraphQL, no sitemap, no bulk-export API, and no
larger page-size parameter — CoralNet's browse page size of **20 is fixed** (the
code already derives `n_pages` from the *observed* page-1 size, so it adapts if
that ever changes). The current sequential-page-1-then-parallel-`?page=N` fan-out
**is** the optimized approach (proven live by `test_browse_page_param_direct_pagination`).
The `/async_media/*_ajax/` endpoints seen in CoralNet's HTML are just the
export-generation poll the annotation export already uses, not a browse shortcut.
A Playwright browser scraper exists in an old `feat/79-coralnet-etl` stash but it's
headed + `slow_mo`'d (debug, slower). Bottom line: the bottleneck is CoralNet's
server-side render latency, not our method — tune concurrency and timeouts, don't
chase a different endpoint.
