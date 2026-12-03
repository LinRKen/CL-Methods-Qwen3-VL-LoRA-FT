# LoRA gradient gallery

Read-only website for PNGs and render manifests produced by render_gradients.py.
Uses Python 3.8+ stdlib only; no model, GPU, torch, external assets or database.

Run from the repository root on the machine storing the heatmaps:

~~~bash
CUDA_VISIBLE_DEVICES='' python3 -B scripts/visualization/web/server.py \
  --heatmap-run-dir '/absolute/path/heatmaps/<experiment>/<tune-run>' \
  --parameter-difference-run-dir '/absolute/path/parameter-differences/<experiment>/<tune-run>' \
  --port 18766
~~~

The deployed gallery listens at fixed IPv4 127.0.0.1:18766 and is published
through Cloudflare Tunnel vis-hub at https://vis-lora.linrken.top (public access).
Keep this address/port when restarting. Do not change Cloudflare configuration or
restart cloudflared for gallery updates. All frontend resources use same-origin
paths. CSP intentionally prevents iframe embedding; use links from navigation pages.
New sites use vis-<name>.linrken.top and a separate IPv4 loopback port, avoiding
18766, 18080 and other occupied ports. Report the new port/subdomain for routing.

## Display modes

Render all modes first using the CPU-only renderer:

~~~bash
CUDA_VISIBLE_DEVICES='' python scripts/visualization/render_gradients.py \
  --record-dir '/absolute/path/gradient-records/<experiment>/<tune-run>/<job>' \
  --output-root '/absolute/path/new-heatmaps' --all-normalizations
~~~

Point the server at the resulting experiment/tune-run folder. Each task must have
one completed render manifest. Do not place multiple render IDs in that task folder.
The gallery defaults to shared-symlog when all plots provide it. Select a mode above
the cards or inside the large-image viewer; the selection persists in the URL.

| Mode | Color mapping | Interpretation |
| --- | --- | --- |
| shared-symlog | Shared symmetric-log mapping, base 10; linear near zero | Retains sign and zero, exposes small gradients, colorbar shows original units |
| independent-linear | Each panel displays g / max(abs(g)) on [-1,1] | Compare structure only; matching colors do not imply matching absolute gradients |
| shared-linear | Shared symmetric linear range from both panels' maximum absolute gradient | Compare absolute magnitudes; small gradients may look white |

For symlog the default linear threshold is shared_max_abs * 1e-4. Configure it
with --symlog-linthresh-ratio. The threshold and mapping are recorded in the manifest
and colorbar. Zero-region ticks are omitted when they would be inside the linear
threshold, avoiding overlapping logarithmic labels.

For all-zero pairs the displayed range uses a finite placeholder while raw max/RMS
remain zero. Missing gradients remain missing; they are never replaced with zeros.
No values are clipped or removed. Only display arrays/color mappings change.
Original safetensors remain unchanged. Exported PNGs include mode and raw max/RMS.

The website shows original max(abs(g)), RMS, P99(abs(g)), and after/before RMS ratio.
Statistics are computed before display transforms and do not change with modes.
Shared scales apply within a before/after pair; ranges can differ across parameters
and tasks. Legacy single-linear manifests remain supported and expose one mode;
missing legacy statistics are explicitly indicated.

Other features: task/layer/module/A/B filters, parameter search, URL-preserved filters,
pagination, large-image/two-column layout, zoom and keyboard navigation, image/download
links for the selected mode, and manifest links. No gradients are recomputed.

Only static assets, catalog/health/render manifests, and exact PNGs listed by those
manifests are served. Other paths return 404. Restart after changing source manifests.
Runtime PID and log files belong in the external visualization/web directory,
not in the source tree. Stop only the process whose saved PID and command match
this server and selected experiment. Existing training records are read-only.

## Gradient comparison and parameter difference

The independent “展示内容” selector sits next to “显示模式” and is also available
in the image viewer. The default is the before/after gradient comparison. When a
matching parameter render root is supplied, the second option is final − step1 LoRA
parameter difference. Both selectors persist in the URL and keep filters, page and
the other selection.

Render parameter differences separately from the existing gradient comparison:

~~~bash
CUDA_VISIBLE_DEVICES='' python scripts/visualization/render_gradients.py --record-dir '/absolute/path/gradient-records/<experiment>/<tune-run>/<job>' --output-root '/absolute/path/parameter-differences' --view parameter-difference --all-normalizations
~~~

Start the gallery with the existing --heatmap-run-dir and the matching
--parameter-difference-run-dir '/absolute/path/parameter-differences/<experiment>/<tune-run>'.
Each task directory must contain exactly one completed render manifest. Both roots must
refer to the same experiment/run and task set; per-task source-record SHA-256, parameter
names and shapes are checked before the second option is exposed. An old tune without
step1 parameter snapshots cannot be combined with a new final adapter. Without the
optional parameter root, comparison-only galleries continue to work.

The trainer saves full LoRA A/B weights immediately after the first successful
optimizer update (step1) and at training end (final). It computes raw
ΔW = final − step1 before display mapping:

- shared-symlog: symmetric-log color mapping based on max(abs(ΔW)); values stay in original parameter units.
- independent-linear: ΔW / max(abs(ΔW)) on [-1,1], structure only.
- shared-linear: symmetric linear mapping based on max(abs(ΔW)); compares absolute parameter-change magnitudes.

The colorbar preserves the sign of the change; positive means a parameter increased,
negative means it decreased. Parameter snapshots and rendered differences must come
from the same successful tune. Older gradient-only records do not provide this view.
Image and download links follow both selections.

Images use public, max-age=86400 for the public site; catalog remains application/json
with no-cache, suitable for Cloudflare edge Brotli. Raw tensors, datasets and unlisted
files are not served.

## Frontend updates and browser/CDN caches

HTML uses same-origin app.js and style.css URLs with automatic SHA-256 query
versions. A script or stylesheet update changes its URL, so a browser or CDN
retaining the previous /app.js cannot mix that script with a newer page. The
server snapshots the matching HTML/JS/CSS bundle at startup and sends no-store
for these three resources. Restart the gallery after changing frontend files;
the fixed IPv4 address/port and Cloudflare route stay the same. Catalog JSON
remains no-cache and public image caching is unchanged.
