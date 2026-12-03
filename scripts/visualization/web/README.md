# LoRA gradient gallery

Read-only website for PNGs and render manifests produced by render_gradients.py.
Uses Python 3.8+ stdlib only; no model, GPU, torch, external assets or database.

Run from the repository root on the machine storing the heatmaps:

~~~bash
CUDA_VISIBLE_DEVICES='' python3 -B scripts/visualization/web/server.py \
  --heatmap-run-dir '/absolute/path/heatmaps/<experiment>/<tune-run>' \
  --port 18766
~~~

The server binds only to loopback. From the local machine:

~~~bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18765:127.0.0.1:18766 955
~~~

Open http://localhost:18765 . Keep that tunnel alive while viewing.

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
