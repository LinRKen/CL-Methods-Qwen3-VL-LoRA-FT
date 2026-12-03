# LoRA gradient gallery

Read-only website for the PNGs and render manifests produced by render_gradients.py.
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

Features: task/layer/module/A/B filters, parameter search, URL-preserved filters,
pagination, large-image/two-column layout, modal with zoom and keyboard navigation,
original image/download links, and manifest links. Before/after panels share each
image's color range; ranges may differ between images. No new gradients are computed.

Only three static assets, the root HTML, catalog/health/render manifests, and PNGs
explicitly listed by those manifests are served. Other paths return 404. If the
input folder has multiple render IDs per task, select a run with one render per
task rather than silently selecting one. Restart after changing source manifests.

Runtime PID and log files belong in the external visualization/web directory,
not in the source tree. Stop only the process whose saved PID and command match
this server and selected experiment. Existing training/rendering records are read-only.
