# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyCostOptiCap is a Python/Flask web application for infrastructure cloud cost optimization. It uses multi-linear regression (closed-form solution and TensorFlow neural network) to predict and optimize costs for Virtual Machines (VMs) and Bare Metal (BM) servers based on host count, CPU count, and database size.

## Running the Application

```bash
# Install dependencies (no requirements.txt exists; install manually)
pip install flask pandas numpy tensorflow matplotlib mpld3 pygal

# Run the main Flask app
python CloudCostOptiCap/graph.py
# Access at http://localhost:5000
```

The app expects CSV uploads with columns: `HOST #`, `CPU #`, `DataBase SIZE TB`, `Total Y Cost`.

## Architecture

**Main app:** `CloudCostOptiCap/graph.py` — Flask server with two routes:
- `GET /` → renders `charts.htm` template (template file not included in repo)
- `POST /drawChart` → accepts CSV upload, runs ML pipeline, returns interactive HTML chart

**ML Pipeline (in graph.py):**
1. CSV → Pandas DataFrame → shuffle (SEED=456) → feature extraction
2. Train/test split: first 130 rows train, remainder test (hardcoded)
3. `closed_form_rmse()` — numpy linear algebra closed-form solution
4. `tf_multi_layers()` — TensorFlow gradient descent training (5000 epochs, LR=0.2)
5. Matplotlib figure → mpld3 HTML conversion → returned to browser

**Cost functions:** `eval_rmse()` for BM servers, `eval_mae()` for VMs. The TF model uses MAE by default (`USE_MAE=True`).

**`CloudCostOptiCap/uio/`** — supplementary Flask apps for visualization experiments (pygal charts, matplotlib plots, weather data). These are standalone scripts, not imported by the main app.

## Known Issues

- Uses TensorFlow v1 API (`tf.placeholder`, `tf.Session`) — not compatible with TF2 without `tf.compat.v1`
- `df.as_matrix()` is deprecated in modern pandas — use `.values` or `.to_numpy()`
- `uio/at.py` uses `urllib2` (Python 2 only)
- No `requirements.txt`, no tests, no `.gitignore`
- `charts.htm` template is referenced but not included in the repo
- Train size (130) is hardcoded — will break if CSV has fewer rows
