# Advanced Visualization Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Add interactive, statistically sound, session-owned dataset visualizations to Melyron's existing Results workspace.

**Architecture:** Extend the existing FastAPI visualization service and owner-checked route; return only bounded chart data and readouts. Extend the existing Results workspace, DatasetPicker context, SVG renderer, and exports without adding a parallel page or mutating session data.

**Tech Stack:** FastAPI, pandas, NumPy, SciPy, Pydantic, Next.js, React, TypeScript, native Node test runner, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-advanced-visualization-lab-design.md`

## Global Constraints

- “The Lab must operate on the currently selected, owner-authorized Dataset Session.”
- “Keep Dataset identity based on Session ID, never filename.”
- “Use bounded data retrieval and sampling where necessary. Avoid loading an unbounded full Dataset into the browser.”
- “Visualization settings must never modify the original Dataset.”
- “Any cleaning or transformation that changes Dataset data requires a preview and explicit user approval.” No cleaning or data transformation is in this plan.
- “Establish sensible limits for rows, numeric features, chart points, and correlation computation.” Use at most 100 summarized columns, 24 categories, 2,000 scatter points, 10,000 KDE observations, 120 KDE evaluation points, 12 correlation features, and 100,000 rows for correlation.
- “Do not add an LLM or AI-provider dependency.”
- “Do not require an external API key.”
- “Do not start Ruff or Docker.”
- “Do not modify unrelated Model Registry, Playground, Dataset Lifecycle, or Report functionality.”
- “Preserve all existing worktree changes and deleted files.”
- “Do not stage or commit.” Never run git reset, clean, checkout, or stash.
- Run the focused backend/frontend tests, frontend TypeScript checking, and `git diff --check`.
- “Do not begin Task 08.”

## Review Focus

- All-missing or constant numeric columns must produce an explicit empty/invalid density state rather than a fabricated curve. Cover in Task 1's density validity tests.
- Range filters with non-finite or reversed bounds must fail clearly and must not silently change the filtered data. Cover in Task 1's range validation tests.
- Correlation pairs with fewer than three jointly valid rows or a constant column must have no coefficient, not a heatmap value of zero. Cover in Task 1's pairwise validity tests.
- Category explosion, correlation feature overflow, and oversized input must keep payload/calculation bounds visible. Cover in Task 1's cap and sampling tests.
- Switching Session IDs or chart settings must not show stale readouts or reuse another session's rows. Cover in Task 2's Session isolation test and Task 3's selected-response/readout tests.

---

## File Structure

- `backend/app/services/visualization_service.py` — pure bounded chart aggregation, filtering, and statistical metadata.
- `backend/app/api/routes/visualizations.py` and `backend/app/schemas/visualizations.py` — validated query contract and response fields; existing owner check remains the authority boundary.
- `backend/tests/test_visualization_service.py` — numeric behavior, limits, and invalid input.
- `backend/tests/test_visualization_routes.py` — owner authorization, Session ID isolation, and read-only source data.
- `frontend/src/features/results/visualization/visualization-types.ts` and `visualization-api.ts` — typed controls and query parameters.
- `frontend/src/features/results/visualization/visualization-state.ts` — pure feature selection and readout derivation for focused frontend tests.
- `frontend/src/features/results/visualization/results-visualization-workspace.tsx` — chart controls, loading/error/empty states, and contextual readouts within current Results context.
- `frontend/src/features/results/results-page.tsx` — mount the session-driven lab independently of whether a selected run has completed.
- `frontend/src/features/results/visualization/visualization-chart.tsx` — histogram/KDE, scatter encodings, Tukey box plot, and pairwise-valid correlation renderers.
- `frontend/src/features/results/visualization/export-utils.ts` — CSV export of the returned chart data alongside existing SVG/PNG export.
- `frontend/src/app/globals.css` — practical responsive control/readout styling, using existing theme tokens.
- `frontend/tests/visualization-state.test.mjs` and `frontend/tests/visualization-export.test.mjs` — readout/selection behavior and CSV output.

## Task 1: Statistical backend calculations

**Files:**
- Modify: `backend/app/services/visualization_service.py`
- Test: `backend/tests/test_visualization_service.py`

**Interfaces:**
- Extend `build_visualization(frame, *, chart, x, y, group, size, bins, bin_width, histogram_mode, value_min, value_max, x_min, x_max, y_min, y_max, group_a, group_b, fit, limit, features, training_state)`; keep existing keyword defaults compatible.
- Chart results continue to expose `data`, `meta`, `x`, `y`, `group`, `row_count`, `sample_count`, `sampled`, and `limitations`. Add `size` for the selected point-size feature. Put chart statistics in `meta.statistics`.
- Preserve category-frequency, missingness, and evaluation results unless a shared bound needs disclosure.

- [x] **Step 1: Add failing service tests** for count and normalized-density histograms with inclusive value filtering and count/width bins; KDE with and without Normal fit and valid/invalid 95% mean intervals; scatter axis filters, categorical A/B, color and size values, and 2,000-point cap; Tukey linear quartiles, observed whiskers, and outliers; pairwise Pearson valid counts, insufficient rows, constant columns, the 12-feature cap, missing data, empty frames, and invalid combinations.
- [x] **Step 2: Run the focused tests and confirm they fail**: `pytest tests/test_visualization_service.py -q` from `backend/`.
- [x] **Step 3: Implement finite-value selection, inclusive range validation, histogram count/density aggregation, deterministic KDE sampling, Normal PDF and t interval metadata, bounded scatter encodings, Tukey box statistics, and pairwise-complete Pearson coefficients** in `visualization_service.py`. Use SciPy already present in backend requirements; do not add a dependency.
- [x] **Step 4: Re-run `pytest tests/test_visualization_service.py -q` from `backend/` and confirm all service tests pass.**

## Task 2: Owner-checked API contract and Session isolation

**Files:**
- Modify: `backend/app/api/routes/visualizations.py`
- Modify: `backend/app/schemas/visualizations.py`
- Create: `backend/tests/test_visualization_routes.py`

**Interfaces:**
- GET `/visualizations/{session_id}` retains `chart`, `x`, `y`, `group`, `bins`, `limit`, and `run_id`; adds `size`, `bin_width`, `histogram_mode`, `value_min`, `value_max`, `x_min`, `x_max`, `y_min`, `y_max`, `group_a`, `group_b`, `fit`, and `features`.
- `VisualizationResponse` includes the service's optional `size` field, with only JSON-safe chart data and metadata.
- Authorization continues to resolve the canonical Session ID and verify `session.user_id == current_user.id` before loading storage.

- [x] **Step 1: Add failing route tests** showing owner access returns data from that exact Session ID, same-named sessions remain isolated, another owner's session returns 404, invalid chart controls return 422, and a request leaves the stored frame unchanged.
- [x] **Step 2: Run `pytest tests/test_visualization_routes.py -q` from `backend/` and confirm the contract tests fail where expected.**
- [x] **Step 3: Add bounded query validation/forwarding and align the response schema** in the existing route and schema; keep the pre-load owner check and read-only loading path.
- [x] **Step 4: Run `pytest tests/test_visualization_routes.py tests/test_visualization_service.py -q` from `backend/` and confirm both suites pass.**

## Task 3: Interactive Results workspace and chart rendering

**Files:**
- Modify: `frontend/src/features/results/visualization/visualization-types.ts`
- Modify: `frontend/src/features/results/visualization/visualization-api.ts`
- Create: `frontend/src/features/results/visualization/visualization-state.ts`
- Modify: `frontend/src/features/results/visualization/results-visualization-workspace.tsx`
- Modify: `frontend/src/features/results/results-page.tsx`
- Modify: `frontend/src/features/results/visualization/visualization-chart.tsx`
- Modify: `frontend/src/app/globals.css`
- Test: `frontend/tests/visualization-state.test.mjs`

**Interfaces:**
- `VisualizationQuery` uses camelCase equivalents of the Task 2 query fields; the API serializes them to the route's snake_case names.
- `VisualizationResponse` carries optional selected `size`, finite chart data, bounded columns, and `meta.statistics`.
- `toggleCorrelationFeature(features: string[], feature: string, max = 12): string[]` adds/removes a selected feature without exceeding `max`.
- `visualizationReadouts(response: VisualizationResponse): Array<{ label: string; value: string; detail?: string }>` derives only meaningful finite readouts from the current response.
- Results already supplies the current selected Session ID and access token; do not add a route or another DatasetPicker.

- [x] **Step 1: Add failing frontend state tests** for feature selection cap/removal, dynamic readouts across changed responses, missing/constant values, A/B counts, sample disclosure, and no misleading readouts for empty results.
- [x] **Step 2: Run `node --test frontend/tests/visualization-state.test.mjs` and confirm it fails before the state implementation.**
- [x] **Step 3: Implement the query serialization and pure selection/readout helpers** in the visualization API/state modules.
- [x] **Step 4: Add chart-specific controls** for bin count/width, histogram count/density mode, histogram/density value range, scatter X/Y ranges, group/color selection, point size, A/B categories, and up to 12 correlation features. Add reset controls and show limits and statistical interpretation near the relevant chart.
- [x] **Step 5: Render KDE with optional Normal fit and mean interval; render true Tukey boxes with outlier marks; encode scatter color/size and A/B series; distinguish unavailable correlation cells from zero.** Keep existing category, missingness, and evaluation renderers intact.
- [x] **Step 6: Add responsive styles using existing CSS variables and keep controls compatible with Light/Dark theme.**
- [x] **Step 7: Run `node --test frontend/tests/visualization-state.test.mjs` and `npm run typecheck --prefix frontend`; confirm both pass.**

## Task 4: Chart-data export and final verification

**Files:**
- Modify: `frontend/src/features/results/visualization/export-utils.ts`
- Modify: `frontend/src/features/results/visualization/results-visualization-workspace.tsx`
- Create: `frontend/tests/visualization-export.test.mjs`

**Interfaces:**
- `visualizationCsv(data: Array<Record<string, unknown>>): string` serializes the current response rows with stable union-column order and CSV escaping; UI download contains only the returned chart data.
- Preserve current SVG and PNG exports.

- [x] **Step 1: Add failing CSV tests** for headers, commas/quotes/newlines, nulls, empty arrays, and values already bounded by the response; confirm original source data is not part of the export contract.
- [x] **Step 2: Run `node --test frontend/tests/visualization-export.test.mjs` and confirm it fails before implementation.**
- [x] **Step 3: Implement CSV serialization and a CSV export action** using the current visualization response data, without sending a mutation request.
- [x] **Step 4: Run the focused backend suites:** `pytest tests/test_visualization_service.py tests/test_visualization_routes.py -q` from `backend/`.
- [x] **Step 5: Run focused frontend tests:** `node --test frontend/tests/visualization-state.test.mjs frontend/tests/visualization-export.test.mjs`.
- [x] **Step 6: Run `npm run typecheck --prefix frontend` and `git diff --check`; confirm no unrelated path was changed and no working-tree change was staged or discarded.**

## Execution Notes

- Use native inline execution: the requested work is already authorized for autonomous implementation, and the task's current working tree contains pending user edits and untracked shared DatasetPicker files that this feature depends on. A clean worktree from `main` would omit those prerequisite changes, so record that isolation ruling and work only in the current repository while preserving all pre-existing changes.
- The design check's questions were resolved in the spec: A/B means two selected category levels overlaid as series with per-series counts/correlations; scatter ranges filter the plotted X and Y axes, and the category selection filters A/B. Histogram/density use one inclusive value range.
- Do not stage or commit.
