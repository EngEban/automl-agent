# Advanced Visualization Lab Design

## Intent

Extend Melyron's existing session-scoped Results visualizations into an interactive exploratory analysis lab. Users select an owner-authorized Dataset Session with the existing shared DatasetPicker, explore bounded chart payloads, inspect relevant statistics, and export chart or chart data. Visualization settings are ephemeral and never alter or persist changes to the source dataset.

## Goals

- Provide configurable histograms (count or density), value-range filters, and numeric summaries.
- Provide a kernel density estimate with optional fitted Normal curve and a statistically valid 95% confidence interval for the mean.
- Provide filtered, sampled scatter plots with color and size encodings and optional A/B category comparison.
- Render Tukey box plots using linear quartiles, 1.5×IQR whisker fences, observed inlier whisker endpoints, and marked outliers.
- Provide Pearson correlation heatmaps with pairwise complete observations and explicit handling of insufficient observations and constant columns.
- Reuse the existing Results page context, DatasetPicker, chart styles, API conventions, and exports; preserve Missingness and Holdout Evaluation charts.
- Keep endpoint reads owner-scoped, use Session ID as identity, and do not persist chart settings or transformed data.

## Non-goals

- A second dataset-selection page or a new route parallel to Results.
- Data cleaning, transformation, or saving derived datasets.
- LLM features, external APIs, a new chart dependency, or redesigning the wider website.
- Changes to Reports, Model Registry, Playground, Dataset Lifecycle, or unrelated Results behavior.

## Constraints and calls left to the builder

- Continue using the existing FastAPI visualization endpoint and SVG chart components.
- Only return bounded chart data and metadata; scatter points and density evaluation points must be capped. Do not send raw dataset rows to the browser.
- Feature summaries and correlation inputs must have explicit limits; disclose when a chart is sampled or a feature/category limit applies.
- Invalid feature combinations and reversed numeric ranges must be rejected clearly. Empty, missing, non-finite, constant, or statistically insufficient inputs must not be rendered as plausible values.
- Existing Results selection already supplies the selected Session ID and the shared DatasetPicker. Changing that Session ID must refresh chart data and available controls.
- Existing working-tree changes and deleted files belong to the user and must be preserved. Do not stage, commit, reset, clean, checkout, or stash.
- Run focused backend and frontend tests, TypeScript checking, and `git diff --check`; do not run Ruff or Docker.

## Approaches

1. **Extend the existing Results visualization workspace (chosen).** It already receives the selected Session ID from the shared picker, and its endpoint already verifies ownership before reading session storage. This keeps selection, run context, exports, and charts in one supported architecture.
2. Add a separate Advanced Visualization route with another DatasetPicker. This would duplicate page and selection lifecycle state without adding a capability the existing workspace lacks.
3. Fetch session rows into the browser and calculate charts client-side. This would send unnecessary raw data, weaken server-side bounds, and duplicate existing backend profiling logic.

## Architecture

The existing visualization service will compute summaries and chart payloads from the selected session's saved frame after the route confirms ownership. The response will carry only chart-ready values, statistics, sample metadata, and limitations. Numeric ranges and chart options are request parameters and do not mutate or persist session data.

The Results workspace will expose controls relevant to the active chart. The SVG renderer will render KDE and optional Normal fit, variable-sized/color-encoded scatter marks, true box plots with whiskers and outliers, and correlation cells that distinguish unavailable pairs. A small pure frontend state/formatting module will keep control and readout behavior testable. Existing SVG/PNG export remains; add CSV export of the currently returned chart data.

For scatter comparison, users choose a categorical color/group column and two distinct category values (A and B). The chart overlays those categories as separate series and reports each series' valid count and Pearson correlation. Scatter numeric range filters apply to the plotted X and Y axes; the A/B choice restricts the categorical group column. Histogram and density use a single inclusive value range. Other features are not implicit filters.

## Statistical assumptions

- Histogram density is normalized so the total bar area over the filtered observations is 1; count bars sum to the filtered valid count.
- KDE uses a Gaussian kernel with Scott's bandwidth and at most 10,000 deterministic observations. A fitted Normal curve uses the filtered data's mean and sample standard deviation.
- The displayed interval is a two-sided 95% Student-t confidence interval for the mean, shown only with at least two finite observations and nonzero sample variance; it is not a confidence band for the density curve.
- Box quartiles use NumPy's linear percentile rule. Whiskers end at the most extreme observations within Q1−1.5×IQR and Q3+1.5×IQR; observations beyond those fences are outliers.
- Pearson correlations use pairwise complete finite observations and are shown only for at least three paired values and nonconstant columns.

## Performance limits

- Return summaries for at most 100 columns, the first columns in saved dataset order.
- Limit category and grouped-box results to 24 levels.
- Limit scatter to 2,000 points, KDE estimation to 10,000 observations, and density curves to 120 evaluation points.
- Limit correlation to 12 selected numeric columns; limit pairwise matrix computation to 100,000 source rows using a deterministic sample when needed.
- Keep histogram counts and descriptive statistics exact over the filtered saved frame, using vectorized server-side aggregation.

## Acceptance checks

- Backend tests cover count/density bins, KDE/Normal fit/interval validity, scatter filters and encodings/sampling, Tukey quartiles and outliers, pairwise correlation and limits, invalid/empty/missing/constant inputs, and route ownership/Session isolation.
- Frontend tests cover request/control state, dynamic readout values, correlation selection limits, and CSV export. TypeScript checking and `git diff --check` pass.
- Original saved session data remains unchanged throughout chart interactions and exports.
