"""Deterministic PDF report generator for Melyron AutoML.

The generator deliberately reports only facts supplied by the analysis pipeline.
Missing metadata is displayed as "N/A" rather than being silently converted to
zero, and recommendations never claim that an operation was performed unless
that operation is explicitly represented in the run data.

Public API compatibility:
    generate_report(task_id, data, eda, operations, training, task_type,
                    target_column) -> pathlib.Path
"""
from __future__ import annotations

import asyncio
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from app.config.settings import settings

logger = logging.getLogger(__name__)

TASK_TYPE_LABELS = {
    "classification": "Classification",
    "regression": "Regression",
}

FIGURE_ORDER = (
    "missing",
    "numeric_dist",
    "categorical_dist",
    "correlation",
    "outliers",
    "target",
    "model_comparison",
    "feature_importance",
    "confusion_matrix",
    "predicted_vs_actual",
    "residuals",
)

FIGURE_LABELS = {
    "missing": "Missing Values Overview",
    "numeric_dist": "Numeric Feature Distributions",
    "categorical_dist": "Categorical Feature Distributions",
    "correlation": "Feature Correlation Matrix",
    "outliers": "Potential Outlier Overview",
    "target": "Target Variable Distribution",
    "model_comparison": "Cross-validation Model Comparison",
    "feature_importance": "Feature Importance",
    "confusion_matrix": "Holdout Confusion Matrix",
    "predicted_vs_actual": "Predicted vs. Actual Values",
    "residuals": "Residual Distribution",
}

READINESS_LABELS = {
    "needs_cleaning": "Data cleaning needed",
    "missing_percentage": "Missing values (%)",
    "needs_encoding": "Categorical encoding needed",
    "date_columns_present": "Date columns detected",
    "needs_scaling": "Feature scaling needed",
}

OPERATION_LABELS = {
    "eda": "Exploratory data analysis",
    "preprocessing_blueprint": "Preprocessing plan",
    "numeric_scaling": "Numeric feature scaling",
    "numeric_imputation": "Numeric missing-value imputation",
    "categorical_imputation_encoding": "Categorical imputation and encoding",
    "encoded_matrix_format": "Encoded feature representation",
}

OPERATION_DETAIL_LABELS = {
    "target": "Target column",
    "columns": "Columns affected",
    "method": "Method",
    "numeric_imputation": "Numeric imputation",
    "numeric_missing_indicator": "Numeric missing-value indicator",
    "categorical_imputation": "Categorical imputation",
    "categorical_missing_indicator": "Categorical missing-value indicator",
    "categorical_unknown_handling": "Unknown-category handling",
    "unknown_handling": "Unknown-category handling",
    "max_categories": "Maximum categories",
    "rare_threshold": "Rare-category threshold",
    "scaling": "Scaling strategy",
    "date_features": "Derived date features",
    "format": "Output format",
    "reason": "Reason",
    "strategy": "Strategy",
    "fill_value": "Fallback fill value",
    "missing_indicator": "Missing-value indicator",
}

# Avoid embedding accidentally oversized or malformed payloads into the HTML.
MAX_FIGURE_BYTES = 12 * 1024 * 1024

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Melyron | Automated Analysis Report</title>
  <style>
    :root {
      --ink: #172033;
      --muted: #64748b;
      --line: #e2e8f0;
      --soft: #f5f8fc;
      --primary: #2563eb;
      --primary-dark: #173b73;
      --accent: #0f766e;
      --warning: #b45309;
      --success: #047857;
      --danger: #b91c1c;
    }
    @page { size: A4; margin: 19mm 16mm 20mm; }
    * { box-sizing: border-box; }
    html, body { padding: 0; margin: 0; }
    body {
      font-family: Inter, "Segoe UI", Arial, sans-serif;
      color: var(--ink);
      font-size: 9.5pt;
      line-height: 1.55;
      background: #fff;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }
    h1, h2, h3, p { margin-top: 0; }
    h1 { font-size: 29pt; line-height: 1.12; letter-spacing: -0.8px; }
    h2 {
      color: var(--primary-dark);
      font-size: 16pt;
      line-height: 1.25;
      margin: 25px 0 11px;
      padding-bottom: 7px;
      border-bottom: 1px solid var(--line);
      page-break-after: avoid;
    }
    h3 { font-size: 11pt; color: var(--primary-dark); margin-bottom: 8px; }
    p { margin: 5px 0 10px; }
    .cover {
      min-height: 245mm;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      page-break-after: always;
      padding: 17mm 5mm 8mm;
    }
    .brand {
      color: var(--primary);
      font-size: 11pt;
      font-weight: 800;
      letter-spacing: 2px;
      text-transform: uppercase;
    }
    .cover-main { margin-top: 35mm; }
    .cover-kicker {
      color: var(--accent);
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      font-size: 8pt;
      margin-bottom: 16px;
    }
    .cover h1 { max-width: 145mm; color: var(--primary-dark); margin-bottom: 14px; }
    .cover-subtitle { color: var(--muted); font-size: 12pt; max-width: 135mm; }
    .cover-rule { width: 42mm; height: 4px; background: var(--primary); margin: 24px 0; }
    .cover-meta {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px 24px;
      max-width: 135mm;
      margin-top: 30px;
    }
    .meta-item { border-top: 1px solid var(--line); padding-top: 8px; }
    .meta-label {
      display: block;
      color: var(--muted);
      text-transform: uppercase;
      font-size: 7pt;
      letter-spacing: .8px;
      margin-bottom: 3px;
    }
    .meta-value { font-size: 10pt; font-weight: 650; overflow-wrap: anywhere; }
    .meta-value.mono { font-size: 8.5pt; letter-spacing: -.15px; }
    .cover-bottom {
      border-top: 1px solid var(--line);
      padding-top: 12px;
      color: var(--muted);
      font-size: 8pt;
    }
    .section-intro { color: var(--muted); margin-top: -4px; margin-bottom: 12px; }
    .summary-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 9px;
      margin: 12px 0 20px;
    }
    .summary-card {
      background: var(--soft);
      border: 1px solid var(--line);
      border-radius: 7px;
      padding: 11px 13px;
      page-break-inside: avoid;
    }
    .summary-card .label {
      display: block;
      font-size: 7.5pt;
      color: var(--muted);
      margin-bottom: 4px;
      text-transform: uppercase;
      letter-spacing: .45px;
    }
    .summary-card .value { font-size: 13pt; font-weight: 750; color: var(--primary-dark); overflow-wrap: anywhere; }
    .summary-card .subvalue { display: block; color: var(--muted); font-size: 8pt; margin-top: 3px; }
    .callout {
      border-left: 4px solid var(--primary);
      background: #eff6ff;
      padding: 12px 15px;
      border-radius: 0 6px 6px 0;
      margin: 12px 0 18px;
      page-break-inside: avoid;
    }
    .callout-title { font-weight: 750; color: var(--primary-dark); margin-bottom: 4px; }
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 10px 0 17px;
      font-size: 8.5pt;
      page-break-inside: auto;
    }
    thead { display: table-header-group; }
    tr { page-break-inside: avoid; }
    th {
      text-align: left;
      color: #fff;
      background: var(--primary-dark);
      padding: 8px 9px;
      font-weight: 700;
    }
    td {
      border-bottom: 1px solid var(--line);
      padding: 7px 9px;
      vertical-align: top;
      overflow-wrap: anywhere;
    }
    tbody tr:nth-child(even) { background: #f8fafc; }
    .empty-state {
      color: var(--muted);
      font-style: italic;
      padding: 10px 12px;
      background: var(--soft);
      border-radius: 5px;
    }
    .status {
      display: inline-block;
      font-size: 7.5pt;
      font-weight: 700;
      border-radius: 20px;
      padding: 2px 8px;
      background: #f1f5f9;
      color: #475569;
    }
    .status-yes { color: var(--success); background: #ecfdf5; }
    .status-no { color: var(--muted); background: #f1f5f9; }
    .status-warning { color: var(--warning); background: #fffbeb; }
    .status-info { color: var(--primary-dark); background: #eff6ff; }
    .status-neutral { color: #475569; background: #f1f5f9; }
    .figure {
      margin: 13px 0 18px;
      padding: 10px;
      border: 1px solid var(--line);
      border-radius: 7px;
      text-align: center;
      page-break-inside: avoid;
    }
    .figure img { display: block; max-width: 100%; max-height: 225mm; height: auto; margin: 0 auto; object-fit: contain; }
    .figure figcaption { color: var(--muted); font-size: 8pt; font-weight: 650; text-align: left; margin-bottom: 8px; }
    .muted { color: var(--muted); font-size: 8pt; }
    .recommendation-list { padding-left: 19px; }
    .recommendation-list li { margin: 0 0 9px; padding-left: 3px; }
    .method-note {
      margin-top: 22px;
      padding-top: 10px;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: 7.5pt;
    }
    .section-block { page-break-inside: auto; }
    .section-block h2 { page-break-after: avoid; }
    .section-intro { page-break-after: avoid; }
    .no-break { page-break-inside: avoid; }
    .small { font-size: 8pt; }
    .mono { font-family: Consolas, "Courier New", monospace; }
  </style>
</head>
<body>
  <section class="cover">
    <div class="brand">MELYRON</div>
    <div class="cover-main">
      <div class="cover-kicker">Automated Machine Learning</div>
      <h1>Data Analysis<br>Report</h1>
      <p class="cover-subtitle">A structured summary of dataset quality, exploratory analysis, model selection, and independent evaluation.</p>
      <div class="cover-rule"></div>
      <div class="cover-meta">
        <div class="meta-item"><span class="meta-label">Target feature</span><span class="meta-value">{{ target_column|display }}</span></div>
        <div class="meta-item"><span class="meta-label">Task type</span><span class="meta-value">{{ task_type_label|display }}</span></div>
        <div class="meta-item"><span class="meta-label">Best model</span><span class="meta-value">{{ training.best_model_name|display }}</span></div>
        <div class="meta-item"><span class="meta-label">Generated at (local time)</span><span class="meta-value">{{ timestamp }}</span></div>
        <div class="meta-item"><span class="meta-label">Report reference</span><span class="meta-value mono">{{ report_reference }}</span></div>
        <div class="meta-item"><span class="meta-label">Dataset size</span><span class="meta-value">{{ data.n_rows|display }} rows · {{ data.n_columns|display }} columns</span></div>
      </div>
    </div>
    <div class="cover-bottom">Generated by Melyron AutoML · Results reflect the data and configuration recorded for this run.</div>
  </section>

  <section class="section-block">
    <h2>Executive Summary</h2>
    <p class="section-intro">A concise overview of the dataset and the model evaluation recorded for this run.</p>
    <div class="summary-grid">
      <div class="summary-card"><span class="label">Dataset rows</span><span class="value">{{ data.n_rows|display }}</span></div>
      <div class="summary-card"><span class="label">Dataset columns</span><span class="value">{{ data.n_columns|display }}</span></div>
      <div class="summary-card"><span class="label">Missing values</span><span class="value">{{ data.missing_total|display }}{% if data.missing_percentage is not none %} <span class="subvalue">({{ data.missing_percentage|percentage }}%)</span>{% endif %}</span></div>
      <div class="summary-card"><span class="label">Duplicate rows</span><span class="value">{{ data.duplicate_rows|display }}</span></div>
      <div class="summary-card"><span class="label">Selected model</span><span class="value">{{ training.best_model_name|display }}</span></div>
      <div class="summary-card"><span class="label">CV selection score</span><span class="value">{{ training.cv_selection_score|score }}</span><span class="subvalue">{{ training.selection_metric|display }}</span></div>
    </div>
    {% if training.evaluation.available is sameas true %}
      <div class="callout"><div class="callout-title">Independent holdout evaluation available</div><p>The report includes final metrics calculated on the recorded holdout partition. These results estimate performance for this run and do not guarantee performance on future data.</p></div>
    {% elif training.evaluation.available is sameas false %}
      <div class="callout"><div class="callout-title">Independent holdout evaluation unavailable</div><p>{{ training.evaluation.reason|display }}. Interpret model performance with this limitation in mind.</p></div>
    {% else %}
      <div class="callout"><div class="callout-title">Evaluation status not provided</div><p>The run metadata does not specify whether an independent holdout evaluation was completed.</p></div>
    {% endif %}
  </section>

  <section class="section-block">
    <h2>Dataset Overview</h2>
    <table>
      <thead><tr><th>Property</th><th>Recorded value</th></tr></thead>
      <tbody>
        <tr><td>Rows</td><td>{{ data.n_rows|display }}</td></tr>
        <tr><td>Columns</td><td>{{ data.n_columns|display }}</td></tr>
        <tr><td>Target column</td><td>{{ target_column|display }}</td></tr>
        <tr><td>Predictor feature count</td><td>{{ data.predictor_feature_count|display }}</td></tr>
        <tr><td>Predictor feature names</td><td>{{ data.feature_columns_display|display }}</td></tr>
        <tr><td>Numeric predictor features</td><td>{{ data.numeric_features_count|display }}</td></tr>
        <tr><td>Categorical predictor features</td><td>{{ data.categorical_features_count|display }}</td></tr>
        <tr><td>Missing values</td><td>{{ data.missing_total|display }}{% if data.missing_percentage is not none %} ({{ data.missing_percentage|percentage }}%){% endif %}</td></tr>
        <tr><td>Duplicate rows</td><td>{{ data.duplicate_rows|display }}</td></tr>
      </tbody>
    </table>

    {% if data.loading_metadata.available %}
      <h3>Dataset Loading and Sampling</h3>
      <table>
        <thead><tr><th>Loading detail</th><th>Recorded value</th></tr></thead>
        <tbody>
          <tr><td>Source rows</td><td>{{ data.loading_metadata.original_row_count|display }}</td></tr>
          <tr><td>Loaded rows</td><td>{{ data.loading_metadata.loaded_row_count|display }}</td></tr>
          <tr><td>Sampling applied</td><td>{{ data.loading_metadata.sampling_applied|display }}</td></tr>
          {% if data.loading_metadata.sampling_applied is sameas true %}
            <tr><td>Sampling method</td><td>{{ data.loading_metadata.sampling_method|display }}</td></tr>
            <tr><td>Sampling limit</td><td>{{ data.loading_metadata.sampling_limit|display }}</td></tr>
            <tr><td>Sampling seed</td><td>{{ data.loading_metadata.sampling_seed|display }}</td></tr>
          {% endif %}
          {% if data.loading_metadata.chunk_size and data.n_rows and data.n_rows > data.loading_metadata.chunk_size %}
            <tr><td>CSV chunk size</td><td>{{ data.loading_metadata.chunk_size|display }}</td></tr>
          {% endif %}
        </tbody>
      </table>
      {% if data.loading_metadata.sampling_applied is sameas true %}
        <p class="muted">Profiling and exploratory analysis describe the loaded sample, not necessarily the full source dataset. Rare categories or target classes may be absent from a sample.</p>
      {% elif data.loading_metadata.sampling_applied is sameas false %}
        <p class="muted">The loading metadata indicates that no sampling was applied.</p>
      {% endif %}
    {% endif %}
  </section>

  {% if readiness %}
  <section class="section-block">
    <h2>Data Readiness Assessment</h2>
    <table>
      <thead><tr><th>Check</th><th>Recorded status</th></tr></thead>
      <tbody>
        {% for item in readiness_rows %}
          <tr><td>{{ item.label }}</td><td>
            {% if item.status_class %}<span class="status {{ item.status_class }}">{{ item.value }}</span>
            {% else %}{{ item.value }}{% endif %}
          </td></tr>
        {% endfor %}
      </tbody>
    </table>
  </section>
  {% endif %}

  {% if important_findings %}
  <section class="section-block">
    <h2>Data Quality Findings</h2>
    <ul class="recommendation-list">
      {% for finding in important_findings %}<li>{{ finding }}</li>{% endfor %}
    </ul>
  </section>
  {% endif %}

  {% if eda_figures %}
  <section class="section-block">
    <h2>Exploratory Data Analysis</h2>
    <p class="section-intro">The following visualizations were supplied by the analysis pipeline.</p>
    {% for figure in eda_figures %}
      <figure class="figure"><figcaption>{{ figure.label }}</figcaption><img src="data:image/png;base64,{{ figure.data }}" alt="{{ figure.label }}"></figure>
    {% endfor %}
  </section>
  {% endif %}

  {% if target_profile %}
  <section class="section-block">
    <h2>Target Variable Analysis</h2>
    {% if target_profile.task_type == 'classification' %}
      <table>
        <thead><tr><th>Target characteristic</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Number of classes</td><td>{{ target_profile.class_count|display }}</td></tr>
          <tr><td>Majority class share</td><td>{{ target_profile.majority_class_percentage|percentage }}{% if target_profile.majority_class_percentage is not none %}%{% endif %}</td></tr>
          <tr><td>Minority class share</td><td>{{ target_profile.minority_class_percentage|percentage }}{% if target_profile.minority_class_percentage is not none %}%{% endif %}</td></tr>
          <tr><td>Class imbalance detected</td><td>{{ target_profile.is_imbalanced|display }}</td></tr>
        </tbody>
      </table>
      {% if target_profile.class_distribution %}
        <h3>Class Distribution</h3>
        <table>
          <thead><tr><th>Class</th><th>Rows</th><th>Share</th></tr></thead>
          <tbody>{% for item in target_profile.class_distribution %}<tr><td>{{ item.label|display }}</td><td>{{ item.count|display }}</td><td>{{ item.percentage|percentage }}{% if item.percentage is not none %}%{% endif %}</td></tr>{% endfor %}</tbody>
        </table>
      {% endif %}
    {% elif target_profile.task_type == 'regression' %}
      <table>
        <thead><tr><th>Target characteristic</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Missing target values</td><td>{{ target_profile.missing_count|display }}</td></tr>
          <tr><td>Potential outliers (1.5 × IQR rule)</td><td>{{ target_profile.outlier_count|display }}</td></tr>
          {% if target_profile.distribution_statistics %}
            <tr><td>Minimum</td><td>{{ target_profile.distribution_statistics.minimum|number }}</td></tr>
            <tr><td>Maximum</td><td>{{ target_profile.distribution_statistics.maximum|number }}</td></tr>
            <tr><td>Mean</td><td>{{ target_profile.distribution_statistics.mean|number }}</td></tr>
            <tr><td>Median</td><td>{{ target_profile.distribution_statistics.median|number }}</td></tr>
            <tr><td>Standard deviation</td><td>{{ target_profile.distribution_statistics.standard_deviation|number }}</td></tr>
          {% endif %}
        </tbody>
      </table>
    {% endif %}
  </section>
  {% endif %}

  <section class="section-block">
    <h2>Applied Data Operations</h2>
    {% if operations %}
      <table>
        <thead><tr><th style="width: 30%">Operation</th><th>Recorded details</th></tr></thead>
        <tbody>
          {% for operation in operations %}
            <tr><td>{{ operation.label }}</td><td>
              {% if operation.detail_items %}
                {% for item in operation.detail_items %}
                  <strong>{{ item.label }}:</strong> {{ item.value|display }}{% if not loop.last %}<br>{% endif %}
                {% endfor %}
              {% else %}No additional details were supplied.{% endif %}
            </td></tr>
          {% endfor %}
        </tbody>
      </table>
    {% else %}
      <p class="empty-state">No data operations were recorded for this run.</p>
    {% endif %}
  </section>

  <section class="section-block">
    <h2>Cross-validation Model Comparison</h2>
    {% if training.results and training.metric_names %}
      <p class="section-intro">The comparison scores below are the values recorded for the training-partition cross-validation process.</p>
      <table>
        <thead><tr><th>Model</th>{% for metric in training.metric_names %}<th>{{ metric }}</th>{% endfor %}</tr></thead>
        <tbody>
          {% for result in training.results %}
            <tr><td>{{ result.model }}</td>{% for metric in training.metric_names %}<td>{{ result[metric]|score }}</td>{% endfor %}</tr>
          {% endfor %}
        </tbody>
      </table>
    {% elif training.results %}
      <p class="empty-state">Model results were supplied, but metric names were not available. The comparison table cannot be constructed reliably.</p>
    {% else %}
      <p class="empty-state">No cross-validation comparison results were supplied for this run.</p>
    {% endif %}
    {% if 'model_comparison' in figures %}
      <figure class="figure"><figcaption>{{ figure_labels.model_comparison }}</figcaption><img src="data:image/png;base64,{{ figures.model_comparison }}" alt="Cross-validation model comparison"></figure>
    {% endif %}

    <div class="callout">
      <div class="callout-title">Selected model: {{ training.best_model_name|display }}</div>
      <p>Selection metric: {{ training.selection_metric|display }} · Mean CV score: {{ training.cv_selection_score|score }}</p>
    </div>
  </section>

  <section class="section-block">
    <h2>Independent Holdout Evaluation</h2>
    {% if training.evaluation.available is sameas true %}
      <table>
        <thead><tr><th>Evaluation detail</th><th>Recorded value</th></tr></thead>
        <tbody>
          <tr><td>Method</td><td>{{ training.evaluation.method|display }}</td></tr>
          <tr><td>Holdout rows</td><td>{{ training.evaluation.test_rows|display }}</td></tr>
          <tr><td>Configured test fraction</td><td>{{ training.evaluation.test_size|fraction_percent }}</td></tr>
          <tr><td>Random state</td><td>{{ training.evaluation.random_state|display }}</td></tr>
        </tbody>
      </table>
      {% if training.evaluation.metrics %}
        <table>
          <thead><tr><th>Holdout metric</th><th>Score</th></tr></thead>
          <tbody>{% for metric, value in training.evaluation.metrics.items() %}<tr><td>{{ metric }}</td><td>{{ value|score }}</td></tr>{% endfor %}</tbody>
        </table>
      {% else %}
        <p class="empty-state">The evaluation is marked available, but no holdout metric values were supplied.</p>
      {% endif %}
      <p class="muted">Holdout metrics are an estimate for this run. They do not guarantee performance on future or unseen production data.</p>
    {% elif training.evaluation.available is sameas false %}
      <p class="empty-state">Independent holdout evaluation was not available. {{ training.evaluation.reason|display }}</p>
    {% else %}
      <p class="empty-state">The run metadata does not state whether an independent holdout evaluation was completed.</p>
    {% endif %}

    {% if 'confusion_matrix' in figures %}
      <figure class="figure"><figcaption>{{ figure_labels.confusion_matrix }}</figcaption><img src="data:image/png;base64,{{ figures.confusion_matrix }}" alt="Confusion matrix"></figure>
    {% endif %}
    {% if 'predicted_vs_actual' in figures %}
      <figure class="figure"><figcaption>{{ figure_labels.predicted_vs_actual }}</figcaption><img src="data:image/png;base64,{{ figures.predicted_vs_actual }}" alt="Predicted versus actual values"></figure>
    {% endif %}
    {% if 'residuals' in figures %}
      <figure class="figure"><figcaption>{{ figure_labels.residuals }}</figcaption><img src="data:image/png;base64,{{ figures.residuals }}" alt="Residual distribution"></figure>
    {% endif %}
  </section>

  {% if 'feature_importance' in figures %}
  <section class="section-block">
    <h2>Model Explainability</h2>
    <figure class="figure"><figcaption>{{ figure_labels.feature_importance }}</figcaption><img src="data:image/png;base64,{{ figures.feature_importance }}" alt="Feature importance"></figure>
    <p class="muted">Feature importance describes how the fitted model uses the available features. It does not establish that a feature causes the target outcome. Interpret the chart according to the importance method used by the analysis pipeline.</p>
  </section>
  {% endif %}

  {% if training.memory_summary.available or training.failures %}
  <section class="section-block">
    <h2>Execution and Resource Notes</h2>
    {% if training.memory_summary.available %}
      <table>
        <thead><tr><th>Resource detail</th><th>Recorded value</th></tr></thead>
        <tbody>
          <tr><td>Source dataset memory</td><td>{{ training.memory_summary.source_dataset.megabytes|display }} MiB</td></tr>
          <tr><td>Source dataset shape</td><td>{{ training.memory_summary.source_dataset.rows|display }} rows × {{ training.memory_summary.source_dataset.columns|display }} columns</td></tr>
          <tr><td>Encoded matrix format</td><td>{{ training.memory_summary.encoded_matrix_format|display }}</td></tr>
          <tr><td>Dense conversion limit</td><td>{{ training.memory_summary.dense_conversion_limit_mb|display }} MiB</td></tr>
          <tr><td>Prediction batch size</td><td>{{ training.memory_summary.prediction_batch_size|display }}</td></tr>
          <tr><td>Dense-only estimator</td><td>{{ training.memory_summary.dense_only_estimator|display }}</td></tr>
          <tr><td>Dataset memory warning</td><td>{{ training.memory_summary.dataset_warning|display }}</td></tr>
          <tr><td>Warning threshold</td><td>{{ training.memory_summary.dataset_warning_threshold_mb|display }} MiB</td></tr>
          <tr><td>Feature-frame warning</td><td>{{ training.memory_summary.feature_frame_warning|display }}</td></tr>
        </tbody>
      </table>
      <p class="muted">These values describe the processing metadata recorded for this run. They are not a live measurement of current machine resources.</p>
    {% endif %}
    {% if training.failures %}
      <h3>Candidate Model Failures</h3>
      <p class="muted">The following candidate-model failures were recorded. A failed candidate is not included as a successful evaluation result.</p>
      <table>
        <thead><tr><th>Model</th><th>Recorded error</th></tr></thead>
        <tbody>{% for failure in training.failures %}<tr><td>{{ failure.model }}</td><td>{{ failure.error }}</td></tr>{% endfor %}</tbody>
      </table>
    {% endif %}
  </section>
  {% endif %}

  <section class="section-block">
    <h2>Recommendations and Limitations</h2>
    {% if recommendations %}
      <ul class="recommendation-list">{% for recommendation in recommendations %}<li>{{ recommendation }}</li>{% endfor %}</ul>
    {% else %}
      <p class="empty-state">No additional recommendations could be derived from the metadata supplied for this run.</p>
    {% endif %}
    <div class="method-note">
      <strong>Interpretation note:</strong> This report is generated from recorded pipeline outputs. A missing value in the report means that the corresponding metadata was not supplied; it must not be interpreted as zero, false, or proof that an operation was or was not performed. Model metrics describe this experiment and should be validated against the intended deployment context.
    </div>
  </section>
</body>
</html>
"""


def generate_report(
    task_id: str,
    data: dict[str, Any],
    eda: dict[str, Any],
    operations: list[dict[str, Any]],
    training: dict[str, Any],
    task_type: str,
    target_column: str,
) -> Path:
    """Generate a deterministic PDF report and return its path.

    The function signature and return type are kept compatible with the
    existing report service and Pipeline Agent integration.
    """
    normalized_data = _normalize_data(data, target_column=target_column)
    normalized_training = _normalize_training(training)
    normalized_operations = _normalize_operations(operations)

    eda_payload = eda if isinstance(eda, dict) else {}
    summary = eda_payload.get("summary")
    summary = summary if isinstance(summary, dict) else {}

    readiness = _normalize_readiness(summary.get("readiness"))
    readiness_rows = _readiness_rows(readiness)
    profile = summary.get("profile")
    if not isinstance(profile, dict) or not profile:
        profile = normalized_data.get("profile")
    profile = profile if isinstance(profile, dict) else {}
    normalized_data["profile"] = profile

    target_profile = _normalize_target_profile(profile.get("target_info"))
    important_findings = _normalize_text_list(
        summary.get("important_findings")
        if summary.get("important_findings") is not None
        else profile.get("warnings")
    )

    raw_figures = eda_payload.get("figures")
    figures = _normalize_figures(raw_figures)
    eda_figures = [
        {"name": name, "label": FIGURE_LABELS.get(name, _humanize(name)), "data": figures[name]}
        for name in figures
        if name not in {"model_comparison", "feature_importance", "confusion_matrix", "predicted_vs_actual", "residuals"}
    ]

    recommendations = _recommendations(
        normalized_data,
        normalized_training,
        str(task_type or "").strip().lower(),
        normalized_operations,
    )

    environment = Environment(
        autoescape=select_autoescape(["html", "xml"], default_for_string=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["number"] = _format_number
    environment.filters["score"] = _format_score
    environment.filters["display"] = _display_value
    environment.filters["percentage"] = _format_percentage
    environment.filters["fraction_percent"] = _format_fraction_percent

    now = datetime.now().astimezone()
    timezone_offset = now.strftime("%z") or "+0000"
    if len(timezone_offset) == 5:
        timezone_offset = f"{timezone_offset[:3]}:{timezone_offset[3:]}"
    timestamp = f"{now:%Y-%m-%d %H:%M} (UTC{timezone_offset})"
    safe_reference = _safe_report_reference(task_id)
    html = environment.from_string(HTML_TEMPLATE).render(
        timestamp=timestamp,
        report_reference=safe_reference,
        target_column=target_column,
        task_type_label=TASK_TYPE_LABELS.get(
            str(task_type or "").strip().lower(),
            _humanize(str(task_type or "Unknown task")),
        ),
        data=normalized_data,
        training=normalized_training,
        operations=normalized_operations,
        readiness=readiness,
        readiness_rows=readiness_rows,
        important_findings=important_findings,
        target_profile=target_profile,
        eda_figures=eda_figures,
        figures=figures,
        figure_labels=FIGURE_LABELS,
        recommendations=recommendations,
    )

    report_dir = Path(settings.REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)
    output_path = report_dir / f"{safe_reference}.pdf"
    # Render to a unique temporary file first. A failed regeneration must never
    # destroy a previously generated, valid report with the same task ID.
    temporary_path = report_dir / f".{safe_reference}.{uuid.uuid4().hex}.tmp.pdf"

    try:
        _render_pdf_in_worker(html, temporary_path)

        if not temporary_path.is_file() or temporary_path.stat().st_size < 5:
            raise RuntimeError("PDF generation completed without producing a valid output file.")
        with temporary_path.open("rb") as pdf_file:
            if pdf_file.read(5) != b"%PDF-":
                raise RuntimeError("The generated report does not have a valid PDF signature.")

        # Atomic replacement keeps readers from observing a partially written PDF.
        os.replace(temporary_path, output_path)
        logger.info("Report saved successfully: %s", output_path)
        return output_path
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove an incomplete temporary report: %s", temporary_path)
        logger.exception("Failed to generate report for task %s", safe_reference)
        raise


async def _render_pdf_async(html: str, output_path: Path) -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        try:
            page = await browser.new_page()
            try:
                await page.set_content(html, wait_until="load")
                await page.pdf(
                    path=str(output_path),
                    format="A4",
                    print_background=True,
                    prefer_css_page_size=True,
                    display_header_footer=True,
                    margin={"top": "22mm", "bottom": "22mm", "left": "16mm", "right": "16mm"},
                    header_template=(
                        '<div style="width:100%;padding:0 16mm;font-size:8px;'
                        'color:#64748b;font-family:Arial,sans-serif;">'
                        'MELYRON · AUTOMATED ANALYSIS REPORT</div>'
                    ),
                    footer_template=(
                        '<div style="width:100%;padding:0 16mm;font-size:8px;'
                        'color:#64748b;font-family:Arial,sans-serif;display:flex;'
                        'justify-content:space-between;">'
                        '<span>Generated by Melyron AutoML</span>'
                        '<span>Page <span class="pageNumber"></span> of '
                        '<span class="totalPages"></span></span></div>'
                    ),
                )
            finally:
                await page.close()
        finally:
            await browser.close()


def _render_pdf_in_worker(html: str, output_path: Path) -> None:
    def run_with_subprocess_loop() -> None:
        loop = (
            asyncio.ProactorEventLoop()
            if os.name == "nt"
            else asyncio.new_event_loop()
        )
        try:
            loop.run_until_complete(_render_pdf_async(html, output_path))
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="report-playwright") as worker:
        worker.submit(run_with_subprocess_loop).result()


def _normalize_data(data: Any, target_column: Any = None) -> dict[str, Any]:
    """Normalize dataset metadata and distinguish predictors from the target."""
    result = dict(data) if isinstance(data, dict) else {}
    target_name = _optional_text(target_column)

    for key in ("n_rows", "n_columns", "missing_total", "duplicate_rows"):
        result[key] = _optional_non_negative_int(result.get(key))

    columns = result.get("columns")
    result["columns"] = _normalize_string_list(columns)
    result["columns_display"] = ", ".join(result["columns"]) if result["columns"] is not None else None
    if result["n_columns"] is None and result["columns"] is not None:
        result["n_columns"] = len(result["columns"])

    if result["columns"] is not None:
        predictor_columns = [column for column in result["columns"] if column != target_name]
        result["predictor_feature_count"] = len(predictor_columns)
        result["feature_columns_display"] = ", ".join(predictor_columns) or None
    else:
        result["predictor_feature_count"] = None
        result["feature_columns_display"] = None

    for key in ("numeric_columns", "categorical_columns"):
        result[key] = _normalize_string_list(result.get(key))

    numeric_features = (
        [column for column in result["numeric_columns"] if column != target_name]
        if result["numeric_columns"] is not None else None
    )
    categorical_features = (
        [column for column in result["categorical_columns"] if column != target_name]
        if result["categorical_columns"] is not None else None
    )
    result["numeric_features_count"] = len(numeric_features) if numeric_features is not None else None
    result["categorical_features_count"] = len(categorical_features) if categorical_features is not None else None

    total_cells = None
    if result["n_rows"] is not None and result["n_columns"] is not None:
        total_cells = result["n_rows"] * result["n_columns"]
    missing_total = result["missing_total"]
    result["missing_percentage"] = (
        (missing_total / total_cells) * 100
        if total_cells and missing_total is not None and missing_total <= total_cells
        else None
    )

    loading = result.get("loading_metadata")
    loading = dict(loading) if isinstance(loading, dict) else {}
    for key in ("original_row_count", "loaded_row_count", "sampling_limit", "chunk_size"):
        loading[key] = _optional_non_negative_int(loading.get(key))
    loading["sampling_seed"] = loading.get("sampling_seed")
    loading["sampling_method"] = _optional_text(loading.get("sampling_method"))
    loading["sampling_applied"] = _optional_bool(loading.get("sampling_applied"))
    loading["available"] = any(
        loading.get(key) is not None
        for key in ("original_row_count", "loaded_row_count", "sampling_applied")
    )
    result["loading_metadata"] = loading

    # Preserve the profile for recommendations and target analysis only when
    # the EDA payload does not provide a more current profile.
    profile = result.get("profile")
    result["profile"] = profile if isinstance(profile, dict) else {}
    return result


def _normalize_training(training: Any) -> dict[str, Any]:
    """Normalize training metadata while preserving unavailable values."""
    result = dict(training) if isinstance(training, dict) else {}
    result["best_model_name"] = _optional_text(result.get("best_model_name")) or "Unavailable"
    result["metric"] = _optional_text(result.get("metric"))
    result["selection_metric"] = _optional_text(
        result.get("selection_metric") if result.get("selection_metric") is not None else result.get("metric")
    )
    result["best_score"] = result.get("best_score")
    result["cv_selection_score"] = (
        result.get("cv_selection_score")
        if "cv_selection_score" in result
        else result.get("best_score")
    )

    raw_rows = result.get("results")
    raw_rows = list(raw_rows) if isinstance(raw_rows, (list, tuple)) else []
    valid_rows = [dict(row) for row in raw_rows if isinstance(row, dict)]

    metric_names = result.get("metric_names")
    if isinstance(metric_names, (list, tuple)):
        normalized_metric_names = [str(metric) for metric in metric_names if metric is not None]
    else:
        normalized_metric_names = []
        # Older payloads may omit metric_names. Infer only keys whose values
        # are numeric in at least one model row; do not invent metric values.
        candidate_names: list[str] = []
        for row in valid_rows:
            for key, value in row.items():
                if key != "model" and key not in candidate_names and _is_numeric_value(value):
                    candidate_names.append(str(key))
        normalized_metric_names = candidate_names
    result["metric_names"] = normalized_metric_names

    normalized_rows = []
    for row in valid_rows:
        normalized = {"model": _optional_text(row.get("model")) or "Unknown model"}
        for metric in normalized_metric_names:
            normalized[metric] = row.get(metric)
        normalized_rows.append(normalized)
    result["results"] = normalized_rows

    evaluation = result.get("evaluation")
    evaluation = dict(evaluation) if isinstance(evaluation, dict) else {}
    evaluation["available"] = _optional_bool(evaluation.get("available"))
    evaluation["method"] = _optional_text(evaluation.get("method"))
    evaluation["test_size"] = _optional_float(evaluation.get("test_size"))
    evaluation["random_state"] = evaluation.get("random_state")
    evaluation["test_rows"] = _optional_non_negative_int(evaluation.get("test_rows"))
    metrics = evaluation.get("metrics")
    evaluation["metrics"] = metrics if isinstance(metrics, dict) else {}
    evaluation["reason"] = _optional_text(evaluation.get("reason"))
    result["evaluation"] = evaluation

    memory = result.get("memory_summary")
    memory = dict(memory) if isinstance(memory, dict) else {}
    source_memory = memory.get("source_dataset")
    source_memory = dict(source_memory) if isinstance(source_memory, dict) else {}
    for key in ("megabytes", "rows", "columns"):
        source_memory[key] = _optional_float(source_memory.get(key)) if key == "megabytes" else _optional_non_negative_int(source_memory.get(key))
    memory["source_dataset"] = source_memory
    for key in ("encoded_matrix_format", "dense_conversion_limit_mb", "prediction_batch_size", "dataset_warning_threshold_mb"):
        if key == "encoded_matrix_format":
            memory[key] = _optional_text(memory.get(key))
        elif key == "prediction_batch_size":
            memory[key] = _optional_non_negative_int(memory.get(key))
        else:
            memory[key] = _optional_float(memory.get(key))
    for key in ("dense_only_estimator", "dataset_warning", "feature_frame_warning"):
        memory[key] = _optional_bool(memory.get(key))
    memory["available"] = bool(
        source_memory.get("megabytes") is not None
        or source_memory.get("rows") is not None
        or source_memory.get("columns") is not None
        or memory.get("encoded_matrix_format") is not None
        or memory.get("dense_conversion_limit_mb") is not None
        or memory.get("prediction_batch_size") is not None
    )
    result["memory_summary"] = memory

    raw_failures = result.get("failures")
    failures = []
    if isinstance(raw_failures, (list, tuple)):
        for item in raw_failures[:20]:
            if not isinstance(item, dict):
                continue
            failures.append({
                "model": _optional_text(item.get("model")) or "Unknown model",
                "error": (_optional_text(item.get("error")) or "No error details were supplied.")[:1000],
            })
    result["failures"] = failures
    return result


def _normalize_operations(operations: Any) -> list[dict[str, Any]]:
    if not isinstance(operations, (list, tuple)):
        return []

    normalized = []
    for operation in operations:
        if not isinstance(operation, dict):
            continue
        raw_type = _optional_text(operation.get("type")) or "unspecified_operation"
        details = operation.get("details")
        details = details if isinstance(details, dict) else {}
        normalized_details = {
            str(key): _safe_detail_value(value)
            for key, value in details.items()
            if str(key) != "type"
        }
        detail_items = [
            {
                "label": OPERATION_DETAIL_LABELS.get(str(key), _humanize(str(key))),
                "value": _humanize_detail_value(value),
            }
            for key, value in normalized_details.items()
        ]
        normalized.append({
            "type": raw_type,
            "label": OPERATION_LABELS.get(raw_type, _humanize(raw_type)),
            "details": normalized_details,
            "detail_items": detail_items,
        })
    return normalized


def _normalize_readiness(readiness: Any) -> dict[str, Any]:
    return dict(readiness) if isinstance(readiness, dict) else {}


def _readiness_rows(readiness: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, value in readiness.items():
        label = READINESS_LABELS.get(str(key), _humanize(str(key)))
        if key == "missing_percentage":
            formatted = _format_percentage(value)
            display = f"{formatted}%" if formatted != "N/A" else formatted
            status_class = ""
        elif isinstance(value, bool):
            display = "Yes" if value else "No"
            if key == "needs_cleaning":
                status_class = "status-warning" if value else "status-yes"
            elif key in {"needs_encoding", "needs_scaling"}:
                status_class = "status-info" if value else "status-yes"
            elif key == "date_columns_present":
                status_class = "status-info" if value else "status-neutral"
            else:
                status_class = "status-neutral"
        else:
            display = _display_value(value)
            status_class = ""
        rows.append({"label": label, "value": display, "status_class": status_class})
    return rows


def _humanize_detail_value(value: Any) -> Any:
    """Make common configuration tokens readable without rewriting sentences."""
    if not isinstance(value, str):
        return value
    token_labels = {
        "most_frequent": "Most frequent",
        "infrequent_if_exist": "Infrequent category bucket when available",
        "median": "Median",
        "automatic": "Automatic",
        "csr sparse": "CSR sparse matrix",
    }
    stripped = value.strip()
    if stripped.lower() in token_labels:
        return token_labels[stripped.lower()]
    return re.sub(
        r"(?<![A-Za-z])([a-z]+_[a-z_]+)(?![A-Za-z])",
        lambda match: match.group(1).replace("_", " "),
        value,
    )


def _normalize_target_profile(target_profile: Any) -> dict[str, Any] | None:
    if not isinstance(target_profile, dict):
        return None

    result = dict(target_profile)
    result["task_type"] = (_optional_text(result.get("task_type")) or "").lower() or None
    for key in ("class_count", "missing_count", "outlier_count"):
        result[key] = _optional_non_negative_int(result.get(key))
    for key in ("majority_class_percentage", "minority_class_percentage"):
        result[key] = _optional_float(result.get(key))
    result["is_imbalanced"] = _optional_bool(result.get("is_imbalanced"))

    raw_distribution = result.get("class_distribution")
    distribution = []
    if isinstance(raw_distribution, (list, tuple)):
        for row in raw_distribution:
            if not isinstance(row, dict):
                continue
            distribution.append({
                "label": row.get("label"),
                "count": _optional_non_negative_int(row.get("count")),
                "percentage": _optional_float(row.get("percentage")),
            })
    result["class_distribution"] = distribution

    statistics = result.get("distribution_statistics")
    if isinstance(statistics, dict):
        statistics = dict(statistics)
        for key in ("minimum", "maximum", "mean", "median", "standard_deviation"):
            statistics[key] = _optional_float(statistics.get(key))
        result["distribution_statistics"] = statistics
    else:
        result["distribution_statistics"] = None
    return result


def _normalize_figures(figures: Any) -> dict[str, str]:
    """Keep only reasonably sized, valid PNG images encoded as base64."""
    if not isinstance(figures, dict):
        return {}

    valid: dict[str, str] = {}
    for name, value in figures.items():
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        if _is_png_base64(value):
            valid[name] = value
        else:
            logger.warning("Skipping invalid or oversized report figure: %s", name)

    # Stable, predictable ordering for known figures; retain unknown valid
    # figures afterwards rather than silently dropping useful backend output.
    ordered_names = [name for name in FIGURE_ORDER if name in valid]
    ordered_names.extend(sorted(name for name in valid if name not in FIGURE_ORDER))
    return {name: valid[name] for name in ordered_names}


def _recommendations(
    data: dict[str, Any],
    training: dict[str, Any],
    task_type: str,
    operations: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Create evidence-based recommendations without claiming unrecorded work."""
    recommendations: list[str] = []

    missing_total = data.get("missing_total")
    if isinstance(missing_total, int) and not isinstance(missing_total, bool):
        if missing_total > 0:
            operation_types = {item.get("type") for item in (operations or []) if isinstance(item, dict)}
            imputation_methods: list[str] = []
            if "numeric_imputation" in operation_types:
                imputation_methods.append("numeric imputation")
            if "categorical_imputation_encoding" in operation_types:
                imputation_methods.append("categorical imputation and encoding")
            if imputation_methods:
                method_text = " and ".join(imputation_methods)
                recommendations.append(
                    f"{missing_total:,} missing value(s) were detected. The recorded preprocessing steps include {method_text}; see Applied Data Operations for the fold-level configuration."
                )
            else:
                recommendations.append(
                    f"{missing_total:,} missing value(s) were detected, but no explicit imputation operation was recorded for this run. Review missing-value handling before deployment."
                )
        elif missing_total == 0:
            recommendations.append("No missing values were recorded in the dataset profile for this run.")

    duplicate_rows = data.get("duplicate_rows")
    if isinstance(duplicate_rows, int) and not isinstance(duplicate_rows, bool):
        if duplicate_rows > 0:
            recommendations.append(
                f"{duplicate_rows:,} duplicate row(s) were detected. Confirm whether removal or retention is appropriate for the analysis objective."
            )
        elif duplicate_rows == 0:
            recommendations.append("No duplicate rows were recorded in the dataset profile for this run.")

    profile = data.get("profile") if isinstance(data.get("profile"), dict) else {}
    target_profile = profile.get("target_info") if isinstance(profile.get("target_info"), dict) else {}
    imbalance = _optional_bool(target_profile.get("is_imbalanced"))
    if task_type == "classification" and imbalance is True:
        recommendations.append(
            "The target profile indicates class imbalance. Review per-class precision, recall, F1-score, and the confusion matrix; overall accuracy alone may hide minority-class errors."
        )
    elif task_type == "classification" and imbalance is False:
        recommendations.append("The supplied target profile does not indicate class imbalance.")

    evaluation = training.get("evaluation") if isinstance(training.get("evaluation"), dict) else {}
    if evaluation.get("available") is True:
        recommendations.append(
            "Use the independent holdout metrics as a separate estimate from training-only cross-validation, and preserve the holdout partition for final evaluation."
        )
    elif evaluation.get("available") is False:
        recommendations.append(
            "An independent holdout result was not available for this run. Avoid presenting cross-validation scores as final holdout performance."
        )

    if task_type == "classification" and evaluation.get("available") is True:
        holdout_metrics = evaluation.get("metrics")
        holdout_metrics = holdout_metrics if isinstance(holdout_metrics, dict) else {}
        classification_metric_names = {
            "accuracy", "balanced_accuracy", "precision", "recall", "f1", "f1_score",
            "f1_weighted", "f1_macro", "precision_weighted", "precision_macro",
            "recall_weighted", "recall_macro",
        }
        classification_scores = [
            _optional_float(value)
            for name, value in holdout_metrics.items()
            if re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_") in classification_metric_names
        ]
        classification_scores = [value for value in classification_scores if value is not None]
        if classification_scores and all(math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-9) for value in classification_scores):
            holdout_rows = evaluation.get("test_rows")
            row_note = f" across {holdout_rows:,} holdout rows" if isinstance(holdout_rows, int) and not isinstance(holdout_rows, bool) else ""
            recommendations.append(
                f"All reported classification holdout metrics are 1.0000{row_note}. Treat this as the result for the recorded split and confirm generalization on additional independent data before deployment."
            )

    failures = training.get("failures")
    if isinstance(failures, list) and failures:
        failed_names = ", ".join(
            item.get("model", "Unknown model")
            for item in failures[:5]
            if isinstance(item, dict)
        )
        if failed_names:
            recommendations.append(
                f"Review the recorded errors for candidate model(s): {failed_names}. These candidates did not produce successful evaluation results."
            )

    return recommendations


def _is_png_base64(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    # Base64 expands data by roughly 4/3. Reject oversized content before
    # allocating the decoded byte buffer.
    if len(value) > ((MAX_FIGURE_BYTES + 2) // 3) * 4:
        return False
    try:
        decoded = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return False
    return len(decoded) <= MAX_FIGURE_BYTES and decoded.startswith(b"\x89PNG\r\n\x1a\n")


def _format_number(value: Any) -> str:
    """Format metric-like values consistently, preserving unavailable values."""
    if value is None or isinstance(value, bool):
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.4f}"


def _format_score(value: Any) -> str:
    """Format model metrics consistently, including exact scores of 1.0 or 0.0."""
    number = _optional_float(value)
    return "N/A" if number is None else f"{number:,.4f}"


def _display_value(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "N/A"
        return f"{value:,.4f}" if not value.is_integer() else f"{int(value):,}"
    text = str(value).strip()
    return text if text else "N/A"


def _format_percentage(value: Any) -> str:
    number = _optional_float(value)
    return "N/A" if number is None else f"{number:,.2f}"


def _format_fraction_percent(value: Any) -> str:
    number = _optional_float(value)
    if number is None:
        return "N/A"
    # The backend stores sklearn-style test_size as a fraction (0.2 = 20%).
    percent = number * 100 if 0 <= number <= 1 else number
    return f"{percent:,.2f}%"


def _optional_non_negative_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # Do not silently truncate fractional values.
    try:
        if float(value) != number:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return max(0, number)


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return None


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_string_list(value: Any) -> list[str] | None:
    if not isinstance(value, (list, tuple)):
        return None
    return [str(item) for item in value if item is not None]


def _normalize_text_list(value: Any, limit: int = 10) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value[:limit] if item is not None and str(item).strip()]


def _safe_detail_value(value: Any) -> Any:
    if value is None:
        return "N/A"
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    # Keep dictionaries readable without serializing arbitrary custom objects.
    if isinstance(value, dict):
        return "; ".join(f"{key}: {item}" for key, item in value.items())
    return str(value)


def _is_numeric_value(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _humanize(value: str) -> str:
    return re.sub(r"[_\-]+", " ", str(value)).strip().title() or "Unknown"


def _safe_report_reference(task_id: Any) -> str:
    """Turn an external task identifier into a filename-safe reference."""
    raw = str(task_id or "report").strip()
    # Discard directories and allow only a conservative identifier alphabet.
    raw = Path(raw).name
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    return safe[:120] or "report"
