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
import struct
import uuid
import xml.etree.ElementTree as ET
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

# Avoid embedding accidentally oversized or malformed payloads into the HTML.
MAX_FIGURE_BYTES = 12 * 1024 * 1024
MAX_FIGURE_DIMENSION = 30_000
REPORT_PAGE_WIDTH_MM = 178.0
REPORT_PAGE_HEIGHT_MM = 257.0
REPORT_FIGURE_MAX_HEIGHT_MM = 218.0
CORRELATION_FIGURE_MAX_HEIGHT_MM = 210.0
RASTER_TARGET_DPI = 165.0
CORRELATION_TARGET_DPI = 180.0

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
    @page { size: A4; margin: 21mm 16mm 19mm; }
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
    /* The printable A4 content box is 257mm high (297 - 21 - 19). */
    .cover {
      height: 257mm;
      min-height: 257mm;
      max-height: 257mm;
      display: grid;
      grid-template-rows: auto 1fr auto;
      gap: 12mm;
      page-break-after: always;
      break-after: page;
      padding: 8mm 5mm 5mm;
      overflow: hidden;
    }
    .brand-row { display: flex; align-items: center; gap: 10px; }
    .brand-mark {
      width: 10mm;
      height: 10mm;
      display: grid;
      place-items: center;
      border-radius: 3mm;
      color: #fff;
      background: var(--primary);
      font-size: 16pt;
      font-weight: 850;
      letter-spacing: -1px;
    }
    .brand {
      color: var(--primary-dark);
      font-size: 13pt;
      font-weight: 850;
      letter-spacing: 2.4px;
      text-transform: uppercase;
    }
    .brand-pill {
      margin-left: auto;
      padding: 5px 10px;
      border: 1px solid var(--line);
      border-radius: 99px;
      color: var(--muted);
      font-size: 7pt;
      font-weight: 750;
      letter-spacing: 1px;
    }
    .cover-main { align-self: start; margin: 12mm 0 0; padding: 0; max-width: 158mm; }
    .cover-kicker {
      color: var(--accent);
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      font-size: 8pt;
      margin-bottom: 16px;
    }
    .cover h1 { max-width: 145mm; color: var(--primary-dark); margin-bottom: 14px; }
    .cover-subtitle { color: var(--muted); font-size: 12pt; max-width: 145mm; margin-bottom: 8px; }
    .cover-dataset { color: var(--primary); font-size: 15pt; font-weight: 750; overflow-wrap: anywhere; margin: 2mm 0 3mm; }
    .cover-rule { width: 42mm; height: 4px; background: var(--primary); margin: 24px 0; }
    .cover-meta {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 11px 22px;
      max-width: 150mm;
      margin-top: 24px;
    }
    .meta-item { border-top: 1px solid var(--line); padding-top: 7px; min-width: 0; }
    .meta-label {
      display: block;
      color: var(--muted);
      text-transform: uppercase;
      font-size: 7pt;
      letter-spacing: .8px;
      margin-bottom: 3px;
    }
    .meta-value { font-size: 10pt; font-weight: 650; overflow-wrap: anywhere; }
    .cover-bottom {
      border-top: 1px solid var(--line);
      padding-top: 10px;
      color: var(--muted);
      font-size: 8pt;
      line-height: 1.45;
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
    .status-no { color: var(--warning); background: #fffbeb; }
    .figure {
      width: 100%;
      margin: 12px 0 16px;
      padding: 10px;
      border: 1px solid var(--line);
      border-radius: 7px;
      text-align: center;
      page-break-inside: avoid;
      break-inside: avoid-page;
      background: #fff;
    }
    .figure img {
      display: block;
      max-width: 100%;
      max-height: 218mm;
      height: auto;
      margin: 0 auto;
      object-fit: contain;
      image-rendering: auto;
    }
    .correlation-section { page-break-before: always; break-before: page; }
    .eda-section { page-break-before: always; break-before: page; }
    .figure-correlation { margin-top: 5mm; }
    .figure-correlation img { max-height: 210mm; }
    .figure figcaption { color: var(--primary-dark); font-size: 9pt; font-weight: 750; text-align: left; margin-bottom: 9px; }
    .figure-quality-note { color: var(--muted); font-size: 7pt; text-align: left; margin: 7px 0 0; }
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
    .no-break { page-break-inside: avoid; }
    .small { font-size: 8pt; }
    .mono { font-family: Consolas, "Courier New", monospace; }
  </style>
</head>
<body>
  {% macro report_figure(name, alt) -%}
    {% set asset = figure_assets.get(name) %}
    {% if asset %}
      <figure class="figure{% if name == 'correlation' or name.startswith('correlation_tile_') %} figure-correlation{% endif %}">
        <figcaption>{{ figure_labels.get(name, name|replace('_', ' ')|title) }}</figcaption>
        <img src="{{ asset.src }}" alt="{{ alt }}" style="width: {{ asset.width_mm }}mm; max-width: 100%;">
        {% if asset.quality_note %}<p class="figure-quality-note">{{ asset.quality_note }}</p>{% endif %}
      </figure>
    {% endif %}
  {%- endmacro %}
  <section class="cover">
    <div class="brand-row">
      <div class="brand-mark">M</div>
      <div class="brand">Melyron</div>
      <div class="brand-pill">AUTOMATED ANALYSIS</div>
    </div>
    <div class="cover-main">
      <div class="cover-kicker">Automated Machine Learning</div>
      <h1>Data Analysis<br>Report</h1>
      <p class="cover-subtitle">A structured review of dataset quality, exploratory analysis, model selection, and independent evaluation.</p>
      <div class="cover-dataset">{{ dataset_name|display }}</div>
      <div class="cover-rule"></div>
      <div class="cover-meta">
        <div class="meta-item"><span class="meta-label">Dataset</span><span class="meta-value">{{ dataset_name|display }}</span></div>
        <div class="meta-item"><span class="meta-label">Target feature</span><span class="meta-value">{{ target_column|display }}</span></div>
        <div class="meta-item"><span class="meta-label">Task type</span><span class="meta-value">{{ task_type_label|display }}</span></div>
        <div class="meta-item"><span class="meta-label">Best model</span><span class="meta-value">{{ training.best_model_name|display }}</span></div>
        <div class="meta-item"><span class="meta-label">Generated</span><span class="meta-value">{{ timestamp }}</span></div>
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
      <div class="summary-card"><span class="label">Missing values</span><span class="value">{{ data.missing_total|display }}</span></div>
      <div class="summary-card"><span class="label">Duplicate rows</span><span class="value">{{ data.duplicate_rows|display }}</span></div>
      <div class="summary-card"><span class="label">Selected model</span><span class="value">{{ training.best_model_name|display }}</span></div>
      <div class="summary-card"><span class="label">CV selection score</span><span class="value">{{ training.cv_selection_score|number }}</span><span class="subvalue">{{ training.selection_metric|display }}</span></div>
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
        <tr><td>Feature names</td><td>{{ data.columns_display|display }}</td></tr>
        <tr><td>Missing values</td><td>{{ data.missing_total|display }}</td></tr>
        <tr><td>Duplicate rows</td><td>{{ data.duplicate_rows|display }}</td></tr>
        <tr><td>Numeric columns</td><td>{{ data.numeric_columns_count|display }}</td></tr>
        <tr><td>Categorical columns</td><td>{{ data.categorical_columns_count|display }}</td></tr>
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
          <tr><td>CSV chunk size</td><td>{{ data.loading_metadata.chunk_size|display }}</td></tr>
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
        {% for key, value in readiness.items() %}
          <tr><td>{{ key }}</td><td>
            {% if value is sameas true %}<span class="status status-yes">Yes</span>
            {% elif value is sameas false %}<span class="status status-no">No</span>
            {% else %}{{ value|display }}{% endif %}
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
  <section class="section-block eda-section">
    <h2>Exploratory Data Analysis</h2>
    <p class="section-intro">The following visualizations were supplied by the analysis pipeline.</p>
    {% for figure in eda_figures %}
      {{ report_figure(figure.name, figure.label) }}
    {% endfor %}
  </section>
  {% endif %}

  {% if correlation_figure_names %}
    {% for correlation_name in correlation_figure_names %}
    <section class="section-block correlation-section">
      <h2>Feature Correlation Matrix{% if correlation_figure_names|length > 1 %} - Part {{ loop.index }} of {{ correlation_figure_names|length }}{% endif %}</h2>
      <p class="section-intro">{% if correlation_figure_names|length > 1 %}The full matrix is divided into labeled vector tiles so feature names and values remain readable. Each tile shows a row-feature block against a column-feature block.{% else %}This matrix is presented on its own page to preserve label size and visual clarity.{% endif %}</p>
      {{ report_figure(correlation_name, 'Feature correlation matrix') }}
    </section>
    {% endfor %}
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
            <tr><td>{{ operation.type }}</td><td>
              {% if operation.details %}
                {% for key, value in operation.details.items() %}
                  <strong>{{ key }}:</strong> {{ value|display }}{% if not loop.last %}<br>{% endif %}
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
            <tr><td>{{ result.model }}</td>{% for metric in training.metric_names %}<td>{{ result[metric]|number }}</td>{% endfor %}</tr>
          {% endfor %}
        </tbody>
      </table>
    {% elif training.results %}
      <p class="empty-state">Model results were supplied, but metric names were not available. The comparison table cannot be constructed reliably.</p>
    {% else %}
      <p class="empty-state">No cross-validation comparison results were supplied for this run.</p>
    {% endif %}
    {% if 'model_comparison' in figures %}
      {{ report_figure('model_comparison', 'Cross-validation model comparison') }}
    {% endif %}

    <div class="callout">
      <div class="callout-title">Selected model: {{ training.best_model_name|display }}</div>
      <p>Selection metric: {{ training.selection_metric|display }} · Mean CV score: {{ training.cv_selection_score|number }}</p>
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
          <tbody>{% for metric, value in training.evaluation.metrics.items() %}<tr><td>{{ metric }}</td><td>{{ value|number }}</td></tr>{% endfor %}</tbody>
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
      {{ report_figure('confusion_matrix', 'Confusion matrix') }}
    {% endif %}
    {% if 'predicted_vs_actual' in figures %}
      {{ report_figure('predicted_vs_actual', 'Predicted versus actual values') }}
    {% endif %}
    {% if 'residuals' in figures %}
      {{ report_figure('residuals', 'Residual distribution') }}
    {% endif %}
  </section>

  {% if 'feature_importance' in figures %}
  <section class="section-block">
    <h2>Model Explainability</h2>
    {{ report_figure('feature_importance', 'Feature importance') }}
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
    normalized_data = _normalize_data(data)
    normalized_training = _normalize_training(training)
    normalized_operations = _normalize_operations(operations)

    eda_payload = eda if isinstance(eda, dict) else {}
    summary = eda_payload.get("summary")
    summary = summary if isinstance(summary, dict) else {}

    readiness = _normalize_readiness(summary.get("readiness"))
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
    raw_report_figures = eda_payload.get("report_figures")
    merged_figures = {}
    if isinstance(raw_figures, dict):
        merged_figures.update(raw_figures)
    if isinstance(raw_report_figures, dict):
        merged_figures.update(raw_report_figures)
    figures = _normalize_figures(merged_figures)

    # Prefer report-only SVG tiles when the EDA producer supplies them. Keep
    # the original PNG correlation figure for existing UI consumers; it is
    # only hidden from this PDF when vector tiles are available.
    correlation_tile_names = sorted(
        name for name in figures if name.startswith("correlation_tile_")
    )
    if correlation_tile_names:
        figures.pop("correlation", None)
    correlation_figure_names = (
        correlation_tile_names
        if correlation_tile_names
        else (["correlation"] if "correlation" in figures else [])
    )

    figure_assets = _build_figure_assets(figures)
    eda_figures = [
        {"name": name, "label": FIGURE_LABELS.get(name, _humanize(name))}
        for name in figures
        if not name.startswith("correlation")
        and name not in {
            "model_comparison",
            "feature_importance",
            "confusion_matrix",
            "predicted_vs_actual",
            "residuals",
        }
    ]
    dataset_name = _dataset_display_name(normalized_data)

    recommendations = _recommendations(
        normalized_data,
        normalized_training,
        str(task_type or "").strip().lower(),
    )

    environment = Environment(
        autoescape=select_autoescape(["html", "xml"], default_for_string=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["number"] = _format_number
    environment.filters["display"] = _display_value
    environment.filters["percentage"] = _format_percentage
    environment.filters["fraction_percent"] = _format_fraction_percent

    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    safe_reference = _safe_report_reference(task_id)
    html = environment.from_string(HTML_TEMPLATE).render(
        timestamp=timestamp,
        report_reference=safe_reference,
        dataset_name=dataset_name,
        target_column=target_column,
        task_type_label=TASK_TYPE_LABELS.get(
            str(task_type or "").strip().lower(),
            _humanize(str(task_type or "Unknown task")),
        ),
        data=normalized_data,
        training=normalized_training,
        operations=normalized_operations,
        readiness=readiness,
        important_findings=important_findings,
        target_profile=target_profile,
        eda_figures=eda_figures,
        figures=figures,
        figure_assets=figure_assets,
        correlation_figure_names=correlation_figure_names,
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
                await page.evaluate("document.fonts.ready")
                await page.evaluate("Promise.all(Array.from(document.images, image => image.decode().catch(() => null)))")
                await page.pdf(
                    path=str(output_path),
                    format="A4",
                    print_background=True,
                    prefer_css_page_size=True,
                    display_header_footer=True,
                    margin={"top": "21mm", "bottom": "19mm", "left": "16mm", "right": "16mm"},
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


def _normalize_data(data: Any) -> dict[str, Any]:
    """Normalize dataset metadata without inventing numeric defaults."""
    result = dict(data) if isinstance(data, dict) else {}

    for key in ("n_rows", "n_columns", "missing_total", "duplicate_rows"):
        result[key] = _optional_non_negative_int(result.get(key))

    columns = result.get("columns")
    result["columns"] = _normalize_string_list(columns)
    result["columns_display"] = ", ".join(result["columns"]) if result["columns"] is not None else None
    if result["n_columns"] is None and result["columns"] is not None:
        result["n_columns"] = len(result["columns"])

    for key in ("numeric_columns", "categorical_columns"):
        result[key] = _normalize_string_list(result.get(key))
    result["numeric_columns_count"] = (
        len(result["numeric_columns"]) if result["numeric_columns"] is not None else None
    )
    result["categorical_columns_count"] = (
        len(result["categorical_columns"]) if result["categorical_columns"] is not None else None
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
        details = operation.get("details")
        details = details if isinstance(details, dict) else {}
        normalized_details = {
            str(key): _safe_detail_value(value)
            for key, value in details.items()
        }
        normalized.append({
            "type": _optional_text(operation.get("type")) or "Unspecified operation",
            "details": normalized_details,
        })
    return normalized


def _normalize_readiness(readiness: Any) -> dict[str, Any]:
    return dict(readiness) if isinstance(readiness, dict) else {}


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
    """Normalize safe PNG/SVG figures to base64 without changing the caller contract.

    Existing PNG base64 payloads remain unchanged. SVG support allows the EDA
    producer to supply vector charts for labels and dense correlation matrices.
    """
    if not isinstance(figures, dict):
        return {}

    valid: dict[str, str] = {}
    for name, value in figures.items():
        if not isinstance(name, str):
            continue
        normalized = _normalize_figure_value(value)
        if normalized is None:
            logger.warning("Skipping invalid, unsafe, or oversized report figure: %s", name)
            continue
        valid[name] = normalized

    ordered_names = [name for name in FIGURE_ORDER if name in valid]
    ordered_names.extend(sorted(name for name in valid if name not in FIGURE_ORDER))
    return {name: valid[name] for name in ordered_names}


def _normalize_figure_value(value: Any) -> str | None:
    """Accept legacy PNG strings plus safe SVG/PNG data-URI or typed payloads."""
    mime_hint = None
    if isinstance(value, dict):
        mime_hint = value.get("mime_type") or value.get("format")
        value = value.get("data") or value.get("content")
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, str):
        candidate = value.strip()
        if candidate.startswith("data:"):
            header, separator, payload = candidate.partition(",")
            if not separator or ";base64" not in header.lower():
                return None
            mime_hint = header[5:].split(";", 1)[0].lower()
            candidate = payload.strip()
        if candidate.startswith("<"):
            raw = candidate.encode("utf-8")
            mime_hint = "image/svg+xml"
        else:
            if len(candidate) > ((MAX_FIGURE_BYTES + 2) // 3) * 4:
                return None
            try:
                raw = base64.b64decode(candidate, validate=True)
            except (binascii.Error, ValueError):
                return None
    else:
        return None

    if not raw or len(raw) > MAX_FIGURE_BYTES:
        return None

    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(raw) < 24:
            return None
        width, height = struct.unpack(">II", raw[16:24])
        if not _valid_figure_dimensions(width, height):
            return None
        return base64.b64encode(raw).decode("ascii")

    if "svg" in str(mime_hint or "").lower() or raw.lstrip().startswith(b"<"):
        sanitized = _sanitize_svg(raw)
        if sanitized is None:
            return None
        return base64.b64encode(sanitized).decode("ascii")

    return None


def _valid_figure_dimensions(width: int, height: int) -> bool:
    return (
        isinstance(width, int)
        and isinstance(height, int)
        and 1 <= width <= MAX_FIGURE_DIMENSION
        and 1 <= height <= MAX_FIGURE_DIMENSION
    )


def _sanitize_svg(raw: bytes) -> bytes | None:
    """Parse and remove active/external SVG content before PDF embedding."""
    if not raw or len(raw) > MAX_FIGURE_BYTES:
        return None
    upper = raw.upper()
    # Matplotlib emits a harmless external SVG 1.1 DOCTYPE. Strip that exact
    # declaration before parsing; reject entity declarations and every other
    # DOCTYPE form so embedded XML cannot introduce entity expansion.
    if b"<!ENTITY" in upper:
        return None
    sanitized_source = re.sub(
        rb'<!DOCTYPE\s+svg\s+PUBLIC\s+["\'][^"\']*["\']\s+["\'][^"\']*["\']\s*>',
        b"",
        raw,
        count=1,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if b"<!DOCTYPE" in sanitized_source.upper():
        return None
    try:
        root = ET.fromstring(sanitized_source)
    except (ET.ParseError, ValueError):
        return None

    local_root = root.tag.rsplit("}", 1)[-1].lower() if isinstance(root.tag, str) else ""
    if local_root != "svg":
        return None

    blocked_tags = {"script", "foreignobject", "iframe", "object", "embed", "audio", "video"}
    parent_map = {child: parent for parent in root.iter() for child in parent}
    for element in list(root.iter()):
        local_tag = element.tag.rsplit("}", 1)[-1].lower() if isinstance(element.tag, str) else ""
        if local_tag in blocked_tags:
            parent = parent_map.get(element)
            if parent is not None:
                parent.remove(element)
            elif element is root:
                return None
            continue
        for attribute in list(element.attrib):
            local_attribute = attribute.rsplit("}", 1)[-1].lower()
            attribute_value = element.attrib.get(attribute, "")
            lowered = attribute_value.strip().lower()
            if local_attribute.startswith("on"):
                element.attrib.pop(attribute, None)
            elif local_attribute in {"href", "src"} and lowered and not lowered.startswith("#"):
                element.attrib.pop(attribute, None)
            elif "javascript:" in lowered or "expression(" in lowered:
                element.attrib.pop(attribute, None)
            elif "url(" in lowered and not re.search(r"url\(\s*['\"]?#", lowered):
                element.attrib.pop(attribute, None)
        if local_tag == "style" and element.text:
            style_text = element.text.lower()
            if "url(" in style_text and not re.search(r"url\(\s*['\"]?#", style_text):
                element.text = ""

    # Validate explicit size or viewBox so pathological dimensions are rejected.
    width = _svg_dimension(root.attrib.get("width"))
    height = _svg_dimension(root.attrib.get("height"))
    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if (width is None or height is None) and view_box:
        try:
            parts = [float(part) for part in re.split(r"[ ,]+", view_box.strip())]
            if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
                width = width or parts[2]
                height = height or parts[3]
        except (TypeError, ValueError):
            pass
    width = width or 1200.0
    height = height or 800.0
    if not _valid_figure_dimensions(int(width), int(height)):
        return None

    sanitized = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return sanitized if len(sanitized) <= MAX_FIGURE_BYTES else None


def _svg_dimension(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*$", value, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        number = float(match.group(1))
    except ValueError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _figure_dimensions(name: str, encoded: str) -> tuple[str, int, int] | None:
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24:
        width, height = struct.unpack(">II", raw[16:24])
        return ("image/png", width, height) if _valid_figure_dimensions(width, height) else None
    if raw.lstrip().startswith(b"<?xml") or raw.lstrip().startswith(b"<svg") or b"<svg" in raw[:500]:
        try:
            root = ET.fromstring(raw)
            width = _svg_dimension(root.attrib.get("width"))
            height = _svg_dimension(root.attrib.get("height"))
            view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
            if (width is None or height is None) and view_box:
                parts = [float(part) for part in re.split(r"[ ,]+", view_box.strip())]
                if len(parts) == 4:
                    width = width or parts[2]
                    height = height or parts[3]
            width = int(width or 1200)
            height = int(height or 800)
            if _valid_figure_dimensions(width, height):
                return "image/svg+xml", width, height
        except (ET.ParseError, TypeError, ValueError):
            return None
    return None


def _build_figure_assets(figures: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Prepare data URIs and DPI-aware physical dimensions for print output."""
    assets: dict[str, dict[str, Any]] = {}
    for name, encoded in figures.items():
        details = _figure_dimensions(name, encoded)
        if details is None:
            continue
        mime_type, pixel_width, pixel_height = details
        is_vector = mime_type == "image/svg+xml"
        is_correlation = name == "correlation" or name.startswith("correlation_tile_")
        target_dpi = CORRELATION_TARGET_DPI if is_correlation else RASTER_TARGET_DPI
        max_height = CORRELATION_FIGURE_MAX_HEIGHT_MM if is_correlation else REPORT_FIGURE_MAX_HEIGHT_MM

        if is_vector:
            natural_width_mm = REPORT_PAGE_WIDTH_MM
            natural_height_mm = natural_width_mm * pixel_height / pixel_width
        else:
            natural_width_mm = pixel_width * 25.4 / target_dpi
            natural_height_mm = pixel_height * 25.4 / target_dpi

        scale = min(
            1.0,
            REPORT_PAGE_WIDTH_MM / max(natural_width_mm, 0.001),
            max_height / max(natural_height_mm, 0.001),
        )
        display_width = max(20.0, natural_width_mm * scale)
        display_height = max(10.0, natural_height_mm * scale)
        quality_note = None
        if is_correlation and not is_vector and pixel_width < 1100:
            quality_note = (
                f"The source correlation chart is a raster image ({pixel_width:,} × {pixel_height:,} px). "
                "It is kept at a print-safe size to avoid additional blur; the analysis pipeline should emit SVG for the sharpest labels."
            )

        assets[name] = {
            "src": f"data:{mime_type};base64,{encoded}",
            "width_mm": round(display_width, 2),
            "height_mm": round(display_height, 2),
            "pixel_width": pixel_width,
            "pixel_height": pixel_height,
            "is_vector": is_vector,
            "quality_note": quality_note,
        }
    return assets


def _dataset_display_name(data: dict[str, Any]) -> str:
    for key in ("dataset_name", "name", "original_filename", "filename", "source_name"):
        value = _optional_text(data.get(key))
        if value:
            return Path(value).stem if Path(value).suffix else value
    return "Dataset analysis"


def _recommendations(
    data: dict[str, Any],
    training: dict[str, Any],
    task_type: str,
) -> list[str]:
    """Create evidence-based recommendations without claiming unrecorded work."""
    recommendations: list[str] = []

    missing_total = data.get("missing_total")
    if isinstance(missing_total, int) and not isinstance(missing_total, bool):
        if missing_total > 0:
            recommendations.append(
                f"{missing_total:,} missing value(s) were detected. Review the recorded preprocessing operations before concluding how they were handled."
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
    """Backward-compatible validator; accepts PNG and sanitized SVG figures."""
    return _normalize_figure_value(value) is not None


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
