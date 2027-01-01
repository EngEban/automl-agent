"""Deterministic PDF report generator for Melyron AutoML.

The generator deliberately reports only facts supplied by the analysis pipeline.
Missing metadata is displayed as "N/A" rather than being silently converted to
zero, and recommendations never claim that an operation was performed unless
that operation is explicitly represented in the run data.

Public API compatibility (unchanged):
    generate_report(task_id, data, eda, operations, training, task_type,
                    target_column) -> pathlib.Path
    generate_clustering_report(task_id, payload) -> (pdf_path | None, html_path)
    generate_anomaly_report(task_id, payload) -> (pdf_path | None, html_path)
    generate_dimensionality_reduction_report(task_id, payload) -> (pdf_path | None, html_path)

Design (v2.0, "Carbon & Citrus"):
    * One design system (tokens, components, Jinja macros) shared by all four
      report types. See the "Melyron report design system" block below.
    * Numbered sections, a contents list, KPI cards, figure numbering and a
      framed cover. Section numbers come from a single outline built in Python.
    * Optional self-hosted fonts: put BricolageGrotesque.ttf, Geist.ttf and
      GeistMono.ttf in the directory named by ``MELYRON_REPORT_FONT_DIR``.
      Without them the reports use system fonts, so rendering never depends on
      the network.
    * ``report_chart_style()`` returns matplotlib rcParams so the figures that
      the pipeline embeds can share the report palette.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from html import escape as _escape_html
import logging
import math
import os
import re
import struct
import sys
import threading
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from app.config.settings import is_desktop_local, settings

logger = logging.getLogger(__name__)


class PdfRenderError(RuntimeError):
    """The PDF renderer could not produce a usable PDF document."""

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

# ---------------------------------------------------------------------------
# Melyron report design system (v2.0, "Carbon & Citrus")
#
# One set of tokens, components and Jinja macros is shared by every report
# type. Change the look of all reports here, not in the individual templates.
# ---------------------------------------------------------------------------
REPORT_DESIGN_VERSION = "2.0"

BRAND = {
    "carbon": "#14130F",
    "ink": "#1B1A17",
    "muted": "#5E5A4E",
    "line": "#E3DFD2",
    "ivory": "#F8F6EF",
    "lemon": "#F5E24A",
    "orange": "#FF7A1A",
    "orange_ink": "#B84800",
    "teal": "#146D67",
}

# Series colours for charts. Pass report_chart_style() to matplotlib so the
# figures supplied to this module match the report (see its docstring).
CHART_PALETTE = ("#D8691A", "#17756F", "#7A4A78", "#8A7A00", "#55697A")


def report_chart_style() -> dict[str, Any]:
    """Return matplotlib rcParams that match the report design.

    Optional helper for the code that produces the figures embedded in the
    report::

        import matplotlib as mpl
        with mpl.rc_context(report_chart_style()):
            fig, ax = plt.subplots(figsize=(7, 4))
    """
    return {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#8A8576",
        "axes.labelcolor": BRAND["muted"],
        "axes.titlecolor": BRAND["ink"],
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": BRAND["line"],
        "grid.linewidth": 0.8,
        "xtick.color": BRAND["muted"],
        "ytick.color": BRAND["muted"],
        "text.color": BRAND["ink"],
        "font.family": ["Geist", "Inter", "DejaVu Sans"],
        "axes.prop_cycle": f"cycler('color', {list(CHART_PALETTE)!r})",
    }


# Logo: a hexagon (the model) holding data points and a fitted curve that ends
# in the result node. Self-contained SVG, no external references.
_LOGO_MARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="Melyron">'
    '<defs><linearGradient id="mlg" x1="0" x2="1"><stop offset="0" stop-color="#F5E24A"/>'
    '<stop offset="1" stop-color="#FF7A1A"/></linearGradient></defs>'
    '<path d="M32 3L57.1 17.5L57.1 46.5L32 61L6.9 46.5L6.9 17.5Z" fill="#0A0A0B" stroke="#FF7A1A" '
    'stroke-width="2.6" stroke-linejoin="round"/>'
    '<g fill="#F5E24A" opacity=".75"><circle cx="17" cy="17" r="1.9"/><circle cx="22" cy="30" r="1.9"/>'
    '<circle cx="24" cy="22" r="1.9"/><circle cx="28" cy="38" r="1.9"/><circle cx="34" cy="36" r="1.9"/>'
    '<circle cx="38" cy="43" r="1.9"/><circle cx="43" cy="41" r="1.9"/><circle cx="47" cy="46" r="1.9"/>'
    '<circle cx="31" cy="31" r="1.9"/><circle cx="21" cy="40" r="1.9"/></g>'
    '<path d="M14 21C20 40 30 44 49 45" fill="none" stroke="url(#mlg)" stroke-width="3.2" stroke-linecap="round"/>'
    '<circle cx="49" cy="45" r="4.4" fill="#FF7A1A"/></svg>'
)


def _cover_art_svg() -> str:
    """Deterministic neural-network motif used on the cover and banners."""
    layers = (3, 5, 6, 5, 3)
    width, height = 520, 420
    nodes: list[list[tuple[float, float]]] = []
    for i, count in enumerate(layers):
        x = 40 + i * (width - 80) / (len(layers) - 1)
        column = []
        for j in range(count):
            y = height * (j + 1) / (count + 1) + (14 if (i + j) % 2 else -14)
            column.append((round(x, 1), round(y, 1)))
        nodes.append(column)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" aria-hidden="true">']
    parts.append('<g stroke="#F5E24A" stroke-opacity=".16" stroke-width="1" fill="none">')
    for left, right in zip(nodes, nodes[1:], strict=False):
        for ax, ay in left:
            for bx, by in right:
                parts.append(f'<path d="M{ax} {ay}L{bx} {by}"/>')
    parts.append("</g>")
    signal = [column[len(column) // 2] for column in nodes]
    path = "M" + "L".join(f"{x} {y}" for x, y in signal)
    parts.append(f'<path d="{path}" stroke="#FF7A1A" stroke-width="2.2" stroke-opacity=".9" fill="none" stroke-linejoin="round"/>')
    for column in nodes:
        for x, y in column:
            parts.append(f'<circle cx="{x}" cy="{y}" r="3.4" fill="#F5E24A" fill-opacity=".85"/>')
    for x, y in signal:
        parts.append(f'<circle cx="{x}" cy="{y}" r="5.2" fill="#FF7A1A"/>')
    lx, ly = signal[-1]
    parts.append(f'<circle cx="{lx}" cy="{ly}" r="13" fill="none" stroke="#FF7A1A" stroke-opacity=".55"/>')
    parts.append("</svg>")
    return "".join(parts)


# Optional self-hosted fonts. Put BricolageGrotesque.ttf, Geist.ttf and
# GeistMono.ttf in $MELYRON_REPORT_FONT_DIR and
# they are embedded in every report. Without them the reports fall back to the
# system fonts named in the CSS, so rendering never depends on the network.
_FONT_FILES = (
    ("Bricolage Grotesque", "BricolageGrotesque.ttf", "200 800"),
    ("Geist", "Geist.ttf", "100 900"),
    ("Geist Mono", "GeistMono.ttf", "100 900"),
)
_MAX_FONT_BYTES = 3 * 1024 * 1024


@lru_cache(maxsize=1)
def _font_face_css() -> str:
    directory = os.environ.get("MELYRON_REPORT_FONT_DIR")
    if not directory:
        return ""
    rules = []
    for family, filename, weight in _FONT_FILES:
        path = Path(directory) / filename
        try:
            if path.is_file() and path.stat().st_size <= _MAX_FONT_BYTES:
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                rules.append(
                    f'@font-face{{font-family:"{family}";font-style:normal;font-weight:{weight};'
                    f'src:url(data:font/ttf;base64,{encoded}) format("truetype");}}'
                )
        except OSError:
            logger.warning("Could not read report font %s", path)
    return "\n".join(rules)


_BASE_CSS = r"""
:root {
  --carbon: #14130F; --ink: #1B1A17; --muted: #5E5A4E; --faint: #8A8576;
  --line: #E3DFD2; --paper: #FFFFFF; --ivory: #F8F6EF; --ivory-2: #F0EDE2;
  --lemon: #F5E24A; --lemon-soft: #FBF6C9; --orange: #FF7A1A; --orange-ink: #B84800; --orange-soft: #FDEBDD;
  --teal: #146D67; --teal-soft: #E2F1EF;
  --chart-1: #D8691A; --chart-2: #17756F; --chart-3: #7A4A78; --chart-4: #8A7A00; --chart-5: #55697A;
  --ok: #1C7142; --ok-soft: #E4F2EA; --warn: #9A5400; --warn-soft: #FBEFD9; --bad: #B3261E; --bad-soft: #FBE7E4;
  --font-display: "Bricolage Grotesque", "Inter", "Segoe UI", Arial, sans-serif;
  --font-body: "Geist", "Inter", "Segoe UI", Arial, sans-serif;
  --font-mono: "Geist Mono", "JetBrains Mono", Consolas, "SFMono-Regular", "Courier New", monospace;
}
@page { size: A4; margin: 21mm 16mm 19mm; }
* { box-sizing: border-box; }
html, body { padding: 0; margin: 0; }
body {
  font-family: var(--font-body); color: var(--ink); background: var(--paper);
  font-size: 9.4pt; line-height: 1.55;
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
}
h1, h2, h3, p { margin-top: 0; }
p { margin: 1.4mm 0 3mm; }
a { color: inherit; }
code, .mono { font-family: var(--font-mono); }
code { font-size: 8pt; background: var(--ivory-2); padding: .3mm 1.4mm; border-radius: 1mm; overflow-wrap: anywhere; }
.muted { color: var(--muted); font-size: 8pt; }
.small { font-size: 8pt; }

/* --- section headings --------------------------------------------------- */
h2 {
  position: relative; display: flex; align-items: baseline; gap: 3mm;
  font: 800 15.5pt/1.2 var(--font-display); letter-spacing: -.015em; color: var(--ink);
  margin: 9mm 0 3.5mm; padding-bottom: 2.6mm; border-bottom: 1px solid var(--line);
  break-after: avoid; page-break-after: avoid;
}
h2::after { content: ""; position: absolute; left: 0; bottom: -1px; width: 30mm; height: 2px; background: linear-gradient(90deg, var(--lemon), var(--orange)); }
.sec-num { font: 500 7.6pt var(--font-mono); letter-spacing: .08em; background: var(--carbon); color: var(--lemon); padding: .6mm 2.4mm; border-radius: 99px; transform: translateY(-.6mm); }
h3 { font: 700 10.5pt var(--font-display); color: var(--ink); margin: 5mm 0 1.6mm; break-after: avoid; }
.section-intro { color: var(--muted); margin: -.6mm 0 3.4mm; }
.section-block { break-inside: auto; }
.eda-section, .correlation-section { break-before: page; page-break-before: always; }

/* --- cover (full report) ------------------------------------------------ */
.cover {
  position: relative; overflow: hidden; display: flex; flex-direction: column;
  height: 254mm; max-height: 254mm; padding: 14mm 13mm 11mm; border-radius: 4mm;
  background: var(--carbon); color: #F4F1E8; break-after: page; page-break-after: always;
}
.cover-art { position: absolute; right: -14mm; top: 46mm; width: 158mm; opacity: .95; }
.cover-art svg, .banner-art svg { display: block; width: 100%; height: auto; }
.cover-top, .banner-top { position: relative; display: flex; align-items: center; gap: 3.2mm; }
.logo svg { display: block; width: 11mm; height: 11mm; }
.brand { font: 800 15pt var(--font-display); letter-spacing: -.01em; color: #fff; }
.pill { margin-left: auto; font: 500 6.6pt var(--font-mono); letter-spacing: .14em; text-transform: uppercase; color: var(--lemon); border: 1px solid rgba(245,226,74,.45); border-radius: 99px; padding: 1.5mm 3.4mm; }
.cover-main { position: relative; margin-top: 30mm; max-width: 130mm; }
.cover-kicker { font: 500 7.8pt var(--font-mono); letter-spacing: .16em; text-transform: uppercase; color: var(--lemon); }
.cover h1 { font: 800 40pt/1.0 var(--font-display); letter-spacing: -.035em; color: #fff; margin: 5mm 0 5mm; }
.cover h1 em { font-style: normal; color: var(--lemon); }
.cover-sub { color: #CFCBBD; font-size: 11pt; line-height: 1.5; max-width: 118mm; }
.cover-dataset { margin-top: 11mm; font: 700 17pt/1.2 var(--font-display); color: #fff; overflow-wrap: anywhere; }
.cover-dataset span { display: block; font: 500 6.8pt var(--font-mono); letter-spacing: .14em; text-transform: uppercase; color: var(--lemon); margin-bottom: 1.6mm; }
.cover-meta { position: relative; margin-top: auto; display: grid; grid-template-columns: repeat(3, 1fr); gap: 6mm 7mm; }
.meta-item { border-top: 1px solid rgba(255,255,255,.2); padding-top: 2.4mm; min-width: 0; }
.meta-label { display: block; font: 500 6.4pt var(--font-mono); letter-spacing: .13em; text-transform: uppercase; color: #A9A598; margin-bottom: .8mm; }
.meta-value { display: block; font-weight: 600; font-size: 9.4pt; color: #fff; overflow-wrap: anywhere; }
.meta-value.mono { font-size: 8pt; }
.cover-foot { position: relative; margin-top: 9mm; font-size: 7.4pt; color: #A9A598; }

/* --- banner (single-page reports) -------------------------------------- */
.banner { position: relative; overflow: hidden; background: var(--carbon); color: #F4F1E8; border-radius: 3.4mm; padding: 7mm 8mm 6mm; margin-bottom: 5mm; }
.banner-art { position: absolute; right: -10mm; top: -4mm; width: 92mm; opacity: .8; }
.banner h1 { position: relative; font: 800 25pt/1.04 var(--font-display); letter-spacing: -.03em; color: #fff; margin: 7mm 0 1.6mm; }
.banner-sub { position: relative; color: #CFCBBD; margin: 0 0 5mm; max-width: 112mm; }
.banner-meta { position: relative; display: grid; grid-template-columns: repeat(3, 1fr); gap: 4mm 6mm; }
.banner .meta-item { padding-top: 2mm; }

/* --- KPI cards ---------------------------------------------------------- */
.kpis { display: grid; gap: 3mm; margin: 3.4mm 0 4mm; }
.kpis-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.kpis-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.kpis-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.kpi { position: relative; break-inside: avoid; page-break-inside: avoid; background: var(--ivory); border: 1px solid var(--line); border-radius: 2.6mm; padding: 3.2mm 3.4mm 3.2mm 4.8mm; min-width: 0; }
.kpi::before { content: ""; position: absolute; left: 0; top: 3mm; bottom: 3mm; width: 1.1mm; border-radius: 0 1mm 1mm 0; background: var(--lemon); }
.kpi-label { display: block; font: 500 6.4pt var(--font-mono); letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.kpi-value { display: block; margin-top: 1mm; font: 800 14.5pt/1.15 var(--font-display); letter-spacing: -.02em; color: var(--ink); overflow-wrap: anywhere; }
.kpi-sub { display: block; margin-top: .6mm; font-size: 7.4pt; color: var(--muted); overflow-wrap: anywhere; }
.kpi-hero { background: var(--carbon); border-color: var(--carbon); }
.kpi-hero .kpi-value { color: var(--lemon); }
.kpi-hero .kpi-label, .kpi-hero .kpi-sub { color: #B9B5A6; }
.kpi-warn::before { background: var(--orange); }
.kpi-bad::before { background: var(--bad); }

/* --- callouts ----------------------------------------------------------- */
.callout { break-inside: avoid; page-break-inside: avoid; margin: 4mm 0 5mm; padding: 3.2mm 4mm; background: var(--ivory); border: 1px solid var(--line); border-left: 1.3mm solid var(--lemon); border-radius: 0 2.4mm 2.4mm 0; }
.callout-title { font: 700 9.2pt var(--font-display); margin-bottom: .8mm; }
.callout-body p { margin: 0; }
.callout-body p + p { margin-top: 1.4mm; }
.callout-ok { border-left-color: var(--ok); background: var(--ok-soft); }
.callout-warn { border-left-color: var(--orange); background: var(--orange-soft); }
.callout-bad { border-left-color: var(--bad); background: var(--bad-soft); }

/* --- tables ------------------------------------------------------------- */
table { width: 100%; border-collapse: collapse; margin: 2.6mm 0 5mm; font-size: 8.4pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; page-break-inside: avoid; }
th { text-align: left; padding: 2.1mm 2.6mm; font: 500 6.6pt var(--font-mono); letter-spacing: .09em; text-transform: uppercase; color: var(--muted); border-bottom: 1.4px solid var(--ink); }
tbody th { font: 500 8.4pt var(--font-body); letter-spacing: 0; text-transform: none; color: var(--muted); border-bottom: 1px solid var(--line); vertical-align: top; }
td { padding: 2.1mm 2.6mm; border-bottom: 1px solid var(--line); vertical-align: top; overflow-wrap: anywhere; }
th.num, td.num { text-align: right; font-family: var(--font-mono); font-size: 8pt; white-space: nowrap; }
table.kv td:first-child, table.kv th:first-child { width: 36%; color: var(--muted); }
tr.is-best td { background: var(--lemon-soft); }
tr.is-best td:first-child { box-shadow: inset 1.2mm 0 0 var(--lemon); font-weight: 700; }
td .k { font: 500 7.2pt var(--font-mono); color: var(--muted); }
.bar { display: inline-block; width: 22mm; height: 1.7mm; margin-left: 2mm; border-radius: 1mm; background: var(--ivory-2); vertical-align: middle; overflow: hidden; }
.bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--lemon), var(--orange)); }
.empty-state { color: var(--muted); font-style: italic; padding: 3mm 3.6mm; background: var(--ivory); border: 1px dashed var(--line); border-radius: 2mm; }

/* --- badges ------------------------------------------------------------- */
.badge { display: inline-flex; align-items: center; gap: 1.4mm; font: 600 7pt var(--font-body); border-radius: 99px; padding: .6mm 2.4mm; background: var(--ivory-2); color: var(--muted); white-space: nowrap; }
.badge::before { content: ""; width: 1.7mm; height: 1.7mm; border-radius: 50%; background: currentColor; }
.badge-ok { color: var(--ok); background: var(--ok-soft); }
.badge-warn { color: var(--warn); background: var(--warn-soft); }
.badge-best { color: #1B1A17; background: var(--lemon); margin-left: 1.6mm; }

/* --- lists -------------------------------------------------------------- */
ul.rec { list-style: none; padding: 0; margin: 2mm 0 4mm; counter-reset: rec; }
ul.rec li { position: relative; counter-increment: rec; padding: 2.4mm 2mm 2.4mm 9mm; border-bottom: 1px solid var(--line); break-inside: avoid; }
ul.rec li::before { content: counter(rec); position: absolute; left: 0; top: 2.5mm; width: 5.6mm; height: 5.6mm; display: grid; place-items: center; border-radius: 50%; background: var(--carbon); color: var(--lemon); font: 500 7pt var(--font-mono); }
ul.rec.flag li::before { content: "!"; background: var(--orange); color: #1B1A17; font-weight: 700; }
ul.plain { padding-left: 5mm; margin: 2mm 0 4mm; } ul.plain li { margin: 1mm 0; }
.toc { columns: 2; column-gap: 9mm; margin: 2mm 0 4mm; }
.toc a { display: flex; gap: 3mm; padding: 1.6mm 0; border-bottom: 1px solid var(--line); text-decoration: none; break-inside: avoid; }
.toc .n { width: 6mm; font: 500 7.4pt var(--font-mono); color: var(--orange-ink); }

/* --- figures ------------------------------------------------------------ */
.figure { width: 100%; margin: 4mm 0 6mm; padding: 3.4mm; border: 1px solid var(--line); border-radius: 2.6mm; background: #fff; text-align: center; break-inside: avoid-page; page-break-inside: avoid; }
.figure figcaption { display: flex; align-items: baseline; gap: 2.6mm; text-align: left; margin-bottom: 2.6mm; }
.fig-no { font: 500 6.6pt var(--font-mono); letter-spacing: .1em; text-transform: uppercase; color: var(--orange-ink); }
.fig-title { font: 700 9pt var(--font-display); color: var(--ink); }
.figure img { display: block; max-width: 100%; max-height: 218mm; height: auto; margin: 0 auto; object-fit: contain; image-rendering: auto; }
.figure svg { max-width: 100%; height: auto; }
.figure-correlation { margin-top: 5mm; }
.figure-correlation img { max-height: 210mm; }
.figure-quality-note { color: var(--muted); font-size: 7pt; text-align: left; margin: 2mm 0 0; }
.s-axis { stroke: var(--faint); fill: none; } .s-bar { fill: var(--chart-1); } .s-dot { fill: var(--chart-2); opacity: .7; }
.s-text { font: 500 7pt var(--font-mono); fill: var(--muted); }

.method-note { margin-top: 7mm; padding-top: 3mm; border-top: 1px solid var(--line); color: var(--muted); font-size: 7.6pt; }
.footer { margin-top: 8mm; padding-top: 3mm; border-top: 1px solid var(--line); color: var(--muted); font-size: 7.6pt; }

@media screen {
  body { max-width: 196mm; margin: 0 auto; padding: 8mm; background: #EFECE2; }
  .cover, .banner { box-shadow: 0 12px 40px -18px rgba(0,0,0,.45); }
}
@media screen and (max-width: 720px) {
  .kpis-3, .kpis-4, .cover-meta, .banner-meta { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .toc { columns: 1; }
}
"""

# Jinja macros shared by every report.
_MACROS = r"""
{% set sec = namespace(n=0) %}
{% macro section_head(key, title) -%}
  {%- set found = (outline or {}).get(key) -%}
  {%- if found -%}{%- set num = found.num -%}{%- else -%}{%- set sec.n = sec.n + 1 -%}{%- set num = "%02d"|format(sec.n) -%}{%- endif -%}
  <h2 id="sec-{{ key }}"><span class="sec-num">{{ num }}</span><span>{{ title }}</span></h2>
{%- endmacro %}
{% macro kpi(label, value, sub=none, tone='') -%}
  <div class="kpi{% if tone %} kpi-{{ tone }}{% endif %}"><span class="kpi-label">{{ label }}</span><span class="kpi-value">{{ value }}</span>{% if sub %}<span class="kpi-sub">{{ sub }}</span>{% endif %}</div>
{%- endmacro %}
{% macro callout(title, tone='info') -%}
  <div class="callout callout-{{ tone }}"><div class="callout-title">{{ title }}</div><div class="callout-body">{{ caller() }}</div></div>
{%- endmacro %}
{% macro cover(kicker, title_a, title_b, subtitle, dataset, meta, pill) -%}
<section class="cover">
  <div class="cover-art">{{ cover_art_svg|safe }}</div>
  <div class="cover-top"><span class="logo">{{ logo_svg|safe }}</span><span class="brand">Melyron</span><span class="pill">{{ pill }}</span></div>
  <div class="cover-main">
    <div class="cover-kicker">{{ kicker }}</div>
    <h1>{{ title_a }}<br><em>{{ title_b }}</em></h1>
    <p class="cover-sub">{{ subtitle }}</p>
    <div class="cover-dataset"><span>Dataset</span>{{ dataset }}</div>
  </div>
  <div class="cover-meta">{% for label, value, mono in meta %}<div class="meta-item"><span class="meta-label">{{ label }}</span><span class="meta-value{% if mono %} mono{% endif %}">{{ value }}</span></div>{% endfor %}</div>
  <div class="cover-foot">Generated by Melyron AutoML · Results reflect the data and configuration recorded for this run.</div>
</section>
{%- endmacro %}
{% macro targetless_feature_selection(fs) -%}
{% if fs %}
<section class="section-block">
  {{ section_head('feature_selection', 'Feature Selection (targetless)') }}
  <p>Status: <strong>{{ fs.status|replace('_',' ') }}</strong>{% if fs.config %} · method <code>{{ fs.config.method }}</code> · threshold {{ fs.config.threshold|display }} · top_k {{ fs.config.top_k|display }} · min_features {{ fs.config.min_features|display }}{% endif %}. Only label-free variance/correlation filtering is available for unsupervised tasks; supervised methods are not executable here.</p>
  {% if fs.fallback and fs.fallback.applied %}{% call callout('Feature selection fallback applied', 'warn') %}<p>The requested selector could not be applied ({{ fs.fallback.reason }}). The run continued with the baseline prepared features and no feature selection (policy: {{ fs.fallback.policy|replace('_',' ') }}).</p>{% endcall %}{% endif %}
  {% if fs.excluded_session_target %}<p>Stored session target column <code>{{ fs.excluded_session_target.column }}</code> was automatically excluded from fitting. {{ fs.excluded_session_target.reason }}</p>{% endif %}
  <p>{{ fs.input_feature_count|number }} input features → {{ fs.transformed_feature_count|number }} prepared features → {{ fs.selected_count|number }} selected, {{ fs.dropped_count|number }} dropped by feature selection{% if fs.score_kind %} (score: {{ fs.score_kind }} of the prepared matrix){% endif %}. Preprocessing dropped {{ fs.preprocessing_dropped_count|number }} input feature(s) before selection.</p>
  {% if fs.selected %}<table><thead><tr><th>Selected prepared feature</th><th>Original feature</th><th class="num">Score</th><th>Reason</th></tr></thead><tbody>
  {% for item in fs.selected[:30] %}<tr><td><code>{{ item.name }}</code></td><td>{{ item.original_feature|display }}</td><td class="num mono">{{ item.score|number }}</td><td>{{ item.reason }}</td></tr>{% endfor %}
  </tbody></table>{% if fs.selected_count > 30 %}<p class="muted">Showing 30 of {{ fs.selected_count|number }} selected features; {{ (fs.selected_count - 30)|number }} more are recorded in the run metadata (preview truncation is explicit, not silent).</p>{% endif %}{% endif %}
  {% if fs.dropped %}<table><thead><tr><th>Dropped prepared feature</th><th>Original feature</th><th class="num">Score</th><th>Reason</th></tr></thead><tbody>
  {% for item in fs.dropped[:30] %}<tr><td><code>{{ item.name }}</code></td><td>{{ item.original_feature|display }}</td><td class="num mono">{{ item.score|number }}</td><td>{{ item.reason }}</td></tr>{% endfor %}
  </tbody></table>{% if fs.dropped_count > 30 %}<p class="muted">Showing 30 of {{ fs.dropped_count|number }} dropped features; {{ (fs.dropped_count - 30)|number }} more are recorded in the run metadata.</p>{% endif %}{% endif %}
  {% if fs.original_feature_mapping %}<p>Original feature mapping (prepared → source column), first {{ [fs.original_feature_mapping|length, 30]|min }} of {{ fs.original_feature_mapping_total_count|number }}{% if fs.original_feature_mapping_truncated_count %} ({{ fs.original_feature_mapping_truncated_count|number }} beyond the recorded preview){% endif %}: {% for item in fs.original_feature_mapping[:30] %}<code>{{ item.transformed_feature }}</code> → {{ item.original_feature|display }}{% if not loop.last %}; {% endif %}{% endfor %}</p>{% endif %}
  {% if fs.warnings %}<ul class="plain">{% for warning in fs.warnings %}<li>{{ warning }}</li>{% endfor %}</ul>{% endif %}
</section>
{% endif %}
{%- endmacro %}
{% macro banner(kicker, title, subtitle, meta) -%}
<header class="banner">
  <div class="banner-art">{{ cover_art_svg|safe }}</div>
  <div class="banner-top"><span class="logo">{{ logo_svg|safe }}</span><span class="brand">Melyron</span><span class="pill">{{ kicker }}</span></div>
  <h1>{{ title }}</h1>
  <p class="banner-sub">{{ subtitle }}</p>
  <div class="banner-meta">{% for label, value, mono in meta %}<div class="meta-item"><span class="meta-label">{{ label }}</span><span class="meta-value{% if mono %} mono{% endif %}">{{ value }}</span></div>{% endfor %}</div>
</header>
{%- endmacro %}
"""


def _document(title: str, body: str) -> str:
    """Wrap a report body with the shared head, CSS and macros."""
    assert "{{" not in _BASE_CSS and "{%" not in _BASE_CSS and "{#" not in _BASE_CSS
    return (
        '<!DOCTYPE html>\n<html lang="en" dir="ltr">\n<head>\n'
        '  <meta charset="UTF-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '  <meta name="generator" content="Melyron report design ' + REPORT_DESIGN_VERSION + '">\n'
        '  <title>Melyron | ' + title + '</title>\n'
        '  <style>\n{{ font_face_css|safe }}\n' + _BASE_CSS + '\n  </style>\n</head>\n<body>\n'
        + _MACROS + body + '\n</body>\n</html>\n'
    )



HTML_TEMPLATE = _document("Automated Analysis Report", r"""
{% set fig = namespace(n=0) %}
{% macro report_figure(name, alt) -%}
  {% set asset = figure_assets.get(name) %}
  {% if asset %}
    {% set fig.n = fig.n + 1 %}
    <figure class="figure{% if name == 'correlation' or name.startswith('correlation_tile_') %} figure-correlation{% endif %}">
      <figcaption><span class="fig-no">Figure {{ "%02d"|format(fig.n) }}</span><span class="fig-title">{{ figure_labels.get(name, name|replace('_', ' ')|title) }}</span></figcaption>
      <img src="{{ asset.src }}" alt="{{ alt }}" style="width: {{ asset.width_mm }}mm; max-width: 100%;">
      {% if asset.quality_note %}<p class="figure-quality-note">{{ asset.quality_note }}</p>{% endif %}
    </figure>
  {% endif %}
{%- endmacro %}

{{ cover(
  kicker='Automated Machine Learning',
  title_a='Data Analysis', title_b='Report',
  subtitle='A structured review of dataset quality, exploratory analysis, model selection, and independent evaluation.',
  dataset=dataset_name|display,
  pill='Automated analysis',
  meta=[
    ('Target feature', target_column|display, false),
    ('Task type', task_type_label|display, false),
    ('Best model', training.best_model_name|display, false),
    ('Dataset size', data.n_rows|display ~ ' rows · ' ~ data.n_columns|display ~ ' columns', false),
    ('Generated', timestamp, false),
    ('Report reference', report_reference, true)
  ]) }}

<section class="section-block">
  {{ section_head('summary', 'Executive Summary') }}
  <p class="section-intro">A concise overview of the dataset and the model evaluation recorded for this run.</p>
  {% set hold = training.evaluation.metrics.items()|list %}
  <div class="kpis kpis-3">
    {{ kpi('Selected model', training.best_model_name|display, tone='hero') }}
    {{ kpi('CV selection score', training.cv_selection_score|number, training.selection_metric|display) }}
    {% if training.evaluation.available is sameas true and hold %}
      {{ kpi('Holdout · ' ~ hold[0][0], hold[0][1]|number, 'Independent partition') }}
    {% elif training.evaluation.available is sameas false %}
      {{ kpi('Holdout evaluation', 'Unavailable', training.evaluation.reason|display, tone='warn') }}
    {% else %}
      {{ kpi('Holdout evaluation', 'Not stated') }}
    {% endif %}
  </div>
  <div class="kpis kpis-4">
    {{ kpi('Rows', data.n_rows|display) }}
    {{ kpi('Columns', data.n_columns|display) }}
    {{ kpi('Missing values', data.missing_total|display, missing_share) }}
    {{ kpi('Duplicate rows', data.duplicate_rows|display) }}
  </div>
  {% if training.evaluation.available is sameas true %}
    {% call callout('Independent holdout evaluation available', 'ok') %}<p>The report includes final metrics calculated on the recorded holdout partition. These results estimate performance for this run and do not guarantee performance on future data.</p>{% endcall %}
  {% elif training.evaluation.available is sameas false %}
    {% call callout('Independent holdout evaluation unavailable', 'warn') %}<p>{{ training.evaluation.reason|display }}. Interpret model performance with this limitation in mind.</p>{% endcall %}
  {% else %}
    {% call callout('Evaluation status not provided') %}<p>The run metadata does not specify whether an independent holdout evaluation was completed.</p>{% endcall %}
  {% endif %}
  {% if outline_items %}
    <h3>Contents</h3>
    <nav class="toc">{% for item in outline_items %}<a href="#sec-{{ item.key }}"><span class="n">{{ item.num }}</span><span>{{ item.title }}</span></a>{% endfor %}</nav>
  {% endif %}
</section>

<section class="section-block">
  {{ section_head('dataset', 'Dataset Overview') }}
  <table class="kv">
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
    <table class="kv">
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
      {% call callout('Sampled data', 'warn') %}<p>Profiling and exploratory analysis describe the loaded sample, not necessarily the full source dataset. Rare categories or target classes may be absent from a sample.</p>{% endcall %}
    {% elif data.loading_metadata.sampling_applied is sameas false %}
      <p class="muted">The loading metadata indicates that no sampling was applied.</p>
    {% endif %}
  {% endif %}
</section>

{% if readiness %}
<section class="section-block">
  {{ section_head('readiness', 'Data Readiness Assessment') }}
  <table class="kv">
    <thead><tr><th>Check</th><th>Recorded status</th></tr></thead>
    <tbody>
      {% for key, value in readiness.items() %}
        <tr><td>{{ key|humanize }}</td><td>
          {% if value is sameas true %}<span class="badge badge-ok">Yes</span>
          {% elif value is sameas false %}<span class="badge badge-warn">No</span>
          {% else %}{{ value|display }}{% endif %}
        </td></tr>
      {% endfor %}
    </tbody>
  </table>
</section>
{% endif %}

{% if important_findings %}
<section class="section-block">
  {{ section_head('quality', 'Data Quality Findings') }}
  <ul class="rec flag">{% for finding in important_findings %}<li>{{ finding }}</li>{% endfor %}</ul>
</section>
{% endif %}

{% if eda_figures %}
<section class="section-block eda-section">
  {{ section_head('eda', 'Exploratory Data Analysis') }}
  <p class="section-intro">The following visualizations were supplied by the analysis pipeline.</p>
  {% if scope_notes.eda %}<p class="muted">Scope: {{ scope_notes.eda }}</p>{% endif %}
  {% for figure in eda_figures %}
    {{ report_figure(figure.name, figure.label) }}
  {% endfor %}
</section>
{% endif %}

{% if correlation_figure_names %}
  {% for correlation_name in correlation_figure_names %}
  <section class="section-block correlation-section">
    {{ section_head('correlation', 'Feature Correlation Matrix' ~ (' · Part ' ~ loop.index ~ ' of ' ~ (correlation_figure_names|length) if correlation_figure_names|length > 1 else '')) }}
    <p class="section-intro">{% if correlation_figure_names|length > 1 %}The full matrix is divided into labeled vector tiles so feature names and values remain readable. Each tile shows a row-feature block against a column-feature block.{% else %}This matrix is presented on its own page to preserve label size and visual clarity.{% endif %}</p>
    {{ report_figure(correlation_name, 'Feature correlation matrix') }}
  </section>
  {% endfor %}
{% endif %}

{% if target_profile %}
<section class="section-block">
  {{ section_head('target', 'Target Variable Analysis') }}
  {% if target_profile.task_type == 'classification' %}
    <table class="kv">
      <thead><tr><th>Target characteristic</th><th>Value</th></tr></thead>
      <tbody>
        <tr><td>Number of classes</td><td>{{ target_profile.class_count|display }}</td></tr>
        <tr><td>Majority class share</td><td>{{ target_profile.majority_class_percentage|percentage }}{% if target_profile.majority_class_percentage is not none %}%{% endif %}</td></tr>
        <tr><td>Minority class share</td><td>{{ target_profile.minority_class_percentage|percentage }}{% if target_profile.minority_class_percentage is not none %}%{% endif %}</td></tr>
        <tr><td>Class imbalance detected</td><td>{% if target_profile.is_imbalanced is sameas true %}<span class="badge badge-warn">Yes</span>{% elif target_profile.is_imbalanced is sameas false %}<span class="badge badge-ok">No</span>{% else %}{{ target_profile.is_imbalanced|display }}{% endif %}</td></tr>
      </tbody>
    </table>
    {% if target_profile.class_distribution %}
      <h3>Class Distribution</h3>
      <table>
        <thead><tr><th>Class</th><th class="num">Rows</th><th>Share</th></tr></thead>
        <tbody>{% for item in target_profile.class_distribution %}<tr><td>{{ item.label|display }}</td><td class="num">{{ item.count|display }}</td><td>{{ item.percentage|percentage }}{% if item.percentage is not none %}%{% endif %}{% if item.percentage is number %}<span class="bar"><i style="width: {{ [[item.percentage, 0]|max, 100]|min }}%"></i></span>{% endif %}</td></tr>{% endfor %}</tbody>
      </table>
    {% endif %}
  {% elif target_profile.task_type == 'regression' %}
    <table class="kv">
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
  {{ section_head('operations', 'Applied Data Operations') }}
  {% if scope_notes.operations %}<p class="muted">Scope: {{ scope_notes.operations }}</p>{% endif %}
  {% if operations %}
    <table>
      <thead><tr><th style="width: 30%">Operation</th><th>Recorded details</th></tr></thead>
      <tbody>
        {% for operation in operations %}
          <tr><td><strong>{{ operation.type }}</strong></td><td>
            {% if operation.details %}
              {% for key, value in operation.details.items() %}
                <span class="k">{{ key }}</span> {{ value|display }}{% if not loop.last %}<br>{% endif %}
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

{% set fs = training.feature_selection_section %}
{% if fs.available %}
<section class="section-block">
  {{ section_head('feature_selection', 'Feature Selection') }}
  <p class="section-intro">Recorded with this training run (resolved configuration and fitted result), not from current interface settings.</p>
  {% if fs.applied %}
    {% call callout(fs.status_label, 'ok') %}<p>Source: {{ fs.source_label|display }}{% if fs.outcome %} · Outcome: {{ fs.outcome }}{% endif %}{% if fs.fallback_used is sameas true %} · A planned fallback was used; see the attempts below.{% endif %}</p>{% endcall %}
  {% elif fs.recorded %}
    {% call callout(fs.status_label, 'warn') %}<p>{% if fs.source_label %}Source: {{ fs.source_label }}. {% endif %}{% if fs.outcome %}Outcome: {{ fs.outcome }}. {% endif %}No selector was fitted for the reported model.</p>{% endcall %}
  {% else %}
    {% call callout(fs.status_label, 'warn') %}<p>The saved record for this run does not state whether feature selection was applied.</p>{% endcall %}
  {% endif %}
  {% for note in fs.notes %}<p class="muted">{{ note }}</p>{% endfor %}
  {% if fs.recorded %}
  <table class="kv">
    <thead><tr><th>Feature-selection detail</th><th>Recorded value</th></tr></thead>
    <tbody>
      <tr><td>Applied</td><td>{{ fs.applied|display }}</td></tr>
      {% if fs.method %}<tr><td>Effective method</td><td>{{ fs.method }}</td></tr>{% endif %}
      {% if fs.source_label %}<tr><td>Source</td><td>{{ fs.source_label }}</td></tr>{% endif %}
      {% if fs.decision_reason %}<tr><td>Decision reason</td><td>{{ fs.decision_reason }}</td></tr>{% endif %}
      {% if fs.policy_rule_id %}<tr><td>Policy rule</td><td>{{ fs.policy_rule_id }}</td></tr>{% endif %}
      {% if fs.policy_version %}<tr><td>Policy version</td><td>{{ fs.policy_version }}</td></tr>{% endif %}
      {% if fs.recommendation_id %}<tr><td>Recommendation</td><td><span class="mono">{{ fs.recommendation_id }}</span>{% if fs.request_mode %} ({{ fs.request_mode }}){% endif %}</td></tr>{% endif %}
      {% if fs.fallback_plan %}<tr><td>Planned fallback chain</td><td>{{ fs.fallback_plan }}</td></tr>{% endif %}
      {% if fs.fallback_used is not none %}<tr><td>Fallback used</td><td>{{ fs.fallback_used|display }}</td></tr>{% endif %}
      {% if fs.fit_partition %}<tr><td>Fit partition</td><td>{{ fs.fit_partition|replace('_', ' ') }}{% if fs.fit_rows is not none %} · {{ fs.fit_rows|display }} rows{% endif %}</td></tr>{% endif %}
      {% if fs.input_features is not none %}<tr><td>Transformed input features</td><td>{{ fs.input_features|display }}{% if fs.original_source_features is not none %} from {{ fs.original_source_features|display }} original source features{% endif %}</td></tr>{% endif %}
      {% if fs.retained_features is not none %}<tr><td>Retained features</td><td>{{ fs.retained_features|display }}</td></tr>{% endif %}
      {% if fs.fingerprint %}
        <tr><td>Dataset fingerprint</td><td>{% if fs.fingerprint.sha256 %}<span class="mono">{{ fs.fingerprint.sha256 }}</span>{% else %}Unavailable{% if fs.fingerprint.reason %} ({{ fs.fingerprint.reason }}){% endif %}{% endif %}{% if fs.fingerprint.algorithm %} · {{ fs.fingerprint.algorithm }}{% endif %}{% if fs.fingerprint.row_count is not none %} · {{ fs.fingerprint.row_count|display }} rows × {{ fs.fingerprint.column_count|display }} columns{% endif %}</td></tr>
      {% endif %}
    </tbody>
  </table>
  {% if fs.opt_out %}
    {% call callout('User opt-out recorded', 'warn') %}<p>{{ fs.opt_out.reason|display }}{% if fs.opt_out.source %} Source: {{ fs.opt_out.source }}.{% endif %} Automatic selection and the shadow proposal were both skipped for this run.</p>{% endcall %}
  {% endif %}
  {% if fs.parameters %}
  <h3>Resolved selector parameters</h3>
  <table class="kv"><thead><tr><th>Parameter</th><th>Recorded value</th></tr></thead>
    <tbody>{% for row in fs.parameters %}<tr><td>{{ row.key }}</td><td>{{ row.value|display }}</td></tr>{% endfor %}</tbody>
  </table>
  {% endif %}
  {% if fs.fitted_configuration %}
  <h3>Fitted selector configuration</h3>
  <table class="kv"><thead><tr><th>Parameter</th><th>Fitted value</th></tr></thead>
    <tbody>{% for row in fs.fitted_configuration %}<tr><td>{{ row.key }}</td><td>{{ row.value|display }}</td></tr>{% endfor %}</tbody>
  </table>
  {% endif %}
  {% if fs.attempts %}
  <h3>Selection attempts</h3>
  <table>
    <thead><tr><th class="num">Attempt</th><th>Method</th><th>Configuration</th><th>Status</th><th>Failure</th><th>Final effective</th></tr></thead>
    <tbody>
      {% for attempt in fs.attempts %}
      <tr><td class="num">{{ attempt.attempt|display }}</td><td>{{ attempt.method|display }}{% if attempt.policy_selected %} <span class="badge">policy-selected</span>{% endif %}</td><td>{{ attempt.configuration|display }}</td><td>{{ attempt.status|display }}</td><td>{% if attempt.failure_category %}{{ attempt.failure_category }}{% if attempt.failure_phase %} during {{ attempt.failure_phase }}{% endif %}{% else %}—{% endif %}</td><td>{{ attempt.final_effective|display }}</td></tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if fs.benchmark %}
  <h3>Benchmark provenance</h3>
  <p class="muted">This configuration was adopted from a recorded feature-selection benchmark and approved through the recommendation lifecycle before training.</p>
  <table class="kv"><thead><tr><th>Benchmark detail</th><th>Recorded value</th></tr></thead>
    <tbody>
      <tr><td>Benchmark</td><td><span class="mono">{{ fs.benchmark.benchmark_id }}</span></td></tr>
      {% if fs.benchmark.candidate_id %}<tr><td>Candidate</td><td><span class="mono">{{ fs.benchmark.candidate_id }}</span></td></tr>{% endif %}
      {% if fs.benchmark.benchmark_fingerprint %}<tr><td>Benchmark fingerprint</td><td><span class="mono">{{ fs.benchmark.benchmark_fingerprint }}</span></td></tr>{% endif %}
      {% if fs.benchmark.config_fingerprint %}<tr><td>Benchmark config fingerprint</td><td><span class="mono">{{ fs.benchmark.config_fingerprint }}</span></td></tr>{% endif %}
      {% if fs.benchmark.dataset_fingerprint_sha256 %}<tr><td>Benchmark dataset fingerprint</td><td><span class="mono">{{ fs.benchmark.dataset_fingerprint_sha256 }}</span></td></tr>{% endif %}
      {% if fs.benchmark.method %}<tr><td>Benchmark method</td><td>{{ fs.benchmark.method }}{% if fs.benchmark.rank is not none %} · rank {{ fs.benchmark.rank|display }}{% endif %}{% if fs.benchmark.is_best %} · best under the recorded benchmark conditions{% endif %}</td></tr>{% endif %}
      {% if fs.benchmark.primary_metric %}<tr><td>Benchmark primary metric</td><td>{{ fs.benchmark.primary_metric }} · mean {{ fs.benchmark.primary_metric_mean|number }}{% if fs.benchmark.primary_metric_std is not none %} ± {{ fs.benchmark.primary_metric_std|number }}{% endif %}</td></tr>{% endif %}
      {% if fs.benchmark.mean_pairwise_jaccard is not none %}<tr><td>Selection stability (mean pairwise Jaccard)</td><td>{{ fs.benchmark.mean_pairwise_jaccard|number }}</td></tr>{% endif %}
      {% if fs.benchmark.selected_feature_count_mean is not none %}<tr><td>Mean selected features in benchmark</td><td>{{ fs.benchmark.selected_feature_count_mean|number }}</td></tr>{% endif %}
      {% if fs.benchmark.runtime_seconds is not none %}<tr><td>Benchmark candidate runtime</td><td>{{ fs.benchmark.runtime_seconds|number }} s</td></tr>{% endif %}
    </tbody>
  </table>
  {% endif %}
  {% if fs.selection_order %}
  <h3>Selection order (no importance ranking)</h3>
  <table>
    <thead><tr><th class="num">Step</th><th>Action</th><th>Feature</th></tr></thead>
    <tbody>{% for step in fs.selection_order %}<tr><td class="num">{{ step.step|display }}</td><td>{{ step.action|display }}</td><td>{{ step.feature }}</td></tr>{% endfor %}</tbody>
  </table>
  {% endif %}
  {% if fs.selected.rows %}
  <h3>Selected features ({{ fs.selected.shown|display }} of {{ fs.selected.total|display }})</h3>
  <table>
    <thead><tr><th>Transformed feature</th><th>Original source feature</th>{% if fs.ranking_available %}<th class="num">Rank</th><th class="num">Score</th>{% endif %}</tr></thead>
    <tbody>
      {% for row in fs.selected.rows %}<tr><td>{{ row.name }}</td><td>{{ row.source_feature|display }}</td>{% if fs.ranking_available %}<td class="num">{{ row.rank|display }}</td><td class="num">{{ row.score|number }}</td>{% endif %}</tr>{% endfor %}
    </tbody>
  </table>
  {% if fs.selected.recorded_truncated or fs.selected.display_truncated %}<p class="muted">Truncation is explicit: the saved record kept {{ fs.selected.recorded|display }} selected-feature details ({{ fs.selected.recorded_truncated|display }} more were truncated when recorded){% if fs.selected.display_truncated %}, and this report displays the first {{ fs.selected.shown|display }}{% endif %}. The retained-feature count above is authoritative.</p>{% endif %}
  {% endif %}
  {% if fs.excluded.rows %}
  <h3>Excluded features ({{ fs.excluded.shown|display }} of {{ fs.excluded.total|display }})</h3>
  <table>
    <thead><tr><th>Transformed feature</th><th>Original source feature</th>{% if fs.ranking_available %}<th class="num">Rank</th><th class="num">Score</th>{% endif %}<th>Recorded reason</th></tr></thead>
    <tbody>
      {% for row in fs.excluded.rows %}<tr><td>{{ row.name }}</td><td>{{ row.source_feature|display }}</td>{% if fs.ranking_available %}<td class="num">{{ row.rank|display }}</td><td class="num">{{ row.score|number }}</td>{% endif %}<td>{{ row.reason|display }}</td></tr>{% endfor %}
    </tbody>
  </table>
  {% if fs.excluded.recorded_truncated or fs.excluded.display_truncated %}<p class="muted">Truncation is explicit: the saved record kept {{ fs.excluded.recorded|display }} excluded-feature details ({{ fs.excluded.recorded_truncated|display }} more were truncated when recorded){% if fs.excluded.display_truncated %}, and this report displays the first {{ fs.excluded.shown|display }}{% endif %}.</p>{% endif %}
  {% endif %}
  {% if fs.mapping.rows %}
  <h3>Original-to-transformed feature mapping ({{ fs.mapping.shown|display }} of {{ fs.mapping.total|display }})</h3>
  {% if fs.mapping.method %}<p class="muted">Mapping method: {{ fs.mapping.method }}.</p>{% endif %}
  <table>
    <thead><tr><th>Original feature</th><th>Transformed features</th><th>Status</th></tr></thead>
    <tbody>{% for row in fs.mapping.rows %}<tr><td>{{ row.original }}</td><td>{{ row.transformed|display }}</td><td>{{ row.status|display }}</td></tr>{% endfor %}</tbody>
  </table>
  {% if fs.mapping.shown < fs.mapping.total %}<p class="muted">This report displays the first {{ fs.mapping.shown|display }} of {{ fs.mapping.total|display }} recorded mapping rows.</p>{% endif %}
  {% if fs.mapping.dropped %}<p class="muted">Dropped before selection: {{ fs.mapping.dropped|join(', ') }}.</p>{% endif %}
  {% if fs.mapping.uncertainties %}<p class="muted">Mapping uncertainties recorded: {{ fs.mapping.uncertainties|join(', ') }}.</p>{% endif %}
  {% elif fs.applied %}
  <p class="muted">Original-to-transformed mapping: unavailable in the saved record.</p>
  {% endif %}
  {% if fs.shadow %}
  <h3>Shadow proposal (not applied)</h3>
  <table class="kv"><thead><tr><th>Shadow detail</th><th>Recorded value</th></tr></thead>
    <tbody>
      <tr><td>Status</td><td>{{ fs.shadow.status|display }}{% if fs.shadow.unavailable_reason %} ({{ fs.shadow.unavailable_reason }}){% endif %}</td></tr>
      <tr><td>Applied</td><td>No — audit record only</td></tr>
      {% if fs.shadow.method %}<tr><td>Proposed method</td><td>{{ fs.shadow.method }}{% if fs.shadow.configuration %} · {{ fs.shadow.configuration }}{% endif %}</td></tr>{% endif %}
      {% if fs.shadow.decision_reason %}<tr><td>Decision reason</td><td>{{ fs.shadow.decision_reason }}</td></tr>{% endif %}
      {% if fs.shadow.policy_rule_id %}<tr><td>Policy rule</td><td>{{ fs.shadow.policy_rule_id }}</td></tr>{% endif %}
      {% if fs.shadow.policy_version %}<tr><td>Policy version</td><td>{{ fs.shadow.policy_version }}</td></tr>{% endif %}
      {% if fs.shadow.source %}<tr><td>Source</td><td>{{ fs.shadow.source }}</td></tr>{% endif %}
    </tbody>
  </table>
  {% endif %}
  {% endif %}
</section>
{% endif %}

<section class="section-block">
  {{ section_head('models', 'Cross-validation Model Comparison') }}
  {% if training.results and training.metric_names %}
    <p class="section-intro">The comparison scores below are the values recorded for the training-partition cross-validation process.</p>
    <table>
      <thead><tr><th>Model</th>{% for metric in training.metric_names %}<th class="num">{{ metric }}</th>{% endfor %}</tr></thead>
      <tbody>
        {% for result in training.results %}
          <tr{% if result.model == training.best_model_name %} class="is-best"{% endif %}><td>{{ result.model }}{% if result.model == training.best_model_name %}<span class="badge badge-best">Selected</span>{% endif %}</td>{% for metric in training.metric_names %}<td class="num">{{ result[metric]|number }}</td>{% endfor %}</tr>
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
  {% call callout('Selected model: ' ~ (training.best_model_name|display)) %}<p>Selection metric: {{ training.selection_metric|display }} · Mean CV score: <span class="mono">{{ training.cv_selection_score|number }}</span></p>{% endcall %}
</section>

<section class="section-block">
  {{ section_head('holdout', 'Independent Holdout Evaluation') }}
  {% if training.evaluation.available is sameas true %}
    <table class="kv">
      <thead><tr><th>Evaluation detail</th><th>Recorded value</th></tr></thead>
      <tbody>
        <tr><td>Method</td><td>{{ training.evaluation.method|display }}</td></tr>
        <tr><td>Holdout rows</td><td>{{ training.evaluation.test_rows|display }}</td></tr>
        <tr><td>Configured test fraction</td><td>{{ training.evaluation.test_size|fraction_percent }}</td></tr>
        <tr><td>Random state</td><td>{{ training.evaluation.random_state|display }}</td></tr>
      </tbody>
    </table>
    {% if training.evaluation.metrics %}
      <div class="kpis kpis-4">
        {% for metric, value in training.evaluation.metrics.items() %}{{ kpi(metric, value|number) }}{% endfor %}
      </div>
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
  {{ section_head('explain', 'Model Explainability') }}
  {{ report_figure('feature_importance', 'Feature importance') }}
  <p class="muted">Feature importance describes how the fitted model uses the available features. It does not establish that a feature causes the target outcome. Interpret the chart according to the importance method used by the analysis pipeline.</p>
</section>
{% endif %}

{% if training.memory_summary.available or training.failures %}
<section class="section-block">
  {{ section_head('resources', 'Execution and Resource Notes') }}
  {% if training.memory_summary.available %}
    <table class="kv">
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
    {% call callout('Failed candidates are not part of the comparison', 'bad') %}<p>The following candidate-model failures were recorded. A failed candidate is not included as a successful evaluation result.</p>{% endcall %}
    <table>
      <thead><tr><th>Model</th><th>Recorded error</th></tr></thead>
      <tbody>{% for failure in training.failures %}<tr><td><strong>{{ failure.model }}</strong></td><td>{{ failure.error }}</td></tr>{% endfor %}</tbody>
    </table>
  {% endif %}
</section>
{% endif %}

<section class="section-block">
  {{ section_head('recommendations', 'Recommendations and Limitations') }}
  {% if recommendations %}
    <ul class="rec">{% for recommendation in recommendations %}<li>{{ recommendation }}</li>{% endfor %}</ul>
  {% else %}
    <p class="empty-state">No additional recommendations could be derived from the metadata supplied for this run.</p>
  {% endif %}
  <div class="method-note">
    <strong>Interpretation note:</strong> This report is generated from recorded pipeline outputs. A missing value in the report means that the corresponding metadata was not supplied; it must not be interpreted as zero, false, or proof that an operation was or was not performed. Model metrics describe this experiment and should be validated against the intended deployment context.
  </div>
</section>
""")


CLUSTERING_REPORT_TEMPLATE = _document("Clustering Report", r"""
{{ banner(
  kicker='Clustering report',
  title='Clustering results',
  subtitle='Targetless grouping of the selected feature rows. No outcome label was used.',
  meta=[('Dataset', dataset_name, false), ('Run reference', report_reference, true), ('Generated', timestamp, false)]) }}

<div class="kpis kpis-4">
  {{ kpi('Estimator', estimator.display_name, estimator.estimator_id, tone='hero') }}
  {{ kpi('Processed rows', data.processed_rows|number, (data.source_row_scope|replace('_',' ')|title) ~ ' scope') }}
  {{ kpi('Clusters', clustering.cluster_count|number, 'Noise rows: ' ~ (clustering.noise_count|number) ~ ' (' ~ (clustering.noise_ratio|fraction_percent) ~ ')') }}
  {{ kpi('Fitted duration', (duration_seconds|number) ~ ' s', 'Representation: ' ~ preprocessing.representation) }}
</div>
{% call callout('How to read this report') %}<p>Clustering groups the selected feature rows without using an outcome label. Cluster identifiers are arbitrary labels, not ranked classes. The quality scores below are internal clustering diagnostics and are not supervised prediction scores.</p>{% endcall %}

<section class="section-block">
  {{ section_head('scope', 'Dataset and feature scope') }}
  <p>{{ data.input_rows|number }} rows were loaded; {{ data.processed_rows|number }} rows were fitted from {{ data.input_columns|number }} input columns. {{ data.missing_values|number }} missing selected-feature values were present before preprocessing. Duplicate observations were retained during preprocessing; the report does not recount them.</p>
  <p>Selected features (in training order): {% if data.selected_features %}<code>{{ data.selected_features|join(', ') }}</code>{% else %}Unavailable{% endif %}{% if data.selected_features_truncated %} <span class="muted">(first {{ data.selected_features|length }} shown)</span>{% endif %}.</p>
  <p>Source-row scope: <strong>{{ data.source_row_scope|replace('_',' ')|title }}</strong>.{% if data.source_row_scope == 'loaded_sample' %} The run processed {{ data.processed_rows|number }} loaded rows out of {{ data.source_row_count|number }} source rows; these results do not describe rows omitted during sampling.{% else %} The recorded source contained {{ data.source_row_count|number }} rows.{% endif %}</p>
  <p>No target values were used in feature preparation or fitting. The optional evaluation label, if configured, was excluded.</p>
</section>

<section class="section-block">
  {{ section_head('estimator', 'Estimator and effective parameters') }}
  <p><strong>{{ estimator.display_name }}</strong> · stable ID <code>{{ estimator.estimator_id }}</code></p>
  <table class="kv"><thead><tr><th>Parameter</th><th>Effective value</th></tr></thead><tbody>
    {% for key, value in estimator.parameters.items() %}<tr><td>{{ key }}</td><td>{{ value|display }}</td></tr>{% endfor %}
  </tbody></table>
</section>

<section class="section-block">
  {{ section_head('assignment', 'Cluster assignment summary') }}
  <p>Cluster quality evaluation scope: <strong>{{ clustering.evaluation_scope|replace('_',' ')|title }}</strong>; {{ clustering.metric_sample_rows|number }} rows were used for metric calculations.</p>
  <table><thead><tr><th>Cluster label</th><th class="num">Rows</th></tr></thead><tbody>
    {% for label, count in clustering.cluster_size_distribution.items() %}<tr><td>{% if label == '-1' %}Noise (-1){% else %}{{ label }}{% endif %}</td><td class="num">{{ count|number }}</td></tr>{% endfor %}
  </tbody></table>
  {% if clustering.distribution_truncated %}<p class="muted">The size distribution is capped at 50 labels; the complete output remains in the fitted-dataset result artifact.</p>{% endif %}
  <table class="kv"><thead><tr><th>Diagnostic</th><th>Value</th></tr></thead><tbody>
    {% for key, label in metric_labels.items() %}{% if key in clustering.metrics %}<tr><td>{{ label }}</td><td class="mono">{{ clustering.metrics[key]|number }}</td></tr>{% endif %}{% endfor %}
    {% if not clustering.metrics %}<tr><td colspan="2">No cluster-quality metric was available for this run.</td></tr>{% endif %}
  </tbody></table>
  {% if center_summary.available %}<p>Cluster centers are available: {{ center_summary.count|number }} center(s) across {{ center_summary.dimensions|number }} processed features. Center arrays remain in the fitted-dataset result artifact.</p>{% endif %}
</section>

<section class="section-block">
  {{ section_head('preprocessing', 'Preprocessing and transformation') }}
  <p>The feature-only Melyron <strong>{{ preprocessing.method }}</strong> transformed {{ data.selected_feature_count|number }} selected input features to {{ preprocessing.output_feature_count|number }} output features using a {{ preprocessing.representation }} matrix.</p>
  <table class="kv"><thead><tr><th>Setting</th><th>Effective configuration</th></tr></thead><tbody>
    {% for key, value in preprocessing.configuration.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td>{{ value|display }}</td></tr>{% endfor %}
    {% if preprocessing.feature_selection %}<tr><td>Feature selection</td><td>{{ preprocessing.feature_selection|display }}</td></tr>{% endif %}
  </tbody></table>
  {% if preprocessing.dropped_features %}<p>Dropped features (showing {{ preprocessing.dropped_features|length }} of {{ preprocessing.dropped_features_total_count|number }}{% if preprocessing.dropped_features_truncated_count %}; {{ preprocessing.dropped_features_truncated_count|number }} more recorded in run metadata{% endif %}): {% for item in preprocessing.dropped_features %}<code>{{ item.name }}</code> — {{ item.reason }}{% if not loop.last %}; {% endif %}{% endfor %}</p>{% endif %}
</section>

{{ targetless_feature_selection(feature_selection) }}
<section class="section-block">
  {{ section_head('resources', 'Duration and resources') }}
  <table class="kv"><thead><tr><th>Resource measurement</th><th>Value</th></tr></thead><tbody>
    {% for key, value in resources.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td class="mono">{{ value|number }}</td></tr>{% endfor %}
  </tbody></table>
</section>

<section class="section-block">
  {{ section_head('warnings', 'Warnings and limitations') }}
  {% if warnings %}<ul class="rec flag">{% for warning in warnings %}<li>{{ warning }}</li>{% endfor %}</ul>{% else %}<p>No warnings were recorded by preprocessing or clustering evaluation.</p>{% endif %}
  {% if limitations %}<ul class="plain">{% for limitation in limitations %}<li>{{ limitation }}</li>{% endfor %}</ul>{% endif %}
  {% call callout('Interpretation', 'warn') %}<p>Cluster labels depend on the selected features, transformations, estimator settings, and data scope. These exploratory groupings do not establish causal relationships or predictive performance.</p>{% endcall %}
  <p class="footer">Run reference {{ report_reference }} · This clustering report contains no target-based scores or supervised model comparison.</p>
</section>
""")


ANOMALY_REPORT_TEMPLATE = _document("Anomaly Detection Report", r"""
{{ banner(
  kicker='Anomaly detection report',
  title='Anomaly detection results',
  subtitle='Targetless scoring of unusual observations. Scores are not probabilities.',
  meta=[('Dataset', dataset_name, false), ('Run reference', report_reference, true), ('Generated', timestamp, false)]) }}

<div class="kpis kpis-4">
  {{ kpi('Estimator', estimator.display_name, estimator.estimator_id, tone='hero') }}
  {{ kpi('Rows analyzed', data.processed_rows|number, (data.source_row_scope|replace('_',' ')|title) ~ ' scope') }}
  {{ kpi('Anomalous observations', (anomaly.anomaly_count|number) ~ ' · ' ~ (anomaly.anomaly_percentage|number) ~ '%', (anomaly.inlier_count|number) ~ ' inliers', tone='warn') }}
  {{ kpi('Execution duration', (duration_seconds|number) ~ ' s', (preprocessing.output_feature_count|number) ~ ' transformed features') }}
</div>
{% call callout('Score interpretation') %}<p>Higher normalized anomaly scores mean more anomalous. Scores are not probabilities and are not directly comparable across estimator families or score methods. Model labels and the estimator decision threshold remain authoritative for their own fitted operation.</p>{% endcall %}

<section class="section-block">
  {{ section_head('scope', 'Dataset and feature scope') }}
  <p>{{ data.input_rows|number }} rows were loaded from {{ data.input_columns|number }} input columns; {{ data.processed_rows|number }} rows were processed. Selected features preserve their configured order: {% if data.selected_features %}<code>{{ data.selected_features|join(', ') }}</code>{% else %}unavailable{% endif %}.</p>
  <p>Source-row scope: <strong>{{ data.source_row_scope|replace('_',' ')|title }}</strong>.{% if data.source_row_scope == 'loaded_sample' %} The fitted outputs cover the loaded sample only; omitted source rows were not scored.{% endif %} The optional evaluation label, when supplied, was excluded from feature preparation and fitting.</p>
</section>

<section class="section-block">
  {{ section_head('estimator', 'Estimator configuration') }}
  <p><strong>{{ estimator.display_name }}</strong> · stable ID <code>{{ estimator.estimator_id }}</code>{% if anomaly.novelty is not none %} · LOF novelty={{ anomaly.novelty }}{% endif %}</p>
  <table class="kv"><thead><tr><th>Parameter</th><th>Effective value</th></tr></thead><tbody>
    {% for key, value in estimator.parameters.items() %}<tr><td>{{ key }}</td><td>{{ value|display }}</td></tr>{% endfor %}
  </tbody></table>
  <p>New-row operations declared by the saved manifest: {% if new_row_operations %}<code>{{ new_row_operations|join(', ') }}</code>{% else %}none{% endif %}.</p>
</section>

<section class="section-block">
  {{ section_head('scores', 'Labels, scores, and threshold') }}
  {% if anomaly.fitted_row_outputs_available %}
  <p>Model labels: {{ anomaly.inlier_count|number }} inliers (+1), {{ anomaly.anomaly_count|number }} anomalies (-1), or {{ anomaly.anomaly_percentage|number }}% anomalous.</p>
  <p>Raw score method: <code>{{ anomaly.raw_score_method|display }}</code> · raw direction: <code>{{ anomaly.raw_score_direction|display }}</code> · normalized direction: higher means more anomalous.</p>
  {% if anomaly.raw_score_summary %}<table class="kv"><thead><tr><th>Raw score summary</th><th>Value</th></tr></thead><tbody>{% for key, value in anomaly.raw_score_summary.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td class="mono">{{ value|number }}</td></tr>{% endfor %}</tbody></table>{% endif %}
  {% if anomaly.score_quantiles %}<table class="kv"><thead><tr><th>Normalized anomaly-score quantile</th><th>Value</th></tr></thead><tbody>{% for key, value in anomaly.score_quantiles.items() %}<tr><td>{{ key }}</td><td class="mono">{{ value|number }}</td></tr>{% endfor %}</tbody></table>{% endif %}
  {% else %}{% call callout('Fitted-row scores are unavailable', 'warn') %}<p>LOF novelty mode fits a reference model without scoring its training rows. Use supported new-row operations for unseen records.</p>{% endcall %}{% endif %}
  <table class="kv"><thead><tr><th>Threshold detail</th><th>Value</th></tr></thead><tbody>
    {% for key, value in threshold.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td>{{ value|display }}</td></tr>{% endfor %}
    {% if not threshold %}<tr><td colspan="2">The fitted estimator did not provide a supported threshold for this score method.</td></tr>{% endif %}
  </tbody></table>
</section>

{% if diagnostics %}
<section class="section-block">
  {{ section_head('diagnostics', 'Algorithm diagnostics') }}
  <table class="kv"><thead><tr><th>Diagnostic</th><th>Value</th></tr></thead><tbody>{% for key, value in diagnostics.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td>{{ value|display }}</td></tr>{% endfor %}</tbody></table>
</section>
{% endif %}

{% if evaluation %}
<section class="section-block">
  {{ section_head('evaluation', 'Optional external evaluation · in-sample') }}
  {% call callout('This is in-sample evaluation', 'warn') %}<p>The supplied anomaly-label mapping was applied after fitting and scoring. These values are not independent test-set performance.</p>{% endcall %}
  <p>Label column: <code>{{ evaluation.target_column }}</code> · configured value meaning anomaly: <code>{{ evaluation.anomaly_label_value|display }}</code> · evaluated rows: {{ evaluation.evaluated_rows|number }} · excluded missing labels: {{ evaluation.excluded_rows|number }}.</p>
  {% if evaluation.metrics %}<table class="kv"><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{% for key, value in evaluation.metrics.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td class="mono">{{ value|display }}</td></tr>{% endfor %}</tbody></table>{% else %}<p>No external evaluation metrics were available.</p>{% endif %}
  {% if evaluation.warnings %}<ul class="plain">{% for warning in evaluation.warnings %}<li>{{ warning }}</li>{% endfor %}</ul>{% endif %}
</section>
{% endif %}

<section class="section-block">
  {{ section_head('preprocessing', 'Preprocessing and resources') }}
  <p>Melyron feature-only preprocessing transformed {{ data.selected_feature_count|number }} selected input features to {{ preprocessing.output_feature_count|number }} output features using {{ preprocessing.representation }} representation.</p>
  <table class="kv"><thead><tr><th>Setting or resource</th><th>Recorded value</th></tr></thead><tbody>
    {% for key, value in preprocessing.configuration.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td>{{ value|display }}</td></tr>{% endfor %}
    {% for key, value in resources.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td class="mono">{{ value|number }}</td></tr>{% endfor %}
  </tbody></table>
</section>

{{ targetless_feature_selection(feature_selection) }}
{% if warnings or limitations %}
<section class="section-block">
  {{ section_head('warnings', 'Warnings and limitations') }}
  {% if warnings %}<ul class="rec flag">{% for warning in warnings %}<li>{{ warning }}</li>{% endfor %}</ul>{% endif %}
  {% if limitations %}<ul class="plain">{% for item in limitations %}<li>{{ item }}</li>{% endfor %}</ul>{% endif %}
</section>
{% endif %}
<div class="footer">Generated by Melyron from recorded run metadata. Row-level labels and scores remain in the owner-scoped result artifact.</div>
""")


DIMENSIONALITY_REDUCTION_REPORT_TEMPLATE = _document("Dimensionality Reduction Report", r"""
{{ banner(
  kicker='Dimensionality reduction report',
  title='Dimensionality reduction results',
  subtitle='Targetless projection of the prepared features into fewer components.',
  meta=[('Dataset', dataset_name, false), ('Run reference', run_id, true), ('Status', status|display, false), ('Generated', timestamp, false)]) }}

<div class="kpis kpis-4">
  {{ kpi('Estimator', estimator.display_name, estimator.estimator_id, tone='hero') }}
  {{ kpi('Fitted rows', overview.fitted_rows|number) }}
  {{ kpi('Components', overview.components|number, (overview.prepared_features|number) ~ ' prepared features') }}
  {{ kpi('Duration', (duration|number) ~ ' s', (overview.input_shape|display) ~ ' → ' ~ (overview.output_shape|display)) }}
</div>

<section class="section-block">
  {{ section_head('overview', 'Execution overview') }}
  <table class="kv"><tbody>
    <tr><th>Estimator</th><td>{{ estimator.display_name }} · <code>{{ estimator.estimator_id }}</code></td></tr>
    <tr><th>Fitted rows</th><td>{{ overview.fitted_rows|number }}</td></tr>
    <tr><th>Raw selected features</th><td>{{ overview.raw_features|number }}</td></tr>
    <tr><th>Prepared features</th><td>{{ overview.prepared_features|number }}</td></tr>
    <tr><th>Output components</th><td>{{ overview.components|number }}</td></tr>
    <tr><th>Input / output shapes</th><td>{{ overview.input_shape|display }} / {{ overview.output_shape|display }}</td></tr>
    <tr><th>Duration</th><td>{{ duration|number }} s</td></tr>
  </tbody></table>
</section>

<section class="section-block">
  {{ section_head('configuration', 'Estimator configuration') }}
  <table class="kv"><tbody>{% for key, value in estimator.parameters.items() %}<tr><th>{{ key }}</th><td>{{ value|display }}</td></tr>{% endfor %}</tbody></table>
</section>

<section class="section-block">
  {{ section_head('preprocessing', 'Preprocessing and input') }}
  <p>Selected input order: <code>{{ input_features|join(', ') }}</code>{% if input_truncated %} (truncated){% endif %}.</p>
  {% if input_schema %}<table><thead><tr><th>Input feature</th><th>Type</th></tr></thead><tbody>
  {% for name, dtype in input_schema.items() %}<tr><td>{{ name }}</td><td class="mono">{{ dtype }}</td></tr>{% endfor %}
  </tbody></table>{% endif %}
  <p>Prepared feature schema: <code>{{ prepared_features|join(', ') }}</code>{% if prepared_truncated %} (truncated){% endif %}.</p>
  <p>Source-row scope {{ overview.source_row_scope }}. Explicit non-negative scaling for NMF {{ nonnegative }}.</p>
  <table class="kv"><tbody>{% for key, value in preprocessing.items() %}<tr><th>{{ key }}</th><td>{{ value|display }}</td></tr>{% endfor %}</tbody></table>
</section>

{{ targetless_feature_selection(feature_selection) }}
<section class="section-block">
  {{ section_head('diagnostics', 'Estimator diagnostics') }}
  {% if diagnostic.centered is defined %}
  <p>{% if diagnostic.centered %}PCA centers the prepared input.{% else %}Truncated SVD does not center the input like PCA.{% endif %}
  Explained variance ratio total {{ diagnostic.ratio_total|display }}. The table and chart show up to 100 components.</p>
  {% if diagnostic.explained_variance_ratio %}
  <figure class="figure"><figcaption><span class="fig-no">Chart</span><span class="fig-title">Explained variance ratio by component</span></figcaption>
  <svg viewBox="0 0 540 150" role="img" aria-label="Explained variance ratios">
  <path class="s-axis" d="M 35 10 V 125 H 530"/>
  {% for ratio in diagnostic.explained_variance_ratio %}<rect class="s-bar" x="{{ 36 + loop.index0 * (490 / diagnostic.explained_variance_ratio|length) }}" y="{{ 125 - 110 * ratio }}" width="{{ 0.8 * 490 / diagnostic.explained_variance_ratio|length }}" height="{{ 110 * ratio }}"/>{% endfor %}
  </svg></figure>
  <table><thead><tr><th>Component</th><th class="num">Ratio</th><th class="num">Cumulative</th></tr></thead><tbody>
  {% for ratio in diagnostic.explained_variance_ratio %}<tr><td>{{ loop.index }}</td><td class="num">{{ ratio|number }}</td><td class="num">{{ diagnostic.cumulative_explained_variance[loop.index0]|number }}</td></tr>{% endfor %}
  </tbody></table>{% endif %}
  {% elif diagnostic.kernel_eigenvalues is defined %}
  <p>Kernel eigenvalues describe the centered kernel representation. Standard PCA explained variance is unavailable.</p>
  <table class="kv"><tbody>{% for value in diagnostic.kernel_eigenvalues %}<tr><th>Eigenvalue {{ loop.index }}</th><td class="mono">{{ value|number }}</td></tr>{% endfor %}</tbody></table>
  {% elif diagnostic.reconstruction_error is defined %}
  <p>NMF reconstruction error {{ diagnostic.reconstruction_error|display }}. NMF requires non-negative input. Its factors do not have PCA explained variance.</p>
  {% elif diagnostic.converged is defined %}
  <p>FastICA convergence {{ diagnostic.converged|display }} · iterations {{ diagnostic.n_iter|display }}.
  Component matrix shape {{ diagnostic.components_shape|display }} · mixing matrix shape {{ diagnostic.mixing_shape|display }}.
  ICA component signs and order can change between fits.</p>
  {% else %}<p>No estimator diagnostics were recorded.</p>{% endif %}
</section>

{% if component_preview %}
<section class="section-block">
  {{ section_head('components', component_preview.label) }}
  <p>Showing up to five components and ten prepared features of a {{ component_preview.shape|display }} matrix.</p>
  <table><thead><tr><th>Component</th>{% for name in component_preview.feature_names %}<th class="num">{{ name }}</th>{% endfor %}</tr></thead><tbody>
  {% for row in component_preview["values"] %}<tr><th>{{ loop.index }}</th>{% for value in row %}<td class="num">{{ value|number }}</td>{% endfor %}</tr>{% endfor %}
  </tbody></table>
  {% if component_preview.mixing_values %}
  <p>ICA mixing coefficients map component values to prepared features.</p>
  <table><thead><tr><th>Component</th>{% for name in component_preview.feature_names %}<th class="num">{{ name }}</th>{% endfor %}</tr></thead><tbody>
  {% for row in component_preview.mixing_values %}<tr><th>{{ loop.index }}</th>{% for value in row %}<td class="num">{{ value|number }}</td>{% endfor %}</tr>{% endfor %}
  </tbody></table>
  {% endif %}
</section>
{% endif %}

{% if plot %}
<section class="section-block">
  {{ section_head('projection', 'Fitted component projection') }}
  <figure class="figure"><figcaption><span class="fig-no">Chart</span><span class="fig-title">{{ plot.sample_count }} of {{ plot.row_count }} fitted rows, evenly spaced in fitted order</span></figcaption>
  <svg viewBox="0 0 550 270" role="img" aria-label="Bounded fitted component sample">
  <path class="s-axis" d="M 48 18 V 228 H 528"/>
  {% for point in plot.points %}<circle class="s-dot" cx="{{ point[0] }}" cy="{{ point[1] }}" r="2.5"/>{% endfor %}
  <text class="s-text" x="288" y="254" text-anchor="middle">{{ plot.x_label }}</text>
  <text class="s-text" x="13" y="123" text-anchor="middle" transform="rotate(-90 13 123)">{{ plot.y_label or 'Distribution' }}</text>
  </svg></figure>
</section>
{% endif %}

<section class="section-block">
  {{ section_head('resources', 'Resources and warnings') }}
  <table class="kv"><tbody>{% for key, value in resources.items() %}<tr><th>{{ key }}</th><td class="mono">{{ value|number }}</td></tr>{% endfor %}</tbody></table>
  {% if warnings %}<ul class="rec flag">{% for warning in warnings %}<li>{{ warning }}</li>{% endfor %}</ul>{% endif %}
</section>

<section class="section-block">
  {{ section_head('interpretation', 'Interpretation and limitations') }}
  {% call callout('Read the components with care', 'warn') %}<p>Components are transformed representations of prepared features. Reducing dimensions can lose information. Inverse transformation, when supported, reconstructs prepared-feature-space values and need not recover raw dataset values.</p><p>Kernel PCA eigenvalues, NMF factors and ICA components have different meanings from PCA explained variance. ICA component signs and order do not establish stable feature rankings.</p>{% endcall %}
</section>
""")



# Avoid embedding accidentally oversized or malformed payloads into the HTML.
MAX_FIGURE_BYTES = 12 * 1024 * 1024
MAX_FIGURE_DIMENSION = 30_000
REPORT_PAGE_WIDTH_MM = 178.0
REPORT_PAGE_HEIGHT_MM = 257.0
REPORT_FIGURE_MAX_HEIGHT_MM = 218.0
CORRELATION_FIGURE_MAX_HEIGHT_MM = 210.0
RASTER_TARGET_DPI = 165.0
CORRELATION_TARGET_DPI = 180.0



def generate_report(
    task_id: str,
    data: dict[str, Any],
    eda: dict[str, Any],
    operations: list[dict[str, Any]],
    training: dict[str, Any],
    task_type: str,
    target_column: str,
    scope_notes: dict[str, Any] | None = None,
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

    environment = _make_environment()

    outline_items = _build_outline(
        readiness=readiness,
        important_findings=important_findings,
        eda_figures=eda_figures,
        correlation_figure_names=correlation_figure_names,
        target_profile=target_profile,
        figures=figures,
        training=normalized_training,
    )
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
        scope_notes=_normalize_scope_notes(scope_notes),
        outline_items=outline_items,
        outline={item["key"]: item for item in outline_items},
        missing_share=_missing_share(normalized_data),
    )

    report_dir = Path(settings.REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)
    output_path = report_dir / f"{safe_reference}.pdf"
    # Render to a unique temporary file first. A failed regeneration must never
    # destroy a previously generated, valid report with the same task ID.
    temporary_path = report_dir / f".{safe_reference}.{uuid.uuid4().hex}.tmp.pdf"

    try:
        _render_pdf_in_worker(html, temporary_path, report_label="Automated analysis report", reference=safe_reference)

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


def _normalize_targetless_feature_selection(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Bound the unified P6 FS tracking record for targetless report templates."""
    raw = payload.get("feature_selection_tracking")
    if not isinstance(raw, dict):
        preprocessing = payload.get("preprocessing")
        if isinstance(preprocessing, dict):
            raw = preprocessing.get("feature_selection_tracking")
    if not isinstance(raw, dict) or raw.get("status") not in {
        "not_configured",
        "applied",
        "fallback_baseline",
    }:
        return None

    def entries(key: str) -> list[dict[str, Any]]:
        items = raw.get(key)
        result: list[dict[str, Any]] = []
        if isinstance(items, list):
            for item in items[:100]:
                if not isinstance(item, dict):
                    continue
                score = item.get("score")
                result.append(
                    {
                        "name": str(item.get("name") or "")[:200],
                        "original_feature": (
                            str(item["original_feature"])[:200]
                            if item.get("original_feature") is not None
                            else None
                        ),
                        "score": (
                            float(score)
                            if isinstance(score, (int, float))
                            and math.isfinite(float(score))
                            else None
                        ),
                        "reason": str(item.get("reason") or "")[:400],
                    }
                )
        return result

    mapping_raw = raw.get("original_feature_mapping")
    mapping: list[dict[str, Any]] = []
    if isinstance(mapping_raw, list):
        for item in mapping_raw[:100]:
            if isinstance(item, dict):
                mapping.append(
                    {
                        "transformed_feature": str(
                            item.get("transformed_feature") or ""
                        )[:200],
                        "original_feature": (
                            str(item["original_feature"])[:200]
                            if item.get("original_feature") is not None
                            else None
                        ),
                    }
                )
    config = raw.get("config") if isinstance(raw.get("config"), dict) else None
    fallback = raw.get("fallback") if isinstance(raw.get("fallback"), dict) else None
    excluded = (
        raw.get("excluded_session_target")
        if isinstance(raw.get("excluded_session_target"), dict)
        else None
    )
    return {
        "status": raw["status"],
        "config": (
            {
                "method": str(config.get("method") or "")[:80],
                "threshold": config.get("threshold"),
                "top_k": config.get("top_k"),
                "min_features": config.get("min_features"),
            }
            if config
            else None
        ),
        "fallback": (
            {
                "applied": bool(fallback.get("applied")),
                "policy": str(fallback.get("policy") or "")[:80],
                "reason": str(fallback.get("reason") or "")[:600],
            }
            if fallback
            else None
        ),
        "excluded_session_target": (
            {
                "column": str(excluded.get("column") or "")[:200],
                "reason": str(excluded.get("reason") or "")[:400],
            }
            if excluded
            else None
        ),
        "input_feature_count": _optional_non_negative_int(raw.get("input_feature_count")) or 0,
        "transformed_feature_count": _optional_non_negative_int(raw.get("transformed_feature_count")) or 0,
        "selected_count": _optional_non_negative_int(raw.get("selected_count")) or 0,
        "dropped_count": _optional_non_negative_int(raw.get("dropped_count")) or 0,
        "score_kind": str(raw["score_kind"])[:40] if raw.get("score_kind") else None,
        "selected": entries("selected"),
        "dropped": entries("dropped"),
        "original_feature_mapping": mapping,
        "original_feature_mapping_total_count": _optional_non_negative_int(
            raw.get("original_feature_mapping_total_count")
        )
        or len(mapping),
        "original_feature_mapping_truncated_count": _optional_non_negative_int(
            raw.get("original_feature_mapping_truncated_count")
        )
        or 0,
        "preprocessing_dropped_count": _optional_non_negative_int(
            raw.get("preprocessing_dropped_count")
        )
        or 0,
        "warnings": _normalize_text_list(raw.get("warnings"), limit=10),
    }


def generate_clustering_report(
    task_id: str,
    payload: dict[str, Any],
) -> tuple[Path | None, Path]:
    """Render a targetless clustering PDF and HTML report from bounded metadata.

    HTML is the durable fallback when the existing Playwright PDF renderer is
    unavailable. This task-specific entry point intentionally does not route
    through supervised report normalizers or metric sections.
    """
    raw = payload if isinstance(payload, dict) else {}
    raw_data = raw.get("dataset") if isinstance(raw.get("dataset"), dict) else {}
    raw_estimator = raw.get("estimator") if isinstance(raw.get("estimator"), dict) else {}
    raw_clustering = raw.get("clustering") if isinstance(raw.get("clustering"), dict) else {}
    raw_preprocessing = raw.get("preprocessing") if isinstance(raw.get("preprocessing"), dict) else {}

    source_scope = raw_data.get("source_row_scope")
    if source_scope not in {"full_source", "loaded_sample", "provided_frame"}:
        source_scope = "provided_frame"
    features = raw_data.get("selected_features")
    features = [str(item)[:200] for item in features if item is not None][:100] if isinstance(features, list) else []
    distribution = raw_clustering.get("cluster_size_distribution")
    distribution = distribution if isinstance(distribution, dict) else {}
    safe_distribution: dict[str, int] = {}
    for label, count in list(distribution.items())[:50]:
        try:
            safe_distribution[str(label)[:80]] = max(0, int(count))
        except (TypeError, ValueError, OverflowError):
            continue
    metric_labels = {
        "silhouette_score": "Silhouette score",
        "calinski_harabasz_index": "Calinski-Harabasz index",
        "davies_bouldin_index": "Davies-Bouldin index",
        "inertia": "Inertia",
    }
    raw_metrics = raw_clustering.get("metrics")
    raw_metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
    metrics = {
        key: value
        for key, value in raw_metrics.items()
        if key in metric_labels and isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    config = raw_preprocessing.get("configuration")
    config = config if isinstance(config, dict) else {}
    selection = raw_preprocessing.get("feature_selection")
    if not isinstance(selection, dict):
        selection = None
    dropped = raw_preprocessing.get("dropped_features")
    dropped = [item for item in dropped if isinstance(item, dict)][:30] if isinstance(dropped, list) else []
    raw_resources = raw.get("resources")
    raw_resources = raw_resources if isinstance(raw_resources, dict) else {}
    resources = {
        str(key)[:100]: value
        for key, value in list(raw_resources.items())[:30]
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    warnings = _normalize_text_list(raw.get("warnings"), limit=20)
    limitations = _normalize_text_list(raw.get("limitations"), limit=20)
    metrics_payload = {
        "cluster_count": _optional_non_negative_int(raw_clustering.get("cluster_count")),
        "cluster_size_distribution": safe_distribution,
        "distribution_truncated": bool(raw_clustering.get("cluster_size_distribution_truncated"))
        or len(distribution) > len(safe_distribution),
        "noise_count": _optional_non_negative_int(raw_clustering.get("noise_count")) or 0,
        "noise_ratio": raw_clustering.get("noise_ratio", 0.0),
        "evaluation_scope": str(raw_clustering.get("evaluation_scope", "all_fitted_rows"))[:80],
        "metric_sample_rows": _optional_non_negative_int(raw_clustering.get("metric_sample_rows")) or 0,
        "metrics": metrics,
    }
    try:
        noise_ratio = float(metrics_payload["noise_ratio"])
        metrics_payload["noise_ratio"] = noise_ratio if math.isfinite(noise_ratio) else 0.0
    except (TypeError, ValueError):
        metrics_payload["noise_ratio"] = 0.0
    safe_dataset_name = str(raw.get("dataset_name") or "Dataset").replace("\\", "/").split("/")[-1][:200]
    report_data = {
        "input_rows": _optional_non_negative_int(raw_data.get("input_rows")),
        "processed_rows": _optional_non_negative_int(raw_data.get("processed_rows")),
        "input_columns": _optional_non_negative_int(raw_data.get("input_columns")),
        "selected_features": features,
        "selected_features_truncated": bool(raw_data.get("selected_features_truncated")),
        "selected_feature_count": _optional_non_negative_int(raw_data.get("selected_feature_count")) or len(features),
        "missing_values": _optional_non_negative_int(raw_data.get("missing_values")),
        "duplicate_rows": _optional_non_negative_int(raw_data.get("duplicate_rows")),
        "source_row_scope": source_scope,
        "source_row_count": _optional_non_negative_int(raw_data.get("source_row_count")) or _optional_non_negative_int(raw_data.get("processed_rows")),
    }
    estimator = {
        "display_name": str(raw_estimator.get("display_name") or "Unknown estimator")[:120],
        "estimator_id": str(raw_estimator.get("estimator_id") or "unknown")[:160],
        "parameters": raw_estimator.get("parameters") if isinstance(raw_estimator.get("parameters"), dict) else {},
    }
    preprocessing = {
        "method": str(raw_preprocessing.get("method") or "Melyron feature-only preprocessing")[:120],
        "configuration": config,
        "representation": str(raw_preprocessing.get("representation") or "unknown")[:40],
        "output_feature_count": _optional_non_negative_int(raw_preprocessing.get("output_feature_count")),
        "feature_selection": selection,
        "dropped_features": dropped,
        "dropped_features_total_count": _optional_non_negative_int(
            raw_preprocessing.get("dropped_features_total_count")
        )
        or len(dropped),
        "dropped_features_truncated_count": _optional_non_negative_int(
            raw_preprocessing.get("dropped_features_truncated_count")
        )
        or 0,
    }
    centers = raw.get("center_summary") if isinstance(raw.get("center_summary"), dict) else {}
    center_summary = {
        "available": bool(centers.get("available")),
        "count": _optional_non_negative_int(centers.get("count")) or 0,
        "dimensions": _optional_non_negative_int(centers.get("dimensions")) or 0,
    }

    environment = _make_environment()
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    safe_reference = _safe_report_reference(task_id)
    html = environment.from_string(CLUSTERING_REPORT_TEMPLATE).render(
        timestamp=timestamp,
        report_reference=safe_reference,
        dataset_name=safe_dataset_name,
        data=report_data,
        estimator=estimator,
        clustering=metrics_payload,
        preprocessing=preprocessing,
        duration_seconds=raw.get("duration_seconds"),
        resources=resources,
        warnings=warnings,
        limitations=limitations,
        center_summary=center_summary,
        metric_labels=metric_labels,
        feature_selection=_normalize_targetless_feature_selection(raw),
    )

    return _write_targetless_report(safe_reference, "clustering", html)




def generate_anomaly_report(task_id: str, payload: dict[str, Any]) -> tuple[Path | None, Path]:
    """Render a bounded anomaly report using the shared Melyron report renderer."""
    raw = payload if isinstance(payload, dict) else {}
    raw_data = raw.get("dataset") if isinstance(raw.get("dataset"), dict) else {}
    raw_estimator = raw.get("estimator") if isinstance(raw.get("estimator"), dict) else {}
    raw_preprocessing = raw.get("preprocessing") if isinstance(raw.get("preprocessing"), dict) else {}
    raw_anomaly = raw.get("anomaly") if isinstance(raw.get("anomaly"), dict) else {}
    raw_threshold = raw_anomaly.get("threshold") if isinstance(raw_anomaly.get("threshold"), dict) else {}
    raw_evaluation = raw_anomaly.get("external_evaluation") if isinstance(raw_anomaly.get("external_evaluation"), dict) else None
    raw_metrics = raw_evaluation.get("metrics") if raw_evaluation and isinstance(raw_evaluation.get("metrics"), dict) else {}
    metrics = {
        str(key)[:80]: _safe_detail_value(value)
        for key, value in list(raw_metrics.items())[:20]
        if isinstance(key, str)
    }
    evaluation = None
    if raw_evaluation and raw_evaluation.get("status") == "completed":
        evaluation = {
            "target_column": _optional_text(raw_anomaly.get("evaluation_target_column")),
            "anomaly_label_value": _safe_detail_value(raw_anomaly.get("evaluation_anomaly_label_value")),
            "evaluated_rows": _optional_non_negative_int(raw_evaluation.get("evaluated_rows")),
            "excluded_rows": _optional_non_negative_int(raw_evaluation.get("excluded_rows")),
            "metrics": metrics,
            "warnings": _normalize_text_list(raw_evaluation.get("warnings"), limit=10),
        }
    raw_parameters = raw_estimator.get("parameters") if isinstance(raw_estimator.get("parameters"), dict) else {}
    parameters = {str(key)[:80]: _safe_detail_value(value) for key, value in list(raw_parameters.items())[:30] if isinstance(key, str)}
    features = raw_data.get("selected_features")
    features = [str(item)[:200] for item in features if item is not None][:100] if isinstance(features, list) else []
    source_scope = raw_data.get("source_row_scope")
    if source_scope not in {"full_source", "loaded_sample", "provided_frame"}:
        source_scope = "provided_frame"
    raw_preprocess_config = raw_preprocessing.get("configuration")
    preprocessing_config = {str(key)[:80]: _safe_detail_value(value) for key, value in list(raw_preprocess_config.items())[:50] if isinstance(key, str)} if isinstance(raw_preprocess_config, dict) else {}
    raw_resources = raw.get("resources") if isinstance(raw.get("resources"), dict) else {}
    resources = {
        str(key)[:100]: value for key, value in list(raw_resources.items())[:40]
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    raw_quantiles = raw_anomaly.get("score_quantiles")
    quantiles = {
        str(key)[:40]: float(value) for key, value in list(raw_quantiles.items())[:20]
        if isinstance(key, str) and isinstance(value, (int, float)) and math.isfinite(float(value))
    } if isinstance(raw_quantiles, dict) else {}
    raw_score_summary = raw_anomaly.get("raw_score_summary")
    score_summary = {
        str(key)[:40]: float(value) for key, value in list(raw_score_summary.items())[:10]
        if isinstance(key, str) and isinstance(value, (int, float)) and math.isfinite(float(value))
    } if isinstance(raw_score_summary, dict) else {}
    raw_diagnostics = raw_anomaly.get("diagnostics")
    diagnostics = {str(key)[:80]: _safe_detail_value(value) for key, value in list(raw_diagnostics.items())[:30] if isinstance(key, str)} if isinstance(raw_diagnostics, dict) else {}
    try:
        anomaly_percentage = float(raw_anomaly.get("anomaly_percentage"))
        if not math.isfinite(anomaly_percentage):
            anomaly_percentage = None
    except (TypeError, ValueError):
        anomaly_percentage = None
    anomaly = {
        "anomaly_count": _optional_non_negative_int(raw_anomaly.get("detected_anomaly_count")),
        "inlier_count": _optional_non_negative_int(raw_anomaly.get("inlier_count")),
        "anomaly_percentage": anomaly_percentage,
        "raw_score_method": _optional_text(raw_anomaly.get("raw_score_method")),
        "raw_score_direction": _optional_text(raw_anomaly.get("raw_score_direction")),
        "fitted_row_outputs_available": bool(raw_anomaly.get("fitted_row_outputs_available")),
        "raw_score_summary": score_summary,
        "score_quantiles": quantiles,
        "threshold": {str(key)[:80]: _safe_detail_value(value) for key, value in list(raw_threshold.items())[:30] if isinstance(key, str)},
        "novelty": raw_anomaly.get("novelty") if type(raw_anomaly.get("novelty")) is bool else None,
        "diagnostics": diagnostics,
        "external_evaluation": raw_evaluation,
        "evaluation_target_column": _optional_text(raw_anomaly.get("evaluation_target_column")),
        "evaluation_anomaly_label_value": _safe_detail_value(raw_anomaly.get("evaluation_anomaly_label_value")),
    }
    raw_ops = raw.get("new_row_operations")
    new_row_operations = [str(value)[:80] for value in raw_ops[:10] if isinstance(value, str)] if isinstance(raw_ops, list) else []
    preprocessing = {
        "method": str(raw_preprocessing.get("method") or "Melyron IntelligentPreprocessor")[:120],
        "configuration": preprocessing_config,
        "representation": str(raw_preprocessing.get("representation") or "unknown")[:40],
        "output_feature_count": _optional_non_negative_int(raw_preprocessing.get("output_feature_count")),
    }
    dataset = {
        "input_rows": _optional_non_negative_int(raw_data.get("input_rows")),
        "processed_rows": _optional_non_negative_int(raw_data.get("processed_rows")),
        "input_columns": _optional_non_negative_int(raw_data.get("input_columns")),
        "selected_features": features,
        "selected_feature_count": _optional_non_negative_int(raw_data.get("selected_feature_count")) or len(features),
        "source_row_scope": source_scope,
    }
    estimator = {
        "display_name": str(raw_estimator.get("display_name") or "Unknown estimator")[:120],
        "estimator_id": str(raw_estimator.get("estimator_id") or "unknown")[:160],
        "parameters": parameters,
    }
    environment = _make_environment()
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    safe_reference = _safe_report_reference(task_id)
    html = environment.from_string(ANOMALY_REPORT_TEMPLATE).render(
        timestamp=timestamp,
        report_reference=safe_reference,
        dataset_name=str(raw.get("dataset_name") or "Dataset").replace("\\", "/").split("/")[-1][:200],
        data=dataset,
        estimator=estimator,
        preprocessing=preprocessing,
        anomaly=anomaly,
        threshold=anomaly["threshold"],
        evaluation=evaluation,
        diagnostics=diagnostics,
        new_row_operations=new_row_operations,
        duration_seconds=raw.get("duration_seconds"),
        resources=resources,
        warnings=_normalize_text_list(raw.get("warnings"), limit=20),
        limitations=_normalize_text_list(raw.get("limitations"), limit=20),
        feature_selection=_normalize_targetless_feature_selection(raw),
    )
    return _write_targetless_report(safe_reference, "anomaly", html)




def generate_dimensionality_reduction_report(task_id: str, payload: dict[str, Any]) -> tuple[Path | None, Path]:
    """Render a DR report through the shared HTML and PDF report service."""
    environment = _make_environment()
    reference = _safe_report_reference(task_id)
    overview = {key: None for key in (
        "fitted_rows", "raw_features", "prepared_features", "components",
        "input_shape", "output_shape", "source_row_scope",
    )}
    overview.update(payload.get("overview", {}))
    html = environment.from_string(DIMENSIONALITY_REDUCTION_REPORT_TEMPLATE).render(
        timestamp=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        dataset_name=str(payload.get("dataset_name") or "Dataset").replace("\\", "/").split("/")[-1][:200],
        run_id=reference, status=payload.get("status", "succeeded"),
        overview=overview, estimator=payload.get("estimator", {}),
        input_features=payload.get("input_features", [])[:100], input_truncated=payload.get("input_truncated", False),
        input_schema=dict(list(payload.get("input_schema", {}).items())[:100]),
        prepared_features=payload.get("prepared_features", [])[:100], prepared_truncated=payload.get("prepared_truncated", False),
        preprocessing=dict(list(payload.get("preprocessing", {}).items())[:40]),
        nonnegative=payload.get("nonnegative", False), diagnostic=payload.get("diagnostic", {}),
        component_preview=payload.get("component_preview"),
        plot=payload.get("plot"), duration=payload.get("duration_seconds"),
        resources=dict(list(payload.get("resources", {}).items())[:40]),
        warnings=_normalize_text_list(payload.get("warnings"), limit=20),
        feature_selection=_normalize_targetless_feature_selection(payload),
    )
    return _write_targetless_report(reference, "dimensionality_reduction", html)


def _write_targetless_report(reference: str, kind: str, html: str) -> tuple[Path | None, Path]:
    """Publish a targetless report using the existing HTML/PDF rendering lifecycle."""
    report_dir = Path(settings.REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)
    html_path = report_dir / f"{reference}.{kind}.html"
    pdf_path = report_dir / f"{reference}.{kind}.pdf"
    temporary_html = report_dir / f".{reference}.{uuid.uuid4().hex}.tmp.html"
    temporary_pdf = report_dir / f".{reference}.{uuid.uuid4().hex}.tmp.pdf"
    try:
        temporary_html.write_text(html, encoding="utf-8")
        os.replace(temporary_html, html_path)
    finally:
        temporary_html.unlink(missing_ok=True)
    rendered_pdf = None
    try:
        _render_pdf_in_worker(
            html,
            temporary_pdf,
            report_label=_TARGETLESS_REPORT_LABELS.get(kind, "Analysis report"),
            reference=reference,
        )
        if not temporary_pdf.is_file() or temporary_pdf.stat().st_size < 5:
            raise PdfRenderError("PDF renderer produced no valid output.")
        with temporary_pdf.open("rb") as pdf_file:
            if pdf_file.read(5) != b"%PDF-":
                raise PdfRenderError("PDF renderer produced an invalid PDF signature.")
        os.replace(temporary_pdf, pdf_path)
        rendered_pdf = pdf_path
    except PdfRenderError:
        logger.warning("PDF rendering failed for %s report %s; HTML remains available", kind, reference, exc_info=True)
        try:
            temporary_pdf.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove an incomplete temporary report: %s", temporary_pdf)
    return rendered_pdf, html_path


_TARGETLESS_REPORT_LABELS = {
    "clustering": "Clustering report",
    "anomaly": "Anomaly detection report",
    "dimensionality_reduction": "Dimensionality reduction report",
    "composition": "Composite DR + clustering report",
    "image_classification": "Image classification report",
}


IMAGE_REPORT_TEMPLATE = _document("Image Classification Report", r"""
{{ banner(
  kicker='Image classification report',
  title='Image classification results',
  subtitle='Recorded training configuration, held-out evaluation, and model provenance. Only facts saved with the run are reported.',
  meta=[('Dataset', dataset_name, false), ('Run reference', report_reference, true), ('Generated', timestamp, false)]) }}

<div class="kpis kpis-4">
  {{ kpi('Architecture', model.architecture, 'Version ' ~ (model.version|number) ~ ' · ' ~ model.lifecycle_status, tone='hero') }}
  {{ kpi('Accuracy', evaluation.accuracy|fraction_percent, 'Evaluated on ' ~ evaluation.evaluated_on ~ ' split (' ~ (evaluation.sample_count|number) ~ ' images)') }}
  {{ kpi('Macro F1', evaluation.macro_f1|number, 'Weighted F1 ' ~ (evaluation.weighted_f1|number)) }}
  {{ kpi('Dataset images', dataset.total_images|number, (dataset.class_count|number) ~ ' classes · imbalance ' ~ (dataset.imbalance_ratio|number)) }}
</div>
{% call callout('How to read this report') %}<p>Metrics describe the recorded held-out split only. The checkpoint is a PyTorch <code>state_dict</code> identified by SHA-256; preprocessing at inference is the recorded eval transform, so Playground predictions use exactly the pipeline evaluated here.</p>{% endcall %}

<section class="section-block">
  {{ section_head('dataset', 'Image dataset') }}
  <p>{{ dataset.total_images|number }} images across {{ dataset.class_count|number }} classes. Duplicate groups recorded: {{ dataset.duplicate_group_count|number }} (cross-class: {{ dataset.cross_class_duplicate_count|number }}); exact duplicates were grouped into a single split so they cannot leak across train/validation/test.</p>
  <table><thead><tr><th>Class</th><th class="num">Images</th></tr></thead><tbody>
    {% for entry in dataset.classes %}<tr><td>{{ entry.name }}</td><td class="num">{{ entry.count|number }}</td></tr>{% endfor %}
  </tbody></table>
  {% if dataset.classes_truncated %}<p class="muted">Class list truncated for display; the complete recorded list is in the model registry detail.</p>{% endif %}
  <p>Dataset fingerprint (SHA-256): <code>{{ dataset.dataset_fingerprint }}</code></p>
</section>

<section class="section-block">
  {{ section_head('configuration', 'Recorded training configuration') }}
  <table class="kv"><thead><tr><th>Setting</th><th>Recorded value</th></tr></thead><tbody>
    {% for key, value in config.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td>{{ value|display }}</td></tr>{% endfor %}
  </tbody></table>
</section>

<section class="section-block">
  {{ section_head('evaluation', 'Held-out evaluation') }}
  {% if evaluation.available %}
  <table class="kv"><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>
    <tr><td>Accuracy</td><td class="mono">{{ evaluation.accuracy|number }}</td></tr>
    <tr><td>Macro precision / recall / F1</td><td class="mono">{{ evaluation.macro_precision|number }} / {{ evaluation.macro_recall|number }} / {{ evaluation.macro_f1|number }}</td></tr>
    <tr><td>Weighted precision / recall / F1</td><td class="mono">{{ evaluation.weighted_precision|number }} / {{ evaluation.weighted_recall|number }} / {{ evaluation.weighted_f1|number }}</td></tr>
    <tr><td>Log loss</td><td class="mono">{{ evaluation.loss|number }}</td></tr>
    <tr><td>ROC AUC</td><td class="mono">{{ evaluation.roc_auc|number }}</td></tr>
    <tr><td>PR AUC (average precision)</td><td class="mono">{{ evaluation.pr_auc|number }}</td></tr>
  </tbody></table>
  <table><thead><tr><th>Class</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Support</th></tr></thead><tbody>
    {% for entry in evaluation.per_class %}<tr><td>{{ entry.name }}</td><td class="num">{{ entry.precision|number }}</td><td class="num">{{ entry.recall|number }}</td><td class="num">{{ entry.f1|number }}</td><td class="num">{{ entry.support|number }}</td></tr>{% endfor %}
  </tbody></table>
  {% if evaluation.confusion_matrix %}
  <p>Confusion matrix (rows = true class, columns = predicted class, recorded class order):</p>
  <table><thead><tr><th></th>{% for name in evaluation.class_names %}<th class="num">{{ name }}</th>{% endfor %}</tr></thead><tbody>
    {% for row in evaluation.confusion_matrix %}<tr><td>{{ evaluation.class_names[loop.index0] }}</td>{% for value in row %}<td class="num">{{ value|number }}</td>{% endfor %}</tr>{% endfor %}
  </tbody></table>
  {% elif evaluation.confusion_truncated %}<p class="muted">Confusion matrix omitted for display (too many classes); it remains in the evaluation artifact.</p>{% endif %}
  {% else %}
  <p>No held-out evaluation was recorded for this run (training completed without an evaluation split or evaluation failed); no metric is invented here.</p>
  {% endif %}
</section>

<section class="section-block">
  {{ section_head('training', 'Training history') }}
  {% if history %}
  <table><thead><tr><th class="num">Epoch</th><th class="num">Train loss</th><th class="num">Train accuracy</th><th class="num">Val loss</th><th class="num">Val accuracy</th><th>Best</th></tr></thead><tbody>
    {% for record in history %}<tr><td class="num">{{ record.epoch|number }}</td><td class="num">{{ record.train_loss|number }}</td><td class="num">{{ record.train_accuracy|number }}</td><td class="num">{{ record.val_loss|number }}</td><td class="num">{{ record.val_accuracy|number }}</td><td>{% if record.is_best %}yes{% endif %}</td></tr>{% endfor %}
  </tbody></table>
  {% else %}<p>No per-epoch history was recorded.</p>{% endif %}
</section>

<section class="section-block">
  {{ section_head('provenance', 'Model provenance and limitations') }}
  <table class="kv"><thead><tr><th>Fact</th><th>Recorded value</th></tr></thead><tbody>
    {% for key, value in provenance.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td>{{ value|display }}</td></tr>{% endfor %}
  </tbody></table>
  {% if warnings %}<ul class="rec flag">{% for warning in warnings %}<li>{{ warning }}</li>{% endfor %}</ul>{% endif %}
  <p class="footer">Run reference {{ report_reference }} · Reproduce this run from its recorded configuration with the portable notebook export; the dataset itself is never embedded in reports or notebooks.</p>
</section>
""")


def _bounded_flat_config(raw: Any, *, limit: int = 40) -> dict[str, Any]:
    """Flatten one level of a recorded config dict into display scalars."""
    result: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return result
    for key, value in list(raw.items())[:limit]:
        key_text = str(key)[:80]
        if isinstance(value, dict):
            for sub_key, sub_value in list(value.items())[:20]:
                if isinstance(sub_value, (str, int, float, bool)) or sub_value is None:
                    result[f"{key_text}.{str(sub_key)[:60]}"] = (
                        str(sub_value)[:200]
                        if isinstance(sub_value, str)
                        else sub_value
                    )
        elif isinstance(value, (list, tuple)):
            result[key_text] = ", ".join(str(item)[:80] for item in value[:20])
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[key_text] = str(value)[:300] if isinstance(value, str) else value
    return result


def generate_image_report(
    task_id: str, payload: dict[str, Any]
) -> tuple[Path | None, Path]:
    """Render an image classification report from recorded run facts.

    HTML is the durable fallback when the Playwright PDF renderer is
    unavailable, exactly like the targetless reports.  The payload is
    built by the image report service from records saved with the run;
    this renderer additionally bounds every collection it displays.
    """
    raw = payload if isinstance(payload, dict) else {}
    raw_dataset = raw.get("dataset") if isinstance(raw.get("dataset"), dict) else {}
    raw_model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    raw_evaluation = (
        raw.get("evaluation") if isinstance(raw.get("evaluation"), dict) else {}
    )
    classes = []
    raw_classes = raw_dataset.get("classes")
    if isinstance(raw_classes, list):
        for entry in raw_classes[:100]:
            if isinstance(entry, dict) and entry.get("name") is not None:
                classes.append(
                    {
                        "name": str(entry["name"])[:200],
                        "count": _optional_non_negative_int(entry.get("count")) or 0,
                    }
                )
    per_class = []
    raw_per_class = raw_evaluation.get("per_class")
    if isinstance(raw_per_class, dict):
        for name, metrics in list(raw_per_class.items())[:100]:
            if isinstance(metrics, dict):
                per_class.append(
                    {
                        "name": str(name)[:200],
                        "precision": metrics.get("precision"),
                        "recall": metrics.get("recall"),
                        "f1": metrics.get("f1"),
                        "support": _optional_non_negative_int(
                            metrics.get("support")
                        )
                        or 0,
                    }
                )
    class_names = [
        str(name)[:200]
        for name in (raw_evaluation.get("class_names") or [])[:100]
    ]
    confusion = raw_evaluation.get("confusion_matrix")
    confusion_truncated = False
    if (
        isinstance(confusion, list)
        and confusion
        and len(class_names) <= 30
        and len(confusion) == len(class_names)
        and all(
            isinstance(row, list) and len(row) == len(class_names)
            for row in confusion
        )
    ):
        confusion_matrix = [
            [_optional_non_negative_int(value) or 0 for value in row]
            for row in confusion
        ]
    else:
        confusion_matrix = []
        confusion_truncated = bool(confusion)
    history = []
    raw_history = raw.get("history")
    if isinstance(raw_history, list):
        for record in raw_history[:200]:
            if isinstance(record, dict):
                history.append(
                    {
                        key: record.get(key)
                        for key in (
                            "epoch",
                            "train_loss",
                            "train_accuracy",
                            "val_loss",
                            "val_accuracy",
                            "is_best",
                        )
                    }
                )
    evaluation = {
        "available": bool(raw_evaluation),
        "evaluated_on": str(raw_evaluation.get("evaluated_on") or "test")[:20],
        "accuracy": raw_evaluation.get("accuracy"),
        "macro_precision": raw_evaluation.get("macro_precision"),
        "macro_recall": raw_evaluation.get("macro_recall"),
        "macro_f1": raw_evaluation.get("macro_f1"),
        "weighted_precision": raw_evaluation.get("weighted_precision"),
        "weighted_recall": raw_evaluation.get("weighted_recall"),
        "weighted_f1": raw_evaluation.get("weighted_f1"),
        "loss": raw_evaluation.get("loss"),
        "roc_auc": raw_evaluation.get("roc_auc"),
        "pr_auc": raw_evaluation.get("pr_auc"),
        "sample_count": _optional_non_negative_int(
            raw_evaluation.get("sample_count")
        )
        or 0,
        "per_class": per_class,
        "class_names": class_names,
        "confusion_matrix": confusion_matrix,
        "confusion_truncated": confusion_truncated,
    }
    environment = _make_environment()
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    safe_reference = _safe_report_reference(task_id)
    html = environment.from_string(IMAGE_REPORT_TEMPLATE).render(
        timestamp=timestamp,
        report_reference=safe_reference,
        dataset_name=str(raw.get("dataset_name") or "Dataset")
        .replace("\\", "/")
        .split("/")[-1][:200],
        dataset={
            "total_images": _optional_non_negative_int(
                raw_dataset.get("total_images")
            ),
            "class_count": _optional_non_negative_int(
                raw_dataset.get("class_count")
            )
            or len(classes),
            "classes": classes,
            "classes_truncated": bool(
                isinstance(raw_classes, list) and len(raw_classes) > len(classes)
            ),
            "imbalance_ratio": raw_dataset.get("imbalance_ratio"),
            "duplicate_group_count": _optional_non_negative_int(
                raw_dataset.get("duplicate_group_count")
            )
            or 0,
            "cross_class_duplicate_count": _optional_non_negative_int(
                raw_dataset.get("cross_class_duplicate_count")
            )
            or 0,
            "dataset_fingerprint": str(
                raw_dataset.get("dataset_fingerprint") or "N/A"
            )[:64],
        },
        model={
            "architecture": str(raw_model.get("architecture") or "unknown")[:80],
            "version": _optional_non_negative_int(raw_model.get("version")),
            "lifecycle_status": str(
                raw_model.get("lifecycle_status") or "candidate"
            )[:40],
        },
        config=_bounded_flat_config(raw.get("config")),
        evaluation=evaluation,
        history=history,
        provenance=_bounded_flat_config(raw.get("provenance")),
        warnings=_normalize_text_list(raw.get("warnings"), limit=20),
    )
    return _write_targetless_report(
        safe_reference, "image_classification", html
    )


COMPOSITION_REPORT_TEMPLATE = _document("Composite Report", r"""
{{ banner(
  kicker='Composite report',
  title='Dimensionality reduction + clustering',
  subtitle='Shared targetless preparation, then a fitted projection clustered in component space. No outcome label was used.',
  meta=[('Dataset', dataset_name, false), ('Run reference', report_reference, true), ('Generated', timestamp, false)]) }}

<div class="kpis kpis-4">
  {{ kpi('Processed rows', data.processed_rows|number, (data.source_row_scope|replace('_',' ')|title) ~ ' scope') }}
  {{ kpi('Prepared features', data.prepared_feature_count|number, (data.input_feature_count|number) ~ ' input features') }}
  {{ kpi('Components', data.component_count|number, dr.estimator_id) }}
  {{ kpi('Clusters', clustering.cluster_count|number, 'Noise rows: ' ~ (clustering.noise_count|number)) }}
</div>
{% call callout('How to read this report') %}<p>Both stages share one fitted preprocessing (and optional label-free feature selection) pipeline. Clustering was fitted on dimensionality-reduction components, so cluster quality describes component space, not the original feature space.</p>{% endcall %}

<section class="section-block">
  {{ section_head('scope', 'Dataset and feature scope') }}
  <p>Selected features (in fit order): {% if data.selected_features %}<code>{{ data.selected_features|join(', ') }}</code>{% else %}Unavailable{% endif %}{% if data.selected_features_truncated %} <span class="muted">(first {{ data.selected_features|length }} shown of {{ data.input_feature_count|number }})</span>{% endif %}.</p>
  <p>Source-row scope: <strong>{{ data.source_row_scope|replace('_',' ')|title }}</strong>. No target values were used in preparation, feature selection, projection, or clustering.</p>
</section>

{{ targetless_feature_selection(feature_selection) }}

<section class="section-block">
  {{ section_head('stages', 'Stages and effective parameters') }}
  <p><strong>1 · Dimensionality reduction</strong> · <code>{{ dr.estimator_id }}</code> → {{ data.component_count|number }} component(s): <code>{{ data.component_names|join(', ') }}</code></p>
  <table class="kv"><thead><tr><th>Parameter</th><th>Effective value</th></tr></thead><tbody>
    {% for key, value in dr.parameters.items() %}<tr><td>{{ key }}</td><td>{{ value|display }}</td></tr>{% endfor %}
  </tbody></table>
  <p><strong>2 · Clustering</strong> · <code>{{ clustering_estimator.estimator_id }}</code></p>
  <table class="kv"><thead><tr><th>Parameter</th><th>Effective value</th></tr></thead><tbody>
    {% for key, value in clustering_estimator.parameters.items() %}<tr><td>{{ key }}</td><td>{{ value|display }}</td></tr>{% endfor %}
  </tbody></table>
</section>

<section class="section-block">
  {{ section_head('assignment', 'Cluster assignment summary') }}
  <table><thead><tr><th>Cluster label</th><th class="num">Rows</th></tr></thead><tbody>
    {% for label, count in clustering.cluster_size_distribution.items() %}<tr><td>{% if label == '-1' %}Noise (-1){% else %}{{ label }}{% endif %}</td><td class="num">{{ count|number }}</td></tr>{% endfor %}
  </tbody></table>
  {% if clustering.metrics %}<table class="kv"><thead><tr><th>Diagnostic (component space)</th><th>Value</th></tr></thead><tbody>
    {% for key, value in clustering.metrics.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td class="mono">{{ value|number }}</td></tr>{% endfor %}
  </tbody></table>{% endif %}
</section>

<section class="section-block">
  {{ section_head('warnings', 'Warnings and limitations') }}
  {% if warnings %}<ul class="rec flag">{% for warning in warnings %}<li>{{ warning }}</li>{% endfor %}</ul>{% else %}<p>No warnings were recorded.</p>{% endif %}
  <p class="footer">Run reference {{ report_reference }} · Composite results depend on the shared preparation, projection, and clustering settings recorded above.</p>
</section>
""")


def generate_composition_report(
    task_id: str, payload: dict[str, Any]
) -> tuple[Path | None, Path]:
    """Render the composite (DR + clustering) report from bounded metadata."""
    raw = payload if isinstance(payload, dict) else {}
    raw_data = raw.get("dataset") if isinstance(raw.get("dataset"), dict) else {}
    raw_dr = raw.get("dimensionality_reduction") if isinstance(raw.get("dimensionality_reduction"), dict) else {}
    raw_cluster = raw.get("clustering") if isinstance(raw.get("clustering"), dict) else {}
    raw_cluster_estimator = (
        raw.get("clustering_estimator")
        if isinstance(raw.get("clustering_estimator"), dict)
        else {}
    )
    features = raw_data.get("selected_features")
    features = (
        [str(item)[:200] for item in features if item is not None][:100]
        if isinstance(features, list)
        else []
    )
    distribution = raw_cluster.get("cluster_size_distribution")
    safe_distribution: dict[str, int] = {}
    if isinstance(distribution, dict):
        for label, count in list(distribution.items())[:50]:
            try:
                safe_distribution[str(label)[:80]] = max(0, int(count))
            except (TypeError, ValueError, OverflowError):
                continue
    raw_metrics = raw_cluster.get("metrics")
    metrics = {
        str(key)[:80]: float(value)
        for key, value in (raw_metrics.items() if isinstance(raw_metrics, dict) else [])
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }
    source_scope = raw_data.get("source_row_scope")
    if source_scope not in {"full_source", "loaded_sample", "provided_frame"}:
        source_scope = "provided_frame"
    environment = _make_environment()
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    safe_reference = _safe_report_reference(task_id)
    html = environment.from_string(COMPOSITION_REPORT_TEMPLATE).render(
        timestamp=timestamp,
        report_reference=safe_reference,
        dataset_name=str(raw.get("dataset_name") or "Dataset").replace("\\", "/").split("/")[-1][:200],
        data={
            "processed_rows": _optional_non_negative_int(raw_data.get("processed_rows")),
            "source_row_scope": source_scope,
            "selected_features": features,
            "selected_features_truncated": bool(raw_data.get("selected_features_truncated")),
            "input_feature_count": _optional_non_negative_int(raw_data.get("input_feature_count")) or len(features),
            "prepared_feature_count": _optional_non_negative_int(raw_data.get("prepared_feature_count")),
            "component_count": _optional_non_negative_int(raw_data.get("component_count")),
            "component_names": [
                str(item)[:80]
                for item in (raw_data.get("component_names") or [])[:50]
            ],
        },
        dr={
            "estimator_id": str(raw_dr.get("estimator_id") or "unknown")[:160],
            "parameters": raw_dr.get("parameters") if isinstance(raw_dr.get("parameters"), dict) else {},
        },
        clustering_estimator={
            "estimator_id": str(raw_cluster_estimator.get("estimator_id") or "unknown")[:160],
            "parameters": raw_cluster_estimator.get("parameters") if isinstance(raw_cluster_estimator.get("parameters"), dict) else {},
        },
        clustering={
            "cluster_count": _optional_non_negative_int(raw_cluster.get("cluster_count")),
            "noise_count": _optional_non_negative_int(raw_cluster.get("noise_count")) or 0,
            "cluster_size_distribution": safe_distribution,
            "metrics": metrics,
        },
        feature_selection=_normalize_targetless_feature_selection(raw),
        warnings=_normalize_text_list(raw.get("warnings"), limit=20),
    )
    return _write_targetless_report(safe_reference, "composition", html)


def _pdf_header_footer(report_label: str, reference: str) -> tuple[str, str]:
    """Header and footer templates for Chromium's PDF printer.

    These run in an isolated context: inline styles only, system fonts, and the
    logo as a data URI. Text is escaped because the reference comes from a task id.
    """
    logo = base64.b64encode(_LOGO_MARK_SVG.encode("utf-8")).decode("ascii")
    label = _escape_html(str(report_label or "").upper())
    ref = _escape_html(str(reference or ""))
    base = (
        "width:100%;padding:0 16mm;display:flex;align-items:center;gap:6px;"
        "font-family:Arial,sans-serif;font-size:7.5px;color:#5E5A4E;"
    )
    header = (
        f'<div style="{base}">'
        f'<img src="data:image/svg+xml;base64,{logo}" style="width:11px;height:11px;">'
        '<span style="font-weight:700;letter-spacing:1.6px;color:#14130F;">MELYRON</span>'
        f'<span style="letter-spacing:1px;">· {label}</span>'
        f'<span style="margin-left:auto;font-family:\'Courier New\',monospace;">{ref}</span></div>'
    )
    footer = (
        f'<div style="{base}justify-content:space-between;">'
        '<span>Generated by Melyron AutoML</span>'
        '<span style="font-weight:700;color:#14130F;">Page <span class="pageNumber"></span>'
        ' / <span class="totalPages"></span></span></div>'
    )
    return header, footer


# BE-22: bounded concurrent Chromium renders per process. The
# semaphore is held for the whole render (including a timed-out
# render whose thread/Chromium may still be unwinding), so a hung
# renderer consumes a slot instead of accumulating unboundedly.
_pdf_render_semaphore = threading.BoundedSemaphore(
    max(1, int(settings.PDF_MAX_CONCURRENT_RENDERS))
)


async def _render_pdf_async(
    html: str,
    output_path: Path,
    report_label: str = "Automated analysis report",
    reference: str = "",
) -> None:
    if len(html.encode("utf-8")) > settings.PDF_MAX_HTML_MB * 1024 * 1024:
        raise PdfRenderError("Report HTML exceeds the PDF size limit.")
    timeout_ms = settings.PDF_RENDER_TIMEOUT_MS
    header_template, footer_template = _pdf_header_footer(report_label, reference)
    try:
        # BE-22: one task-specific deadline for launch+render+close,
        # not a fresh timeout per Playwright call.
        await asyncio.wait_for(
            _render_pdf_inner(
                html, output_path, header_template, footer_template,
                timeout_ms,
            ),
            timeout=timeout_ms / 1000 + 15,
        )
    except TimeoutError as exc:
        raise PdfRenderError("PDF rendering timed out.") from exc


def _pdf_launch_attempts(
    platform_name: str | None = None, desktop: bool | None = None
) -> list[dict[str, Any]]:
    """Playwright launch kwargs to try, in order.

    The bundled Chromium is used except on Windows desktop, where
    the installed Microsoft Edge (channel="msedge") is the only
    attempt: the desktop installer does not bundle a Playwright
    Chromium download, but Edge ships with Windows and renders the
    same self-contained report HTML. Web/worker images keep the
    single bundled-Chromium attempt they were built with.
    """
    is_windows = (platform_name or sys.platform).startswith("win")
    is_desktop = is_desktop_local(settings) if desktop is None else desktop
    if is_windows and is_desktop:
        # Edge only, never Edge-then-bundled: the bundled attempt
        # cannot succeed in the installer, and _launch_pdf_browser
        # caps every non-final attempt at 15s, which would starve a
        # cold Edge first launch (Defender scan, profile creation)
        # of the render budget it is entitled to.
        return [{"channel": "msedge"}]
    return [{}]


async def _launch_pdf_browser(playwright, timeout_ms: int):
    """Launch with _pdf_launch_attempts; only launch failures fall back.

    A render failure after a successful launch is not retried on
    another browser (it would fail identically and could leave a
    partial PDF). The first attempt gets a bounded slice of the
    deadline when a fallback exists, so a missing bundled Chromium
    cannot consume the whole render budget before Edge is tried.
    """
    from playwright.async_api import Error as PlaywrightError

    attempts = _pdf_launch_attempts()
    last_error: Exception | None = None
    for index, extra in enumerate(attempts):
        launch_timeout = (
            min(timeout_ms, 15_000) if index < len(attempts) - 1 else timeout_ms
        )
        try:
            return await playwright.chromium.launch(
                timeout=launch_timeout,
                args=["--disable-dev-shm-usage", "--no-first-run"],
                **extra,
            )
        except PlaywrightError as exc:
            last_error = exc
            if extra.get("channel"):
                logger.warning(
                    "PDF render: Edge channel launch failed (%s)",
                    type(exc).__name__,
                )
            elif len(attempts) > 1:
                logger.info(
                    "PDF render: bundled Chromium unavailable, "
                    "falling back to installed Edge"
                )
    assert last_error is not None
    raise last_error


async def _render_pdf_inner(
    html: str,
    output_path: Path,
    header_template: str,
    footer_template: str,
    timeout_ms: int,
) -> None:
    from playwright.async_api import Error as PlaywrightError, async_playwright

    try:
        async with async_playwright() as playwright:
            browser = await _launch_pdf_browser(playwright, timeout_ms)
            try:
                # BE-22: report templates contain no script at all
                # (verified: no <script> in this module); rendering
                # with JavaScript disabled removes the injected-
                # markup execution surface entirely. Playwright
                # evaluate() below still works via CDP for the
                # font/image readiness waits.
                context = await browser.new_context(
                    java_script_enabled=False
                )
                page = await context.new_page()
                page.set_default_timeout(timeout_ms)
                page.set_default_navigation_timeout(timeout_ms)
                # Block every network request (M-12): report HTML is
                # self-contained (data: URIs); anything else is a bug
                # or an injection attempt from inside the worker.
                async def _block_network(route):
                    url = route.request.url
                    # Explicit file: block (BE-22) on top of the
                    # allowlist: local-file reads from report HTML
                    # are never legitimate.
                    if url.startswith("file:"):
                        await route.abort()
                    elif url.startswith(("data:", "about:", "blob:")):
                        await route.continue_()
                    else:
                        await route.abort()

                await page.route("**/*", _block_network)
                try:
                    await page.set_content(
                        html, wait_until="load", timeout=timeout_ms
                    )
                    # Best-effort readiness waits: with JavaScript
                    # disabled evaluate may be unavailable, and the
                    # load event above is the real gate.
                    try:
                        await page.evaluate("document.fonts.ready")
                        await page.evaluate("Promise.all(Array.from(document.images, image => image.decode().catch(() => null)))")
                    except PlaywrightError:
                        pass
                    await page.pdf(
                        path=str(output_path),
                        format="A4",
                        print_background=True,
                        prefer_css_page_size=True,
                        display_header_footer=True,
                        margin={"top": "21mm", "bottom": "19mm", "left": "16mm", "right": "16mm"},
                        header_template=header_template,
                        footer_template=footer_template,
                    )
                finally:
                    await page.close()
                    await context.close()
            finally:
                await browser.close()
    except PlaywrightError as exc:
        raise PdfRenderError(f"PDF rendering failed: {exc}") from exc


def render_pdf_local(
    html: str,
    output_path: Path,
    report_label: str = "Automated analysis report",
    reference: str = "",
) -> None:
    """Render with this process's Chromium (worker image only, D-06).

    BE-22 residual: a thread timeout cannot kill a hung Chromium;
    the render runs under the concurrency semaphore and the
    executor is shut down without waiting, so the caller fails at
    the deadline and the slot stays consumed until the thread
    actually exits. Full subprocess isolation (killable process
    group per render) remains future work; the Celery task time
    limit is the outer bound in worker mode.
    """
    if not _pdf_render_semaphore.acquire(
        timeout=settings.PDF_RENDER_TIMEOUT_MS / 1000 + 30
    ):
        raise PdfRenderError(
            "Too many PDF renders in progress; try again shortly."
        )
    released = False

    def release_once() -> None:
        nonlocal released
        if not released:
            released = True
            _pdf_render_semaphore.release()

    try:
        _render_pdf_local_bounded(
            html, output_path, report_label, reference,
            on_timeout=release_once,
        )
    except BaseException as exc:
        # BE-H1: release unless the render thread is genuinely still
        # running (outer deadline). The inner deadline raises
        # PdfRenderError("...timed out") after the thread finished;
        # keying release off the message text leaked the slot
        # permanently after two slow renders.
        if not getattr(exc, "render_thread_running", False):
            release_once()
        raise
    release_once()


def _render_pdf_local_bounded(
    html: str,
    output_path: Path,
    report_label: str = "Automated analysis report",
    reference: str = "",
    on_timeout=None,
) -> None:
    def run_with_subprocess_loop() -> None:
        loop = (
            asyncio.ProactorEventLoop()
            if os.name == "nt"
            else asyncio.new_event_loop()
        )
        try:
            loop.run_until_complete(_render_pdf_async(html, output_path, report_label, reference))
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()

    worker = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="report-playwright"
    )
    future = worker.submit(run_with_subprocess_loop)
    try:
        future.result(timeout=settings.PDF_RENDER_TIMEOUT_MS / 1000 + 30)
    except TimeoutError as exc:
        if on_timeout is not None:
            future.add_done_callback(lambda _f: on_timeout())
        error = PdfRenderError("PDF rendering timed out.")
        # BE-H1: only this outer deadline leaves the thread running;
        # the slot is released by the completion callback above.
        error.render_thread_running = True  # type: ignore[attr-defined]
        raise error from exc
    finally:
        # Never block the caller on a hung render thread (the old
        # context-manager exit waited for it, negating the timeout).
        worker.shutdown(wait=False, cancel_futures=True)


def _render_pdf_in_worker(
    html: str,
    output_path: Path,
    report_label: str = "Automated analysis report",
    reference: str = "",
) -> None:
    """Render a PDF locally or on the light queue (D-06).

    In worker mode the HTML travels through shared storage (never
    through the broker: it can be tens of MB) and the API waits for
    the result, preserving the synchronous report contract while
    the API image carries no Chromium.
    """
    if settings.REPORT_RENDER_MODE != "worker":
        render_pdf_local(html, output_path, report_label, reference)
        return
    if len(html.encode("utf-8")) > settings.PDF_MAX_HTML_MB * 1024 * 1024:
        raise PdfRenderError("Report HTML exceeds the PDF size limit.")
    # INF-M12: unique staging name per attempt (concurrent renders of
    # the same report must not clobber each other) and the staged HTML
    # survives failure/timeout so a redelivered task can still render;
    # it is removed only on success (here or by the task itself).
    html_path = output_path.with_name(
        f".{output_path.stem}.{uuid.uuid4().hex}.render.html"
    )
    html_path.write_text(html, encoding="utf-8")
    try:
        from app.tasks.report_tasks import render_pdf_task

        result = render_pdf_task.apply_async(
            args=[str(html_path), str(output_path), report_label, reference]
        )
        try:
            result.get(
                timeout=settings.PDF_RENDER_TIMEOUT_MS / 1000 + 60,
                propagate=True,
            )
        except Exception as exc:
            logger.warning(
                "PDF worker render failed; staged HTML kept for redelivery: %s",
                html_path.name,
            )
            raise PdfRenderError(
                "PDF rendering on the worker queue failed or timed out."
            ) from exc
    except BaseException:
        raise
    html_path.unlink(missing_ok=True)


def _make_environment() -> Environment:
    """One Jinja environment for every report type."""
    environment = Environment(
        autoescape=select_autoescape(["html", "xml"], default_for_string=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters.update(
        number=_format_number,
        display=_display_value,
        percentage=_format_percentage,
        fraction_percent=_format_fraction_percent,
        humanize=_humanize,
    )
    environment.globals.update(
        logo_svg=_LOGO_MARK_SVG,
        cover_art_svg=_cover_art_svg(),
        font_face_css=_font_face_css(),
        design_version=REPORT_DESIGN_VERSION,
    )
    return environment


def _build_outline(
    *,
    readiness: Any,
    important_findings: Any,
    eda_figures: Any,
    correlation_figure_names: Any,
    target_profile: Any,
    figures: Any,
    training: dict[str, Any],
) -> list[dict[str, str]]:
    """Single source of truth for section numbers and the contents list.

    The conditions mirror the ones in HTML_TEMPLATE; a section that is missing
    from the outline is simply rendered with an automatic number.
    """
    memory = training.get("memory_summary")
    memory = memory if isinstance(memory, dict) else {}
    sections = [("summary", "Executive Summary"), ("dataset", "Dataset Overview")]
    if readiness:
        sections.append(("readiness", "Data Readiness Assessment"))
    if important_findings:
        sections.append(("quality", "Data Quality Findings"))
    if eda_figures:
        sections.append(("eda", "Exploratory Data Analysis"))
    if correlation_figure_names:
        sections.append(("correlation", "Feature Correlation Matrix"))
    if target_profile:
        sections.append(("target", "Target Variable Analysis"))
    sections.append(("operations", "Applied Data Operations"))
    fs_section = training.get("feature_selection_section")
    if isinstance(fs_section, dict) and fs_section.get("available"):
        sections.append(("feature_selection", "Feature Selection"))
    sections += [
        ("models", "Cross-validation Model Comparison"),
        ("holdout", "Independent Holdout Evaluation"),
    ]
    if "feature_importance" in figures:
        sections.append(("explain", "Model Explainability"))
    if memory.get("available") or training.get("failures"):
        sections.append(("resources", "Execution and Resource Notes"))
    sections.append(("recommendations", "Recommendations and Limitations"))
    return [
        {"key": key, "title": title, "num": f"{index:02d}"}
        for index, (key, title) in enumerate(sections, start=1)
    ]


def _missing_share(data: dict[str, Any]) -> str | None:
    """Missing cells as a share of all cells, only when every input is known."""
    values = (data.get("n_rows"), data.get("n_columns"), data.get("missing_total"))
    if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in values):
        return None
    rows, columns, missing = values
    cells = rows * columns
    if cells <= 0 or missing > cells:
        return None
    return f"{missing / cells * 100:.2f}% of all cells"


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
        # ML-16/ML-17: keep the baseline marker and CV spread so the
        # report never presents the dummy row as a candidate.
        if isinstance(row.get("is_baseline"), bool):
            normalized["is_baseline"] = row["is_baseline"]
        if isinstance(row.get("selectable"), bool):
            normalized["selectable"] = row["selectable"]
        if isinstance(row.get("cv_metric_std"), dict):
            normalized["cv_metric_std"] = {
                str(name): value
                for name, value in row["cv_metric_std"].items()
                if _is_numeric_value(value)
            }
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
    result["feature_selection_section"] = _normalize_feature_selection(result)
    return result


_FS_DISPLAY_LIMIT = 100

_FS_SOURCE_LABELS = {
    "simple_agent_auto_policy": "Simple Auto policy",
    "advanced_recommendation": "Advanced approved recommendation",
    "manual": "Manual configuration",
    "shadow": "Shadow policy (not applied)",
}


def _fs_param_rows(config: Any) -> list[dict[str, Any]]:
    if not isinstance(config, dict):
        return []
    return [
        {"key": str(key), "value": value}
        for key, value in config.items()
        if value is not None and isinstance(value, (str, int, float, bool))
    ]


def _fs_config_display(config: Any) -> str | None:
    rows = _fs_param_rows(config)
    if not rows:
        return None
    return ", ".join(f"{row['key']}={row['value']}" for row in rows)


def _fs_fingerprint(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    fingerprint = {
        "status": _optional_text(value.get("status")),
        "algorithm": _optional_text(value.get("algorithm")),
        "sha256": _optional_text(value.get("sha256")),
        "reason": _optional_text(value.get("reason")),
        "row_count": _optional_non_negative_int(value.get("row_count")),
        "column_count": _optional_non_negative_int(value.get("column_count")),
    }
    return fingerprint if any(item is not None for item in fingerprint.values()) else None


def _fs_feature_rows(
    records: Any, *, recorded_truncated: Any
) -> dict[str, Any]:
    rows = []
    raw = records if isinstance(records, (list, tuple)) else []
    for item in raw[:_FS_DISPLAY_LIMIT]:
        if not isinstance(item, dict) or item.get("name") is None:
            continue
        rows.append({
            "name": str(item["name"]),
            "source_feature": _optional_text(item.get("source_feature")),
            "score": _optional_float(item.get("score")),
            "rank": _optional_non_negative_int(item.get("rank")),
            "reason": _optional_text(item.get("reason")),
        })
    truncated = _optional_non_negative_int(recorded_truncated) or 0
    return {
        "rows": rows,
        "shown": len(rows),
        "recorded": len(raw),
        "total": len(raw) + truncated,
        "recorded_truncated": truncated,
        "display_truncated": max(0, len(raw) - len(rows)),
    }


def _normalize_feature_selection(training: dict[str, Any]) -> dict[str, Any]:
    """Build the report's Feature Selection section from recorded run facts.

    Sources, in authority order: the fitted summary (``feature_selection``),
    the Auto/recommendation execution record, the resolved input
    configuration saved with the run, and the shadow record. Nothing is
    inferred from current UI/session settings, no ranking is invented for
    methods that do not produce one (SFS), and every truncation is stated.
    """
    summary = training.get("feature_selection")
    summary = summary if isinstance(summary, dict) else {}
    execution = training.get("feature_selection_execution")
    execution = execution if isinstance(execution, dict) else {}
    shadow = training.get("feature_selection_shadow")
    shadow = shadow if isinstance(shadow, dict) else {}
    resolved_config = training.get("feature_selection_config")
    resolved_config = resolved_config if isinstance(resolved_config, dict) else None

    recorded = bool(summary or execution or shadow or resolved_config)
    if not recorded and not training.get("results"):
        return {"available": False}
    if not recorded:
        return {
            "available": True,
            "recorded": False,
            "status_label": "Not recorded for this run",
            "notes": [
                "This run's saved record does not state whether feature "
                "selection was applied. The report does not infer it from "
                "current settings."
            ],
        }

    policy = execution.get("policy") if isinstance(execution.get("policy"), dict) else {}
    effective = (
        execution.get("effective") if isinstance(execution.get("effective"), dict) else {}
    )
    applied = summary.get("enabled") is True
    if execution and isinstance(effective.get("applied"), bool):
        applied = bool(effective["applied"]) and summary.get("enabled") is True
    method = _optional_text(summary.get("method")) or _optional_text(
        effective.get("method")
    )
    source = _optional_text(execution.get("source"))
    if source is None and applied:
        source = "manual"
    outcome = _optional_text(execution.get("outcome"))
    attempts_raw = execution.get("attempts")
    attempts = []
    for attempt in attempts_raw if isinstance(attempts_raw, (list, tuple)) else []:
        if not isinstance(attempt, dict):
            continue
        attempts.append({
            "attempt": _optional_non_negative_int(attempt.get("attempt")),
            "method": _optional_text(attempt.get("method")),
            "configuration": _fs_config_display(attempt.get("configuration")),
            "policy_selected": _optional_bool(attempt.get("policy_selected")),
            "status": _optional_text(attempt.get("status")),
            "failure_phase": _optional_text(attempt.get("failure_phase")),
            "failure_category": _optional_text(attempt.get("failure_category")),
            "final_effective": _optional_bool(attempt.get("final_effective_method")),
        })
    fallback_used = _optional_bool(execution.get("fallback_used"))
    if fallback_used is None and attempts:
        fallback_used = any(item["status"] == "selector_failed" for item in attempts)
    fallback_plan = policy.get("fallback_plan")
    fallback_plan_display = None
    if isinstance(fallback_plan, (list, tuple)) and fallback_plan:
        parts = []
        for item in fallback_plan:
            if isinstance(item, dict):
                parts.append(str(item.get("method") or "baseline"))
            else:
                parts.append(str(item))
        fallback_plan_display = " → ".join(parts)

    selected = _fs_feature_rows(
        summary.get("selected_features"),
        recorded_truncated=summary.get("selected_feature_names_truncated"),
    )
    excluded = _fs_feature_rows(
        summary.get("excluded_features"),
        recorded_truncated=summary.get("excluded_features_truncated"),
    )
    ranking_available = bool(
        summary.get("importance_scores_available") is not False
        and any(
            row["rank"] is not None or row["score"] is not None
            for row in [*selected["rows"], *excluded["rows"]]
        )
    )
    selection_order = []
    raw_order = summary.get("selection_order")
    for step in raw_order if isinstance(raw_order, (list, tuple)) else []:
        if isinstance(step, dict) and step.get("feature") is not None:
            selection_order.append({
                "step": _optional_non_negative_int(step.get("step")),
                "action": _optional_text(step.get("action")),
                "feature": str(step["feature"]),
            })

    mapping_raw = summary.get("original_feature_mapping")
    if not isinstance(mapping_raw, dict):
        mapping_raw = effective.get("original_feature_mapping")
    mapping: dict[str, Any] = {"available": False, "rows": [], "total": 0, "shown": 0}
    if isinstance(mapping_raw, dict):
        mapping_rows = []
        raw_rows = mapping_raw.get("original_to_transformed")
        raw_rows = raw_rows if isinstance(raw_rows, (list, tuple)) else []
        for item in raw_rows[:_FS_DISPLAY_LIMIT]:
            if not isinstance(item, dict) or item.get("original_feature") is None:
                continue
            transformed = item.get("transformed_features")
            transformed = (
                [str(value) for value in transformed]
                if isinstance(transformed, (list, tuple))
                else []
            )
            mapping_rows.append({
                "original": str(item["original_feature"]),
                "transformed": ", ".join(transformed) if transformed else None,
                "status": _optional_text(item.get("status")),
            })
        dropped = mapping_raw.get("dropped_features")
        mapping = {
            "available": mapping_raw.get("available") is True,
            "method": _optional_text(mapping_raw.get("mapping_method")),
            "rows": mapping_rows,
            "total": len(raw_rows),
            "shown": len(mapping_rows),
            "dropped": _normalize_text_list(
                [
                    item.get("name") or item.get("original_feature")
                    for item in dropped
                    if isinstance(item, dict)
                ]
                if isinstance(dropped, (list, tuple))
                else [],
                limit=_FS_DISPLAY_LIMIT,
            ),
            "uncertainties": _normalize_text_list(
                mapping_raw.get("uncertainties"), limit=20
            ),
        }

    benchmark_raw = execution.get("benchmark_provenance")
    benchmark = None
    if isinstance(benchmark_raw, dict) and benchmark_raw.get("benchmark_id"):
        benchmark = {
            "benchmark_id": _optional_text(benchmark_raw.get("benchmark_id")),
            "candidate_id": _optional_text(benchmark_raw.get("candidate_id")),
            "benchmark_fingerprint": _optional_text(
                benchmark_raw.get("benchmark_fingerprint")
            ),
            "config_fingerprint": _optional_text(
                benchmark_raw.get("config_fingerprint")
            ),
            "dataset_fingerprint_sha256": _optional_text(
                benchmark_raw.get("dataset_fingerprint_sha256")
            ),
            "method": _optional_text(benchmark_raw.get("method")),
            "rank": _optional_non_negative_int(benchmark_raw.get("rank")),
            "is_best": _optional_bool(benchmark_raw.get("is_best")),
            "primary_metric": _optional_text(benchmark_raw.get("primary_metric")),
            "primary_metric_mean": _optional_float(
                benchmark_raw.get("primary_metric_mean")
            ),
            "primary_metric_std": _optional_float(
                benchmark_raw.get("primary_metric_std")
            ),
            "selected_feature_count_mean": _optional_float(
                benchmark_raw.get("selected_feature_count_mean")
            ),
            "mean_pairwise_jaccard": _optional_float(
                benchmark_raw.get("mean_pairwise_jaccard")
            ),
            "runtime_seconds": _optional_float(benchmark_raw.get("runtime_seconds")),
        }

    shadow_record = None
    if shadow:
        shadow_config = shadow.get("config")
        shadow_record = {
            "status": _optional_text(shadow.get("status")),
            "method": (
                _optional_text(shadow_config.get("method"))
                if isinstance(shadow_config, dict)
                else None
            ),
            "configuration": _fs_config_display(shadow_config),
            "source": _optional_text(shadow.get("source")),
            "decision_reason": _optional_text(shadow.get("decision_reason")),
            "policy_rule_id": _optional_text(shadow.get("policy_rule_id")),
            "policy_version": _optional_text(shadow.get("policy_version")),
            "applied": False,
            "unavailable_reason": _optional_text(shadow.get("unavailable_reason")),
            "fingerprint": _fs_fingerprint(shadow.get("dataset_fingerprint")),
        }

    opt_out_raw = execution.get("opt_out")
    opt_out = None
    if isinstance(opt_out_raw, dict) and opt_out_raw.get("opted_out") is True:
        opt_out = {
            "source": _optional_text(opt_out_raw.get("source")),
            "reason": _optional_text(opt_out_raw.get("reason")),
        }

    if applied and method:
        status_label = f"Selector applied: {method}"
    elif outcome == "opted_out":
        status_label = "Not applied: user opted out (baseline trained)"
    elif outcome == "baseline_after_selection_failures":
        status_label = "Not applied: baseline trained after selector failures"
    elif outcome == "baseline_better_than_selector":
        status_label = (
            "Not applied: baseline beat the selector on the same "
            "cross-validation folds and was kept"
        )
    elif outcome in {"no_selection_required", "baseline_policy", "baseline_approved"}:
        status_label = "Not applied: baseline trained (no selector required)"
    elif summary.get("enabled") is False:
        status_label = "Not applied: baseline trained"
    else:
        status_label = "Recorded feature-selection state"

    notes = []
    if shadow_record and not execution:
        notes.append(
            "The shadow proposal below was recorded for audit only. It did "
            "not enter the training pipeline and did not change the model, "
            "the metrics, or the selected features."
        )
    if method == "sfs" and applied:
        notes.append(
            "Sequential Feature Selection does not produce importance "
            "scores; the recorded selection order is shown instead of a "
            "ranking."
        )
    if applied and not mapping["available"]:
        notes.append(
            "The original-to-transformed feature mapping was not available "
            "in the saved record; source features are shown only where the "
            "record states them."
        )

    return {
        "available": True,
        "recorded": True,
        "status_label": status_label,
        "applied": applied,
        "method": method,
        "source": source,
        "source_label": _FS_SOURCE_LABELS.get(source or "", source),
        "outcome": outcome,
        "decision_reason": _optional_text(policy.get("decision_reason")),
        "policy_rule_id": _optional_text(policy.get("policy_rule_id")),
        "policy_version": _optional_text(policy.get("policy_version")),
        "recommendation_id": _optional_text(execution.get("recommendation_id")),
        "request_mode": _optional_text(execution.get("request_mode")),
        "fallback_used": fallback_used,
        "fallback_plan": fallback_plan_display,
        "attempts": attempts,
        "parameters": _fs_param_rows(resolved_config),
        "fitted_configuration": _fs_param_rows(summary.get("configuration")),
        "fit_partition": _optional_text(summary.get("fit_partition")),
        "fit_rows": _optional_non_negative_int(summary.get("fit_rows")),
        "original_source_features": _optional_non_negative_int(
            summary.get("original_source_features")
        ),
        "input_features": _optional_non_negative_int(summary.get("input_features")),
        "retained_features": _optional_non_negative_int(
            summary.get("retained_features")
        ),
        "selected": selected,
        "excluded": excluded,
        "ranking_available": ranking_available,
        "selection_order": selection_order,
        "mapping": mapping,
        "fingerprint": _fs_fingerprint(execution.get("dataset_fingerprint"))
        or (shadow_record or {}).get("fingerprint"),
        "benchmark": benchmark,
        "shadow": shadow_record,
        "opt_out": opt_out,
        "notes": notes,
    }


_SCOPE_NOTE_LABELS = {
    "training_run_snapshot": "Recorded with this training run.",
    "training_run_tagged": "Operations tagged with this training run only.",
    "training_run": "Recorded with this training run.",
    "regenerated_for_this_run": "Regenerated for this run from its recorded configuration.",
    "session_latest": (
        "Latest session state; this older run has no run-scoped snapshot, "
        "so these values may describe a later run."
    ),
    "session": "Session-level record, not scoped to a single training run.",
    "unavailable": "Not available for this run; nothing was substituted from another run.",
}


def _normalize_scope_notes(scope_notes: Any) -> dict[str, str]:
    if not isinstance(scope_notes, dict):
        return {}
    normalized = {}
    for key in ("operations", "eda", "registry"):
        value = scope_notes.get(key)
        if isinstance(value, str) and value in _SCOPE_NOTE_LABELS:
            normalized[key] = _SCOPE_NOTE_LABELS[value]
    return normalized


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
