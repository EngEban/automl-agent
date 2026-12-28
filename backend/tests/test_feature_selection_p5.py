"""P5: Reports and Notebook Reproducibility content tests.

Synthetic records only; no real or production data. Report assertions run
against the rendered HTML the PDF is built from, and notebook assertions
execute the generated cells against a synthetic CSV.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.agents.pipeline_agent import executor
from app.config.settings import settings
from app.core import code_generator, report_generator
from app.services import model_registry as registry_service
from app.services.feature_selection_recommendation import _reserved_from_record
from app.services.report_training_state import (
    load_report_training_state,
    save_report_training_state,
)
from app.tasks.standard_tasks import _safe_training_payload

FINGERPRINT = {
    "status": "available",
    "algorithm": "sha256:melyron-dataframe-v1",
    "sha256": "a" * 64,
    "row_count": 120,
    "column_count": 6,
}


def _summary(**overrides):
    summary = {
        "enabled": True,
        "method": "mutual_information",
        "configuration": {"threshold": None, "top_k": 2, "effective_top_k": 2,
                          "min_features": 1},
        "fit_partition": "training_partition_excluding_holdout",
        "fit_rows": 96,
        "original_source_features": 4,
        "input_features": 5,
        "retained_features": 2,
        "selected_feature_names": ["num__alpha", "cat__city_paris"],
        "selected_feature_names_truncated": 0,
        "selected_features": [
            {"name": "num__alpha", "source_feature": "alpha",
             "score": 0.42, "rank": 1},
            {"name": "cat__city_paris", "source_feature": "city",
             "score": 0.31, "rank": 2},
        ],
        "excluded_features": [
            {"name": "num__beta", "source_feature": "beta", "score": 0.05,
             "rank": 3, "reason": "Below the retained top-k."},
        ],
        "excluded_features_truncated": 0,
        "original_feature_mapping": {
            "available": True,
            "mapping_method": "fitted_transformer_spans_and_metadata",
            "original_to_transformed": [
                {"original_feature": "alpha",
                 "transformed_features": ["num__alpha"], "status": "transformed"},
                {"original_feature": "city",
                 "transformed_features": ["cat__city_paris", "cat__city_rome"],
                 "status": "transformed"},
            ],
            "transformed_to_original": [],
            "dropped_features": [],
            "uncertainties": [],
        },
    }
    summary.update(overrides)
    return summary


def _training(**overrides):
    training = {
        "results": [{"model": "RandomForest", "Accuracy": 0.9}],
        "best_model_name": "RandomForest",
        "best_score": 0.9,
        "metric": "Accuracy",
        "metric_names": ["Accuracy"],
        "evaluation": {"available": True, "method": "stratified_holdout",
                       "test_size": 0.2, "random_state": 42, "test_rows": 24,
                       "metrics": {"Accuracy": 0.88}},
        "feature_selection": _summary(),
        "feature_selection_config": {
            "method": "mutual_information", "top_k": 2, "min_features": 1,
        },
    }
    training.update(overrides)
    return training


def _render_html(monkeypatch, tmp_path, training, *, operations=None, scope_notes=None):
    rendered = {}

    def render_pdf(html, path, *, report_label, reference):
        rendered["html"] = html
        Path(path).write_bytes(b"%PDF-p5")

    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(report_generator, "_render_pdf_in_worker", render_pdf)
    report_generator.generate_report(
        task_id="p5-report",
        data={"n_rows": 120, "n_columns": 6,
              "columns": ["alpha", "beta", "city", "label"]},
        eda={},
        operations=operations or [],
        training=training,
        task_type="classification",
        target_column="label",
        scope_notes=scope_notes,
    )
    return rendered["html"]


def _fs_section(html: str) -> str:
    # Skip the contents-list entry; slice the section itself.
    start = html.index('id="sec-feature_selection"')
    end = html.index("Cross-validation Model Comparison", start)
    return html[start:end]


def test_report_manual_feature_selection_section(monkeypatch, tmp_path):
    shadow = {
        "config": {"method": "variance_filter", "threshold": 0.0,
                   "min_features": 1},
        "source": "shadow_policy",
        "policy_rule_id": "R2",
        "policy_version": "1",
        "applied": False,
        "status": "resolved",
        "decision_reason": "Shadow proposal for audit.",
        "dataset_fingerprint": FINGERPRINT,
    }
    html = _render_html(
        monkeypatch, tmp_path,
        _training(feature_selection_shadow=shadow),
        scope_notes={"operations": "training_run_snapshot"},
    )
    section = _fs_section(html)
    assert "Selector applied: mutual_information" in section
    assert "Manual configuration" in section
    assert "top_k" in section and "Resolved selector parameters" in section
    assert "num__alpha" in section and "cat__city_paris" in section
    assert "num__beta" in section and "Below the retained top-k." in section
    assert "Rank" in section and "Score" in section
    assert "Original-to-transformed feature mapping" in section
    assert "cat__city_rome" in section
    assert "a" * 64 in section
    assert "Shadow proposal (not applied)" in section
    assert "variance_filter" in section
    assert "Recorded with this training run." in html


def test_report_auto_fallback_and_benchmark_provenance(monkeypatch, tmp_path):
    execution = {
        "schema_version": 1,
        "source": "advanced_recommendation",
        "recommendation_id": "rec-1",
        "request_mode": "manual",
        "outcome": "selector_applied_after_fallback",
        "fallback_used": True,
        "policy": {
            "config": {"method": "chi2", "top_k": 2},
            "policy_rule_id": None,
            "policy_version": "1",
            "applied": True,
            "fallback_plan": ["mutual_information", "baseline"],
            "decision_reason": "Adopted from benchmark and approved.",
        },
        "attempts": [
            {"attempt": 1, "method": "chi2",
             "configuration": {"method": "chi2", "top_k": 2},
             "policy_selected": True, "status": "selector_failed",
             "failure_phase": "fit", "failure_category": "negative_values",
             "final_effective_method": False},
            {"attempt": 2, "method": "mutual_information",
             "configuration": {"method": "mutual_information", "top_k": 2},
             "policy_selected": False, "status": "selector_applied",
             "final_effective_method": True},
        ],
        "effective": {"applied": True, "method": "mutual_information",
                      "configuration": {"top_k": 2}},
        "dataset_fingerprint": FINGERPRINT,
        "benchmark_provenance": {
            "benchmark_id": "bench-1",
            "candidate_id": "cand-1",
            "benchmark_fingerprint": "b" * 64,
            "config_fingerprint": "c" * 64,
            "dataset_fingerprint_sha256": "a" * 64,
            "method": "chi2",
            "rank": 1,
            "is_best": True,
            "primary_metric": "F1_Weighted",
            "primary_metric_mean": 0.91,
            "primary_metric_std": 0.02,
            "mean_pairwise_jaccard": 0.8,
            "runtime_seconds": 3.5,
        },
    }
    html = _render_html(
        monkeypatch, tmp_path,
        _training(feature_selection_execution=execution),
    )
    section = _fs_section(html)
    assert "Advanced approved recommendation" in section
    assert "selector_applied_after_fallback" in section
    assert "Adopted from benchmark and approved." in section
    assert "policy version" in section.lower()
    assert "chi2" in section and "negative_values" in section
    assert "Benchmark provenance" in section
    assert "bench-1" in section and "b" * 64 in section
    assert "rank 1" in section
    # Report must not disagree with the execution record.
    normalized = report_generator._normalize_training(
        _training(feature_selection_execution=execution)
    )["feature_selection_section"]
    assert normalized["method"] == execution["effective"]["method"]
    assert normalized["outcome"] == execution["outcome"]
    assert [a["status"] for a in normalized["attempts"]] == [
        "selector_failed", "selector_applied",
    ]
    assert normalized["benchmark"]["benchmark_id"] == "bench-1"


def test_report_opt_out_and_baseline_shadow(monkeypatch, tmp_path):
    execution = {
        "source": "simple_agent_auto_policy",
        "outcome": "opted_out",
        "opt_out": {"opted_out": True, "source": "analysis_options",
                    "reason": "Turned off at the user's request."},
        "policy": {"config": None, "policy_version": "1", "applied": False,
                   "decision_reason": "User opted out."},
        "attempts": [],
        "effective": {"applied": False, "method": None},
        "dataset_fingerprint": FINGERPRINT,
    }
    html = _render_html(
        monkeypatch, tmp_path,
        _training(
            feature_selection={"enabled": False},
            feature_selection_config=None,
            feature_selection_execution=execution,
        ),
    )
    section = _fs_section(html)
    assert "user opted out" in section
    assert "User opt-out recorded" in section
    assert "Selector applied" not in section

    shadow = {
        "config": {"method": "mutual_information", "top_k": 3},
        "source": "shadow_policy", "policy_rule_id": "R3",
        "policy_version": "1", "applied": False, "status": "resolved",
        "decision_reason": "Would propose mutual information.",
        "dataset_fingerprint": FINGERPRINT,
    }
    html = _render_html(
        monkeypatch, tmp_path,
        _training(
            feature_selection={"enabled": False},
            feature_selection_config=None,
            feature_selection_shadow=shadow,
        ),
    )
    section = _fs_section(html)
    assert "baseline trained" in section
    assert "Shadow proposal (not applied)" in section
    assert "did not enter the training pipeline" in section


def test_report_sfs_selection_order_without_ranking(monkeypatch, tmp_path):
    summary = _summary(
        method="sfs",
        configuration={"top_k": 2, "effective_top_k": 2, "direction": "forward"},
        selected_features=[
            {"name": "alpha", "source_feature": "alpha"},
            {"name": "city", "source_feature": "city"},
        ],
        excluded_features=[
            {"name": "beta", "source_feature": "beta",
             "reason": "Not selected by sequential search."},
        ],
        selection_order=[
            {"step": 1, "action": "added", "feature": "alpha"},
            {"step": 2, "action": "added", "feature": "city"},
        ],
        importance_scores_available=False,
    )
    html = _render_html(
        monkeypatch, tmp_path,
        _training(
            feature_selection=summary,
            feature_selection_config={"method": "sfs", "top_k": 2,
                                      "direction": "forward"},
        ),
    )
    section = _fs_section(html)
    assert "Selection order (no importance ranking)" in section
    assert "added" in section and "alpha" in section
    assert "<th class=\"num\">Rank</th>" not in section
    assert "does not produce importance scores" in section


def test_report_truncation_and_unrecorded_are_explicit(monkeypatch, tmp_path):
    summary = _summary(selected_feature_names_truncated=7)
    html = _render_html(
        monkeypatch, tmp_path, _training(feature_selection=summary)
    )
    section = _fs_section(html)
    assert "Truncation is explicit" in section
    assert "7 more were truncated when recorded" in section

    training = _training()
    del training["feature_selection"], training["feature_selection_config"]
    html = _render_html(monkeypatch, tmp_path, training)
    section = _fs_section(html)
    assert "Not recorded for this run" in section
    assert "does not infer it from current settings" in section


def test_snapshot_roundtrips_fs_and_run_scoped_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path)
    save_report_training_state("session-1", "run-1", {
        "results": [{"model": "RandomForest"}],
        "feature_selection": _summary(),
        "feature_selection_config": {"method": "mutual_information", "top_k": 2},
        "feature_selection_execution": {"source": "simple_agent_auto_policy"},
        "feature_selection_shadow": {"applied": False, "status": "resolved"},
        "eda_summary": {"profile": {"target_info": {}}, "target": "label"},
        "dataset_profile": {"target_info": {}},
        "operations": [{"type": "preprocessing_blueprint", "details": {}}],
        "target_column": "label",
    })
    saved = load_report_training_state("session-1", "run-1")
    assert saved["feature_selection_shadow"]["status"] == "resolved"
    assert saved["feature_selection_config"]["top_k"] == 2
    assert saved["eda_summary"]["target"] == "label"
    assert saved["operations"][0]["type"] == "preprocessing_blueprint"
    assert saved["target_column"] == "label"


def test_standard_payload_passes_fs_records():
    configuration = SimpleNamespace(task_type="classification",
                                    target_column="label")
    payload = _safe_training_payload(
        {
            "feature_selection": _summary(),
            "feature_selection_config": {"method": "mutual_information"},
            "feature_selection_execution": {"outcome": "selector_applied"},
            "feature_selection_shadow": {"applied": False},
        },
        configuration,
    )
    assert payload["feature_selection_config"]["method"] == "mutual_information"
    assert payload["feature_selection_execution"]["outcome"] == "selector_applied"
    assert payload["feature_selection_shadow"] == {"applied": False}


def test_benchmark_provenance_reaches_execution_plan():
    record = SimpleNamespace(
        id="rec-1",
        request_mode="manual",
        proposed_configuration_json={"method": "chi2", "top_k": 2,
                                     "min_features": 1},
        planned_fallback_chain_json=[],
        decision_inputs_json={
            "provenance": {
                "source": "feature_selection_benchmark",
                "benchmark_id": "bench-1",
                "candidate_id": "cand-1",
                "benchmark_fingerprint": "b" * 64,
            }
        },
        policy_version="1",
        policy_rule_id=None,
        decision_reason="Adopted from benchmark.",
        dataset_fingerprint_status="available",
        dataset_fingerprint_algorithm="sha256:melyron-dataframe-v1",
        dataset_fingerprint_sha256="a" * 64,
        dataset_fingerprint_reason=None,
        dataset_row_count=120,
        dataset_column_count=6,
        reservation_count=1,
    )
    plan = _reserved_from_record(record).execution_plan()
    assert plan["provenance"]["benchmark_id"] == "bench-1"
    assert plan["provenance"]["benchmark_fingerprint"] == "b" * 64


def test_registry_projections_are_structured_and_explicit():
    summary = _summary(selected_feature_names_truncated=5)
    projection = registry_service._feature_selection_summary_projection(summary)
    assert projection["method"] == "mutual_information"
    assert projection["selected"]["rows"][0]["source_feature"] == "alpha"
    assert projection["selected"]["recorded_truncated"] == 5
    assert projection["selected"]["total"] == 7
    assert projection["original_feature_mapping"]["available"] is True

    execution = registry_service._feature_selection_execution_projection({
        "source": "advanced_recommendation",
        "outcome": "selector_applied",
        "benchmark_provenance": {"benchmark_id": "bench-1", "rank": 1,
                                 "benchmark_fingerprint": "b" * 64},
    })
    assert execution["benchmark_provenance"]["benchmark_id"] == "bench-1"

    shadow = registry_service._feature_selection_shadow_projection({
        "applied": False, "status": "resolved",
        "config": {"method": "variance_filter", "threshold": 0.0},
        "policy_version": "1",
        "dataset_fingerprint": FINGERPRINT,
    })
    assert shadow["applied"] is False
    assert shadow["proposed_method"] == "variance_filter"
    assert shadow["dataset_fingerprint"]["sha256"] == "a" * 64


def _synthetic_frame(rows=90):
    rng = np.random.default_rng(7)
    alpha = rng.normal(size=rows)
    frame = pd.DataFrame({
        "alpha": alpha,
        "beta": rng.normal(size=rows),
        "gamma": rng.normal(size=rows),
        "city": np.where(rng.random(rows) > 0.5, "paris", "rome"),
        "label": (alpha + rng.normal(scale=0.4, size=rows) > 0).astype(int),
    })
    return frame


def _notebook_kwargs(**overrides):
    kwargs = {
        "session_id": "notebook-p5",
        "dataset_filename": "sample.csv",
        "target_column": "label",
        "task_type": "classification",
        "best_model_name": "DecisionTree",
        "feature_selection": {"enabled": False},
        "preprocessing_config": {"scaling": "standard",
                                 "numeric_imputation": "mean"},
        "training_controls": {"cv_folds": 3, "cv_scoring": "F1_Weighted"},
        "evaluation": {"test_size": 0.2, "random_state": 42,
                       "split_method": "holdout"},
    }
    kwargs.update(overrides)
    return kwargs


def test_notebook_reproduces_preprocessing_and_selection(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(code_generator.settings, "STORAGE_DIR", tmp_path)
    frame = _synthetic_frame()
    frame.to_csv(tmp_path / "sample.csv", index=False)

    # Expected selection from the production pipeline on the recorded split.
    from app.core.preprocessing import build_preprocessor, prepare_xy_for_training
    from app.core.model_catalog import get_estimator_spec
    from app.core.trainer import (
        build_training_pipeline,
        feature_selection_summary,
        split_training_data,
    )

    X, y, _ = prepare_xy_for_training(frame, "label")
    X_train, _x_test, y_train, _y_test = split_training_data(
        X, y, "classification", test_size=0.2, random_state=42
    )
    preprocessor, _ = build_preprocessor(
        X, {"scaling": "standard", "numeric_imputation": "mean"}
    )
    selector_config = {"method": "mutual_information", "top_k": 2,
                       "min_features": 1}
    pipeline = build_training_pipeline(
        preprocessor,
        get_estimator_spec("DecisionTree", task_type="classification").factory(),
        feature_selection_config=selector_config,
        task_type="classification",
        cv_folds=3,
        cv_scoring="F1_Weighted",
        projected_rows=len(X),
    )
    pipeline.fit(X_train, y_train)
    expected = feature_selection_summary(pipeline, fit_rows=len(X_train))

    notebook_path = code_generator.generate_notebook(**_notebook_kwargs(
        feature_selection=expected,
        feature_selection_config=selector_config,
        feature_selection_execution={
            "source": "simple_agent_auto_policy",
            "outcome": "selector_applied_after_fallback",
            "fallback_used": True,
            "policy": {"policy_rule_id": "R3", "policy_version": "1",
                       "decision_reason": "Wide frame."},
            "attempts": [
                {"attempt": 1, "method": "chi2",
                 "status": "selector_failed",
                 "failure_category": "negative_values"},
                {"attempt": 2, "method": "mutual_information",
                 "status": "selector_applied", "final_effective_method": True},
            ],
            "dataset_fingerprint": FINGERPRINT,
            "benchmark_provenance": {
                "benchmark_id": "bench-1", "candidate_id": "cand-1",
                "benchmark_fingerprint": "b" * 64, "rank": 1,
            },
        },
    ))
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "bench-1" in markdown and "fallback is explicit" in markdown
    assert "policy version `1`" in markdown
    assert "scaling" in code and "standard" in code
    assert "numeric_imputation" in code and "mean" in code
    assert "build_training_pipeline" in code
    assert "SimpleImputer" not in code and "ColumnTransformer" not in code
    assert "LogisticRegression" not in code

    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "notebook_cell", "exec"),
                 namespace)
    reproduced = namespace["reproduced"]
    assert reproduced["selected_feature_names"] == expected["selected_feature_names"]
    assert reproduced["original_feature_mapping"]["available"] is True


def test_notebook_explicit_errors_instead_of_silent_fallback(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(code_generator.settings, "STORAGE_DIR", tmp_path)
    with pytest.raises(ValueError, match="No fallback model"):
        code_generator.generate_notebook(
            **_notebook_kwargs(best_model_name="NoSuchModel")
        )
    with pytest.raises(ValueError, match="preprocessing configuration was not saved"):
        code_generator.generate_notebook(
            **_notebook_kwargs(preprocessing_config=None)
        )
    with pytest.raises(ValueError, match="holdout split"):
        code_generator.generate_notebook(**_notebook_kwargs(evaluation=None))
    with pytest.raises(ValueError, match="resolved selector configuration"):
        code_generator.generate_notebook(**_notebook_kwargs(
            feature_selection={"enabled": True, "method": "chi2"},
        ))


def test_notebook_opt_out_is_explicit_baseline(monkeypatch, tmp_path):
    monkeypatch.setattr(code_generator.settings, "STORAGE_DIR", tmp_path)
    path = code_generator.generate_notebook(**_notebook_kwargs(
        feature_selection_execution={
            "source": "simple_agent_auto_policy",
            "outcome": "opted_out",
            "opt_out": {"opted_out": True, "source": "analysis_options",
                        "reason": "Turned off at the user's request."},
            "policy": {"policy_version": "1"},
            "attempts": [],
            "dataset_fingerprint": FINGERPRINT,
        },
    ))
    notebook = json.loads(path.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "user opted out" in markdown
    assert "feature_selection_config" in code and "null" in code


def test_executor_report_is_run_scoped(monkeypatch, tmp_path):
    """Regenerating run-1's report must not borrow run-2 session state."""
    session = SimpleNamespace(
        user_id="owner-1", dataset_meta={}, name="Penguins",
        source_path="/private/dataset.csv", target_column="later_target",
        task_type="regression",
    )
    run = SimpleNamespace(
        session_id="session-1", requested_by="owner-1", status="succeeded",
        config_json={},
    )
    snapshot = {
        "run_id": "run-1",
        "results": [{"model": "RandomForest", "Accuracy": 0.9}],
        "best_model": "RandomForest", "best_score": 0.9,
        "metric": "Accuracy", "metric_names": ["Accuracy"],
        "task_type": "classification", "target_column": "label",
        "feature_selection": _summary(),
        "feature_selection_config": {"method": "mutual_information", "top_k": 2},
        "feature_selection_execution": {"source": "simple_agent_auto_policy",
                                        "outcome": "selector_applied"},
        "preprocessing_config": {"scaling": "standard"},
        "evaluation": {"test_size": 0.2, "random_state": 42},
        "eda_summary": {"profile": {}, "target": "label",
                        "important_findings": ["run-1 finding"]},
        "dataset_profile": {"marker": "run-1"},
        "operations": [{"type": "run1_op", "details": {"run_id": "run-1"}}],
        "report_figures": {},
    }
    session_dir = tmp_path / "session-data"
    session_dir.mkdir()
    (session_dir / "eda_summary.json").write_text(
        json.dumps({"important_findings": ["run-2 finding"]}), encoding="utf-8"
    )
    (session_dir / "dataset_profile.json").write_text(
        json.dumps({"marker": "run-2"}), encoding="utf-8"
    )
    (session_dir / "eda_figures.json").write_text(
        json.dumps({"later_figure": "x"}), encoding="utf-8"
    )
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    pdf_path = report_dir / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 test")
    requests = []

    def version(run_id, version_id):
        return SimpleNamespace(
            id=version_id, model_name="RandomForest",
            lifecycle_status="candidate", metrics_json={},
            experiment=SimpleNamespace(id=f"exp-{run_id}", name="Exp",
                                       run_id=run_id, config_json={}),
        )

    monkeypatch.setattr(executor, "_check_run_cancellation", lambda _id: None)
    monkeypatch.setattr(executor, "get_session", lambda _db, _id: session)
    monkeypatch.setattr(executor, "get_run", lambda _db, _id: run)
    monkeypatch.setattr(executor, "_session_dir", lambda _id: session_dir)
    monkeypatch.setattr(
        executor, "load_report_training_state",
        lambda _s, requested: dict(snapshot) if requested == "run-1" else None,
    )
    monkeypatch.setattr(executor, "_load_state", lambda _id: {"run_id": "run-2"})
    monkeypatch.setattr(executor, "_load_raw", lambda _db, _id: object())
    monkeypatch.setattr(executor, "describe", lambda _df: {"loading_metadata": {}})
    monkeypatch.setattr(
        executor, "list_operations",
        lambda _db, _id: [
            SimpleNamespace(op_type="run2_op", details={"run_id": "run-2"}),
            SimpleNamespace(op_type="untagged_op", details={}),
        ],
    )
    monkeypatch.setattr(
        executor, "list_model_versions",
        lambda _db, _id: [version("run-2", "v2"), version("run-1", "v1")],
    )
    monkeypatch.setattr(executor.settings, "REPORT_DIR", report_dir)

    def generate_report(**kwargs):
        requests.append(kwargs)
        return {"status": "success", "pdf_path": str(pdf_path),
                "html_path": None, "report_mode": "standard",
                "generator": "standard_report_generator"}

    monkeypatch.setattr(executor, "generate_report_safely", generate_report)
    monkeypatch.setattr(executor, "emit_event", lambda *_a, **_k: None)
    monkeypatch.setattr(executor, "create_artifact", lambda *_a, **_k: None)
    monkeypatch.setattr(executor, "update_session", lambda *_a, **_k: None)
    notebook_kwargs = {}

    def fake_notebook(**kwargs):
        notebook_kwargs.update(kwargs)
        output = Path(kwargs["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        path = output / "notebook.ipynb"
        path.write_text("{}", encoding="utf-8")
        return path

    monkeypatch.setattr(executor, "generate_notebook", fake_notebook)

    result = executor._tool_generate_report(
        "session-1", {"report_mode": "standard"}, SimpleNamespace(close=lambda: None),
        run_id="run-1", user_id="owner-1",
    )
    assert result["status"] == "success"
    request = requests[0]
    assert request["target_column"] == "label"
    assert request["task_type"] == "classification"
    assert request["operations"] == snapshot["operations"]
    assert request["eda"]["summary"]["important_findings"] == ["run-1 finding"]
    assert "later_figure" not in request["eda"]["figures"]
    assert request["data"]["profile"] == {"marker": "run-1"}
    assert request["model_registry"]["version_id"] == "v1"
    assert request["scope_notes"]["operations"] == "training_run_snapshot"
    assert request["training"]["feature_selection_execution"]["outcome"] == (
        "selector_applied"
    )
    assert notebook_kwargs["preprocessing_config"] == {"scaling": "standard"}
    assert notebook_kwargs["feature_selection_config"]["top_k"] == 2
    assert notebook_kwargs["evaluation"]["random_state"] == 42
