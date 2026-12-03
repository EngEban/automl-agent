from __future__ import annotations

import base64
import importlib
import os
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.agents.report_agent import agent as report_model
from app.agents.report_agent.facts_builder import build_report_facts
from app.agents.report_agent.graph import MAX_REPORT_REVISIONS, build_report_graph
from app.agents.report_agent.html_renderer import render_html, render_pdf, stage_figures
from app.agents.report_agent.schemas import (
    OutlineSection,
    REPORT_SECTIONS,
    ReportDocument,
    ReportFacts,
    ReportOutline,
    ReportSection,
)
from app.agents.report_agent.references import (
    SECTION_EVIDENCE,
    assign_document_evidence_refs,
    assign_outline_evidence_refs,
    evidence_refs_for_section,
)
from app.agents.report_agent.service import generate_report, generate_report_safely
from app.agents.report_agent import service as report_service
from app.agents.report_agent.validator import (
    validate_document,
    validate_facts,
    validate_outline,
)
from app.config.settings import settings
from app.services.provider_registry import CAPABILITIES, resolve_litellm_model
from app.services.provider_runtime import RuntimeProvider, ProviderRuntimeError


def _report_provider(*, provider_id="groq", model_identifier="openai/gpt-oss-20b"):
    return RuntimeProvider(
        user_id="report-owner",
        agent_role="report_agent",
        provider_id=provider_id,
        model_identifier=model_identifier,
        model=resolve_litellm_model(provider_id, model_identifier),
        endpoint_url=None,
        configuration={"temperature": 0.2, "max_tokens": 256},
        capabilities={name: "supported" for name in CAPABILITIES},
        unknown_required_capabilities=(),
        credential="unit-test-token",
    )


@pytest.fixture(autouse=True)
def assigned_report_provider(monkeypatch):
    runtime = _report_provider()
    monkeypatch.setattr(
        report_service,
        "_resolve_report_provider",
        lambda **_kwargs: runtime,
    )


def _analysis_inputs() -> dict:
    return {
        "data": {
            "n_rows": 80,
            "n_columns": 3,
            "missing_total": 2,
            "duplicate_rows": 1,
            "loading_metadata": {
                "original_row_count": 120,
                "loaded_row_count": 80,
                "sampling_applied": True,
                "sampling_method": "reservoir",
                "sampling_seed": 7,
                "chunk_size": 10,
            },
            "profile": {"warnings": ["The target distribution is imbalanced."]},
        },
        "eda": {"summary": {"important_findings": ["The target distribution is imbalanced."]}, "figures": {}},
        "operations": [],
        "training": {
            "best_model_name": "RandomForestClassifier",
            "best_score": 0.88,
            "cv_selection_score": 0.88,
            "selection_metric": "F1_Weighted",
            "metric": "F1_Weighted",
            "metric_names": ["Accuracy", "F1_Weighted"],
            "results": [
                {"model": "RandomForestClassifier", "Accuracy": 0.85, "F1_Weighted": 0.88},
                {"model": "LogisticRegression", "Accuracy": 0.80, "F1_Weighted": 0.82},
            ],
            "evaluation": {
                "available": True,
                "method": "stratified_holdout",
                "test_rows": 16,
                "test_size": 0.2,
                "random_state": 42,
                "metrics": {"Accuracy": 0.81, "F1_Weighted": 0.79},
            },
            "final_test_metrics": {"Accuracy": 0.81, "F1_Weighted": 0.79},
            "preprocessing_operations": [],
            "tuning_params": {},
            "best_model": object(),
        },
        "task_type": "classification",
        "target_column": "outcome",
    }


def _facts(**overrides) -> ReportFacts:
    args = _analysis_inputs()
    args.update(overrides)
    return build_report_facts(
        report_id="report-1",
        analysis_id="run-1",
        report_type="model_comparison",
        language="English",
        **args,
    )


def _outline(facts: ReportFacts | None = None) -> ReportOutline:
    refs = [
        "training.best_model",
        "training.cv_results",
        "training.holdout",
        "analysis.limitations",
    ]
    keys = ["executive_summary", "model_comparison", "evaluation", "limitations", "conclusion"]
    return ReportOutline(
        title="Model Comparison Report",
        sections=[
            OutlineSection(key=key, title=key.replace("_", " ").title(), purpose="Summarize recorded analysis evidence.", fact_refs=[refs[index % len(refs)]])
            for index, key in enumerate(keys)
        ],
    )


def _document(*, prose: str = "The section summarizes the recorded analysis evidence.") -> ReportDocument:
    evidence = {
        "executive_summary": ["training.best_model"],
        "model_comparison": ["training.cv_results"],
        "evaluation": ["training.holdout"],
        "limitations": ["analysis.limitations"],
        "conclusion": ["training.best_model"],
    }
    keys = ["executive_summary", "model_comparison", "evaluation", "limitations", "conclusion"]
    return ReportDocument(
        title="Model Comparison Report",
        subtitle="Evidence-based summary",
        sections=[
            ReportSection(
                key=key,
                title=key.replace("_", " ").title(),
                paragraphs=[prose],
                evidence_refs=evidence[key],
            )
            for key in keys
        ],
    )


def _mock_model(monkeypatch, *, invalid_documents: int = 0):
    facts = _facts()
    outline = _outline(facts)
    calls = {"outline": 0, "document": 0}
    def invoke_structured(**kwargs):
        assert kwargs["provider"].agent_role == "report_agent"
        schema = kwargs["response_schema"]
        if schema is ReportOutline:
            calls["outline"] += 1
            return outline
        calls["document"] += 1
        prose = "This result is 17." if calls["document"] <= invalid_documents else "The section summarizes the recorded analysis evidence."
        return _document(prose=prose)

    monkeypatch.setattr(report_model, "invoke_structured", invoke_structured)
    return calls


def _invoke_service(tmp_path, monkeypatch, *, invalid_documents: int = 0):
    _mock_model(monkeypatch, invalid_documents=invalid_documents)
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", True)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)

    from app.agents.report_agent import graph

    def fake_pdf(report_id, _html_path):
        path = tmp_path / f"{report_id}.pdf"
        path.write_bytes(b"%PDF-test")
        return {"status": "success", "path": str(path), "reason": None}

    monkeypatch.setattr(graph, "render_pdf", fake_pdf)
    args = _analysis_inputs()
    return generate_report(
        report_id="report-1",
        analysis_id="run-1",
        report_mode="ai",
        report_type="model_comparison",
        language="English",
        **args,
    )


def test_report_graph_compiles_with_conditional_validation_routes():
    graph = build_report_graph()
    node_names = set(graph.get_graph().nodes)

    assert {
        "build_report_context", "validate_report_facts", "plan_report",
        "write_report", "validate_report", "revise_report", "render_html",
        "render_pdf", "save_report", "report_validation_exhausted",
    } <= node_names


def test_facts_keep_source_loaded_cv_and_holdout_values_separate():
    facts = _facts()

    assert facts.dataset.source_rows == 120
    assert facts.dataset.loaded_rows == 80
    assert facts.dataset.sampling_applied is True
    assert facts.cv_results[0].metrics["F1_Weighted"] == pytest.approx(0.88)
    assert facts.holdout.metrics["F1_Weighted"] == pytest.approx(0.79)
    assert facts.best_model == "RandomForestClassifier"
    assert facts.target_column == "outcome"
    assert facts.task_type == "classification"
    assert validate_facts(facts).valid is True


def test_missing_metrics_remain_unavailable_and_holdout_is_not_inferred():
    args = _analysis_inputs()
    args["training"]["results"][0]["F1_Weighted"] = None
    args["training"]["evaluation"] = {"available": False, "metrics": {}}
    args["training"]["final_test_metrics"] = {"F1_Weighted": 0.99}
    facts = _facts(**args)

    assert facts.cv_results[0].metrics["F1_Weighted"] is None
    assert facts.holdout.available is False
    assert facts.holdout.metrics == {}


def test_inconsistent_sampling_facts_are_rejected():
    facts = _facts()
    broken = facts.model_dump(mode="python")
    broken["dataset"]["source_rows"] = 70

    result = validate_facts(broken)

    assert result.valid is False
    assert any("source rows" in error.lower() for error in result.errors)


def test_report_facts_and_html_include_only_recorded_feature_selection(tmp_path, monkeypatch):
    from app.agents.report_agent.html_renderer import render_html
    from app.agents.report_agent.graph import _authoring_facts

    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    args = _analysis_inputs()
    args["training"]["feature_selection"] = {
        "enabled": True,
        "method": "mutual_information",
        "configuration": {"top_k": 2, "min_features": 1},
        "fit_rows": 64,
        "original_source_features": 4,
        "input_features": 7,
        "retained_features": 2,
        "selected_features": [
            {"name": "num__signal", "source_feature": "signal", "score": 0.24, "rank": 1},
        ],
    }
    facts = _facts(**args)
    assert facts.feature_selection.enabled is True
    assert facts.feature_selection.method == "mutual_information"
    assert facts.feature_selection.selected_features[0].name == "num__signal"
    assert "feature_selection" not in _authoring_facts(facts)

    document = _document()
    document.sections.append(ReportSection(
        key="feature_selection",
        title="Training feature selection",
        paragraphs=["The recorded selector details are supplied by the backend."],
        evidence_refs=["training.feature_selection"],
    ))
    path = render_html("report-feature-selection", document, facts)
    html = path.read_text(encoding="utf-8")
    assert "mutual_information" in html
    assert "num__signal" in html
    assert "training rows only" in html
    assert "0.24" in html

    args["training"].pop("feature_selection")
    legacy_facts = _facts(**args)
    assert legacy_facts.feature_selection.enabled is False
    assert legacy_facts.feature_selection.available is False


def test_invalid_essential_facts_stop_before_model_invocation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", True)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    provider_call = Mock(side_effect=AssertionError("Invalid facts must not call a provider."))
    monkeypatch.setattr(report_model, "_invoke_provider", provider_call)
    args = _analysis_inputs()
    args["training"]["results"] = []

    result = generate_report(
        report_id="report-invalid", analysis_id="run-1", report_mode="ai", **args
    )

    assert result["status"] == "failed"
    assert result["error_code"] == "invalid_analysis_facts"
    assert "cross-validation" in result["message"].lower()
    provider_call.assert_not_called()


def test_outline_requires_report_type_sections_and_valid_fact_references():
    facts = _facts()
    invalid = ReportOutline(
        title="Report",
        sections=[
            OutlineSection(key="invented", title="Invented", purpose="No source.", fact_refs=["made.up"]),
        ] * 3,
    )

    result = validate_outline(invalid, facts)

    assert result.valid is False
    assert any("required sections" in error for error in result.errors)
    assert any("references facts" in error for error in result.errors)


def test_backend_reference_mapping_covers_every_supported_report_section():
    facts = _facts()
    supported_sections = {
        key
        for report in REPORT_SECTIONS.values()
        for key in report["required"] + report["optional"]
    }

    assert set(SECTION_EVIDENCE) == supported_sections
    for section_key in supported_sections:
        refs = evidence_refs_for_section(section_key, facts)
        assert refs
        assert set(refs) <= set(facts.evidence)


def test_optional_evidence_is_filtered_without_dropping_section_references():
    args = _analysis_inputs()
    args["data"]["loading_metadata"].pop("original_row_count")
    facts = _facts(**args)

    dataset_refs = evidence_refs_for_section("dataset", facts)
    comparison_refs = evidence_refs_for_section("model_comparison", facts)

    assert "dataset.source_rows" not in facts.evidence
    assert "registry.model" not in facts.evidence
    assert "dataset.source_rows" not in dataset_refs
    assert "registry.model" not in comparison_refs
    assert dataset_refs
    assert comparison_refs
    assert set(dataset_refs + comparison_refs) <= set(facts.evidence)


def test_graph_replaces_invalid_model_references_in_outline_and_document(monkeypatch):
    from app.agents.report_agent import graph as report_graph

    facts = _facts()
    invalid_refs = [
        "model_registry.model",
        "training.selection_metric",
        "holdout.metrics",
        "holdout.test_size",
        "dataset.missing_values",
    ]
    outline_payload = _outline(facts).model_dump(mode="python")
    for section in outline_payload["sections"]:
        section["fact_refs"] = invalid_refs
    generated_outline = ReportOutline.model_validate(outline_payload)

    document_payload = _document().model_dump(mode="python")
    for section in document_payload["sections"]:
        section["evidence_refs"] = invalid_refs
    generated_document = ReportDocument.model_validate(document_payload)

    def invoke_structured(*, response_schema, **_kwargs):
        return (
            generated_outline
            if response_schema is ReportOutline
            else generated_document
        )

    monkeypatch.setattr(report_model, "invoke_structured", invoke_structured)
    state = {"facts": facts.model_dump(mode="json")}

    planned = report_graph.plan_report(state)
    assert planned["status"] == "writing"
    outline = ReportOutline.model_validate(planned["outline"])
    assert validate_outline(outline, facts).valid
    assert all(
        set(section.fact_refs) <= set(facts.evidence)
        and not set(section.fact_refs).intersection(invalid_refs)
        for section in outline.sections
    )

    written = report_graph.write_report({**state, **planned})
    assert written["status"] == "validating_report"
    document = ReportDocument.model_validate(written["document"])
    assert validate_document(document, facts, outline).valid
    assert all(
        set(section.evidence_refs) <= set(facts.evidence)
        and not set(section.evidence_refs).intersection(invalid_refs)
        for section in document.sections
    )


def test_reference_assignment_preserves_strict_models_and_uses_empty_placeholders():
    facts = _facts()
    outline = ReportOutline.model_validate({
        **_outline(facts).model_dump(mode="python"),
        "sections": [
            {
                **section.model_dump(mode="python"),
                "fact_refs": [],
            }
            for section in _outline(facts).sections
        ],
    })
    document = ReportDocument.model_validate({
        **_document().model_dump(mode="python"),
        "sections": [
            {
                **section.model_dump(mode="python"),
                "evidence_refs": [],
            }
            for section in _document().sections
        ],
    })

    assigned_outline = assign_outline_evidence_refs(outline, facts)
    assigned_document = assign_document_evidence_refs(document, facts)

    assert validate_outline(assigned_outline, facts).valid
    assert validate_document(assigned_document, facts, assigned_outline).valid


def test_numeric_claims_and_unavailable_methods_are_rejected():
    facts = _facts()
    outline = _outline(facts)
    numeric_result = validate_document(_document(prose="The score equals 0.91."), facts, outline)
    assert numeric_result.valid is False
    assert any("numeric claims" in error for error in numeric_result.errors)

    facts_without_explainability = facts.model_copy(update={"explainability_available": False})
    explainability_document = _document(prose="SHAP proves the feature effect.")
    explainability_result = validate_document(
        explainability_document, facts_without_explainability, outline
    )
    assert any("explainability" in error.lower() for error in explainability_result.errors)


def test_missing_preprocessing_metadata_is_not_invented():
    facts = _facts()
    result = validate_document(
        _document(prose="Missing values were imputed before model fitting."),
        facts,
        _outline(facts),
    )

    assert any("preprocessing" in error.lower() for error in result.errors)


def test_graph_runs_outline_write_validation_html_and_pdf_with_mocked_model(tmp_path, monkeypatch):
    calls = _mock_model(monkeypatch)
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", True)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    from app.agents.report_agent import graph

    def fake_pdf(report_id, _html_path):
        path = tmp_path / f"{report_id}.pdf"
        path.write_bytes(b"%PDF-test")
        return {"status": "success", "path": str(path), "reason": None}

    monkeypatch.setattr(graph, "render_pdf", fake_pdf)
    args = _analysis_inputs()
    result = generate_report(
        report_id="report-valid", analysis_id="run-valid",
        report_mode="ai", report_type="model_comparison", language="French", **args,
    )

    assert calls == {"outline": 1, "document": 1}
    assert result["status"] == "success"
    assert result["validation_status"] == "passed"
    assert result["pdf_status"] == "success"
    assert Path(result["html_path"]).is_file()
    assert Path(result["pdf_path"]).read_bytes().startswith(b"%PDF")
    metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
    assert metadata["language"] == "French"
    assert metadata["provider"] == "groq"
    assert "token" not in json.dumps(metadata).lower()


def test_graph_revises_at_most_twice_then_returns_controlled_failure(tmp_path, monkeypatch):
    calls = _mock_model(monkeypatch, invalid_documents=MAX_REPORT_REVISIONS + 1)
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", True)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    from app.agents.report_agent import graph

    monkeypatch.setattr(
        graph,
        "render_pdf",
        lambda *_args: pytest.fail("Invalid report content must not render."),
    )
    args = _analysis_inputs()
    result = generate_report(
        report_id="report-retries", analysis_id="run-1",
        report_mode="ai", report_type="model_comparison", **args,
    )

    assert calls["document"] == MAX_REPORT_REVISIONS + 1
    assert result["revision_count"] == MAX_REPORT_REVISIONS
    assert result["status"] == "failed"
    assert result["validation_status"] == "failed"
    assert result["error_code"] == "report_validation_failed"
    assert not (tmp_path / "report-retries.pdf").exists()


def test_report_html_escapes_untrusted_text_and_uses_no_external_resources(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    facts = _facts()
    document = _document(prose="User supplied text: <script>alert(1)</script>")

    html_path = render_html("safe-report", document, facts)
    html = html_path.read_text(encoding="utf-8")

    assert "&lt;script&gt;" in html
    assert "<script>" not in html
    assert "https://" not in html
    assert "<iframe" not in html
    assert "counter(page)" in html
    assert "Contents" in html


def test_figures_are_whitelisted_pngs_and_staged_inside_report_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    png = b"\x89PNG\r\n\x1a\nsynthetic"
    encoded = base64.b64encode(png).decode("ascii")

    paths = stage_figures(
        "figures-1",
        {"feature_importance": encoded, "untrusted": encoded, "missing": "not-base64"},
    )

    assert set(paths) == {"feature_importance"}
    assert Path(paths["feature_importance"]).read_bytes() == png
    assert Path(paths["feature_importance"]).is_relative_to(tmp_path)


def test_pdf_renderer_success_and_unavailable_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    html_path = tmp_path / "pdf-check.html"
    html_path.write_text("<html><body>Report</body></html>", encoding="utf-8")
    executable = tmp_path / "chromium.exe"
    executable.write_bytes(b"test")

    class Page:
        def set_default_timeout(self, _value):
            pass

        def set_content(self, *_args, **_kwargs):
            pass

        def pdf(self, *, path, **_kwargs):
            Path(path).write_bytes(b"%PDF-test")

    class Browser:
        def new_page(self):
            return Page()

        def close(self):
            pass

    class Chromium:
        executable_path = str(executable)

        def launch(self, **_kwargs):
            return Browser()

    class Playwright:
        chromium = Chromium()

    class Manager:
        def __enter__(self):
            return Playwright()

        def __exit__(self, *_args):
            return False

    import playwright.sync_api

    monkeypatch.setattr(playwright.sync_api, "sync_playwright", lambda: Manager())
    success = render_pdf("pdf-check", html_path)
    assert success["status"] == "success"
    assert Path(success["path"]).read_bytes().startswith(b"%PDF")

    class MissingChromium:
        executable_path = str(tmp_path / "missing-chromium.exe")

    Playwright.chromium = MissingChromium()
    unavailable = render_pdf("pdf-unavailable", html_path)
    assert unavailable == {"status": "unavailable", "path": None, "reason": "chromium_not_installed"}
    assert not (tmp_path / "pdf-unavailable.pdf").exists()


def test_report_model_uses_invocation_provider_and_suppresses_secret_errors(monkeypatch, caplog):
    runtime = _report_provider(provider_id="openai", model_identifier="gpt-report-a")
    captured = {}

    def fail(selected_provider, **kwargs):
        captured["provider"] = selected_provider
        captured.update(kwargs)
        raise ProviderRuntimeError(
            "The selected provider rejected the saved credential.",
            code="provider_authentication_failed",
            status_code=401,
        )

    monkeypatch.setattr(report_model, "_invoke_provider", fail)
    with caplog.at_level("WARNING"):
        with pytest.raises(report_model.ReportProviderError) as error:
            report_model.invoke_structured(
                system_prompt="system", user_prompt="user",
                response_schema=ReportOutline, provider=runtime,
            )

    assert captured["provider"] is runtime
    assert captured["response_format"]["type"] == "json_schema"
    assert runtime.model == "openai/gpt-report-a"
    assert runtime.credential not in caplog.text
    assert runtime.credential not in str(error.value)
    assert error.value.error_code == "report_provider_authentication_failed"


def test_report_model_mapping_is_profile_scoped():
    groq = _report_provider()
    anthropic = _report_provider(provider_id="anthropic", model_identifier="claude-test")
    assert report_model.resolve_report_model(groq) == "groq/openai/gpt-oss-20b"
    assert report_model.resolve_report_model(anthropic) == "anthropic/claude-test"
    with pytest.raises(report_model.ReportAgentConfigurationError):
        report_model.resolve_report_model(None)


def test_report_provider_runtime_errors_remain_actionable(monkeypatch):
    runtime = _report_provider()

    def fail(_provider, **_kwargs):
        raise ProviderRuntimeError(
            "The selected model does not support JSON schema. Test its capabilities.",
            code="incompatible_provider_capabilities",
        )

    monkeypatch.setattr(report_model, "_invoke_provider", fail)
    with pytest.raises(report_model.ReportProviderError, match="Test its capabilities") as caught:
        report_model.invoke_structured(
            system_prompt="system", user_prompt="user",
            response_schema=ReportOutline, provider=runtime,
        )
    assert caught.value.error_code == "report_incompatible_provider_capabilities"


def test_strict_schema_closes_objects_and_requires_every_property():
    schema = report_model._strict_json_schema(ReportDocument.model_json_schema())
    allowed = report_model._STRICT_SCHEMA_KEYS | {"required", "additionalProperties"}

    def walk(node):
        if isinstance(node, dict):
            assert set(node) <= allowed
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert node["required"] == list(node["properties"])
            for value in node.get("properties", {}).values():
                walk(value)
            for value in node.get("$defs", {}).values():
                walk(value)
            if "items" in node:
                walk(node["items"])
            for value in node.get("anyOf", []):
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    assert schema["properties"]["subtitle"]["anyOf"][-1] == {"type": "null"}


@pytest.mark.parametrize(
    ("choices", "expected_code"),
    [
        ([], "report_empty_response"),
        ([SimpleNamespace(message=SimpleNamespace(content=""))], "report_empty_response"),
        ([SimpleNamespace(message=SimpleNamespace(content="not-json"))], "report_malformed_json"),
        ([SimpleNamespace(message=SimpleNamespace(content="{}"))], "report_schema_validation_failed"),
    ],
)
def test_incomplete_or_invalid_structured_responses_fail_safely(
    monkeypatch, choices, expected_code
):
    monkeypatch.setattr(
        report_model,
        "_invoke_provider",
        lambda _provider, **_kwargs: SimpleNamespace(choices=choices),
    )

    with pytest.raises(report_model.ReportProviderError) as caught:
        report_model.invoke_structured(
            system_prompt="system", user_prompt="user", response_schema=ReportOutline,
            provider=_report_provider(),
        )

    assert caught.value.error_code == expected_code


def test_missing_report_assignment_is_lazy_and_application_import_still_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", True)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    env = os.environ.copy()
    env.update({
        "REPORT_AGENT_ENABLED": "true",
        "KAGGLE_CONFIG_DIR": str(tmp_path / "empty-kaggle-config"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    })
    for name in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        env.pop(name, None)
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            "from app.main import app; assert app.title == 'AutoML Agent API'",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    provider_call = Mock(side_effect=AssertionError("Missing assignment must not call a provider."))
    monkeypatch.setattr(report_model, "_invoke_provider", provider_call)
    monkeypatch.setattr(
        report_service,
        "_resolve_report_provider",
        lambda **_kwargs: (_ for _ in ()).throw(ProviderRuntimeError(
            "Configure and test a provider for the Report Agent in AI Provider Settings.",
            code="provider_assignment_required",
        )),
    )
    args = _analysis_inputs()

    result = generate_report(
        report_id="no-key", analysis_id="run-1", report_mode="ai",
        report_type="model_comparison", **args
    )

    assert result["status"] == "failed"
    assert result["error_code"] == "report_provider_assignment_required"
    assert "AI Provider Settings" in result["message"]
    provider_call.assert_not_called()

def test_selected_provider_receives_strict_schema_and_pydantic_validates_response(monkeypatch):
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            "title": "Test outline",
            "sections": [
                {"key": "one", "title": "One", "purpose": "Purpose", "fact_refs": ["known"]},
                {"key": "two", "title": "Two", "purpose": "Purpose", "fact_refs": ["known"]},
                {"key": "three", "title": "Three", "purpose": "Purpose", "fact_refs": ["known"]},
            ],
        })))]
    )
    captured = {}

    def fake_completion(provider, **kwargs):
        captured["provider"] = provider
        captured.update(kwargs)
        return response

    runtime = _report_provider(provider_id="openai", model_identifier="gpt-report")
    monkeypatch.setattr(report_model, "_invoke_provider", fake_completion)

    outline = report_model.invoke_structured(
        system_prompt="system", user_prompt="user", response_schema=ReportOutline,
        provider=runtime,
    )

    assert isinstance(outline, ReportOutline)
    response_format = captured["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["type"] == "object"
    assert captured["provider"] is runtime
    assert "api_key" not in captured
    assert "model" not in captured
    assert "tools" not in captured


def test_standard_mode_works_when_agent_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", False)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)

    def fake_legacy(**kwargs):
        path = tmp_path / f"{kwargs['task_id']}.pdf"
        path.write_bytes(b"%PDF-legacy")
        return path

    legacy = importlib.import_module("app.core.report_generator")
    monkeypatch.setattr(legacy, "generate_report", fake_legacy)
    args = _analysis_inputs()

    result = generate_report(report_id="standard-report", report_mode="standard", **args)

    assert result["status"] == "success"
    assert result["provider"] is None
    assert result["report_mode"] == "standard"
    assert result["generator"] == "standard_report_generator"
    assert result["pdf_status"] == "success"
    metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
    assert metadata["provider"] is None
    assert metadata["report_mode"] == "standard"


def test_standard_mode_never_resolves_provider_when_agent_is_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", True)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    legacy = importlib.import_module("app.core.report_generator")
    captured = {}

    def fake_standard(**kwargs):
        captured.update(kwargs)
        path = tmp_path / f"{kwargs['task_id']}.pdf"
        path.write_bytes(b"%PDF-standard")
        return path

    monkeypatch.setattr(legacy, "generate_report", fake_standard)
    monkeypatch.setattr(
        report_service,
        "_resolve_report_provider",
        Mock(side_effect=AssertionError("Standard mode must not resolve an AI provider.")),
    )
    args = _analysis_inputs()
    args["training"] = {}
    args["task_type"] = "unknown"

    result = generate_report(
        report_id="no-provider", report_mode="standard", **args
    )

    assert result["status"] == "success"
    assert result["report_mode"] == "standard"
    assert result["generator"] == "standard_report_generator"
    assert captured["training"] == {}


def test_same_session_reports_use_unique_storage_ids_without_changing_report_identity(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    legacy = importlib.import_module("app.core.report_generator")
    generated_task_ids = []

    def fake_standard(**kwargs):
        task_id = kwargs["task_id"]
        generated_task_ids.append(task_id)
        path = tmp_path / f"{task_id}.pdf"
        path.write_bytes(b"%PDF-unique")
        return path

    monkeypatch.setattr(legacy, "generate_report", fake_standard)
    args = _analysis_inputs()
    first = generate_report(
        report_id="same-session",
        storage_id="report-storage-run-one",
        analysis_id="run-one",
        report_mode="standard",
        **args,
    )
    second = generate_report(
        report_id="same-session",
        storage_id="report-storage-run-two",
        analysis_id="run-two",
        report_mode="standard",
        **args,
    )

    assert generated_task_ids == ["report-storage-run-one", "report-storage-run-two"]
    assert first["pdf_path"] != second["pdf_path"]
    assert Path(first["pdf_path"]).is_file() and Path(second["pdf_path"]).is_file()
    assert first["metadata_path"] != second["metadata_path"]
    assert json.loads(Path(first["metadata_path"]).read_text())["report_id"] == "same-session"
    assert json.loads(Path(second["metadata_path"]).read_text())["report_id"] == "same-session"


def test_standard_mode_returns_failure_when_pdf_generation_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    legacy = importlib.import_module("app.core.report_generator")
    monkeypatch.setattr(
        legacy,
        "generate_report",
        Mock(side_effect=NotImplementedError("subprocess loop unavailable")),
    )

    result = generate_report(
        report_id="standard-render-failure", report_mode="standard", **_analysis_inputs()
    )

    assert result["status"] == "failed"
    assert result["error_code"] == "standard_report_failed"
    assert result["pdf_status"] == "failed"
    assert result["pdf_path"] is None
    metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
    assert metadata["generation_status"] == "failed"
    assert metadata["pdf_path"] is None


@pytest.mark.parametrize("pdf_bytes", [b"", b"not a PDF"])
def test_standard_mode_rejects_empty_or_invalid_pdf(tmp_path, monkeypatch, pdf_bytes):
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    legacy = importlib.import_module("app.core.report_generator")

    def fake_legacy(**kwargs):
        path = tmp_path / f"{kwargs['task_id']}.pdf"
        path.write_bytes(pdf_bytes)
        return path

    monkeypatch.setattr(legacy, "generate_report", fake_legacy)

    result = generate_report(
        report_id="standard-invalid-pdf", report_mode="standard", **_analysis_inputs()
    )

    assert result["status"] == "failed"
    assert result["pdf_status"] == "failed"
    assert result["pdf_path"] is None


def test_standard_generator_renders_eda_report_without_training(tmp_path, monkeypatch):
    generator = importlib.import_module("app.core.report_generator")
    rendered = {}

    def render_pdf(html, path):
        rendered["html"] = html
        Path(path).write_bytes(b"%PDF-EDA-only")

    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(generator, "_render_pdf_in_worker", render_pdf)

    path = generator.generate_report(
        task_id="eda-only",
        data={
            "n_rows": 3,
            "n_columns": 2,
            "columns": ["feature", "target"],
            "missing_total": 0,
            "duplicate_rows": 0,
        },
        eda={},
        operations=[],
        training={},
        task_type="unknown",
        target_column="",
    )

    assert path.is_file()
    assert path.read_bytes().startswith(b"%PDF-")
    assert "N/A" in rendered["html"]
    assert "No cross-validation comparison results were supplied" in rendered["html"]


def test_ai_mode_does_not_fall_back_to_standard_when_agent_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REPORT_AGENT_ENABLED", False)
    monkeypatch.setattr(settings, "REPORT_DIR", tmp_path)
    legacy = importlib.import_module("app.core.report_generator")
    monkeypatch.setattr(
        legacy,
        "generate_report",
        Mock(side_effect=AssertionError("AI failure must not trigger standard generation.")),
    )

    result = generate_report(
        report_id="ai-disabled", report_mode="ai", **_analysis_inputs()
    )

    assert result["status"] == "failed"
    assert result["report_mode"] == "ai"
    assert result["error_code"] == "report_agent_disabled"


def test_unexpected_report_failure_is_separate_from_analysis_result(monkeypatch):
    from app.agents.report_agent import service

    monkeypatch.setattr(service, "generate_report", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("private")))

    result = generate_report_safely(report_id="r-1", analysis_id="a-1")

    assert result["status"] == "failed"
    assert result["error_code"] == "report_service_failed"
    assert "private" not in result["message"]


def test_graph_state_is_compact_and_does_not_include_dataset_or_model_objects():
    from app.agents.report_agent.service import _compact_analysis_inputs

    args = _analysis_inputs()
    args["data"]["sample_rows"] = [{"sensitive": "row"}]
    compact = _compact_analysis_inputs(
        data=args["data"], eda=args["eda"], operations=args["operations"],
        training=args["training"], task_type=args["task_type"],
        target_column=args["target_column"], chart_paths={"target": "C:/reports/chart.png"},
        experiment={}, model_registry={},
    )

    assert "sample_rows" not in compact["data"]
    assert "best_model" not in compact["training"]
    assert compact["figures"] == {"target": True}
    assert compact["training"]["results"] == args["training"]["results"]


def test_sampled_report_facts_include_explicit_limitation():
    facts = _facts()

    assert any("loaded sample" in limitation for limitation in facts.limitations)

