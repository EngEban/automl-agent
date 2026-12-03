"""Backend-owned section-to-evidence reference assignment."""
from __future__ import annotations

from app.agents.report_agent.schemas import (
    ReportDocument,
    ReportFacts,
    ReportOutline,
)

SECTION_EVIDENCE: dict[str, tuple[str, ...]] = {
    "executive_summary": (
        "training.best_model",
        "training.cv_results",
        "training.holdout",
        "analysis.limitations",
    ),
    "dataset": (
        "dataset.loaded_rows",
        "dataset.source_rows",
        "dataset.profile_findings",
    ),
    "data_quality": ("dataset.profile_findings",),
    "methodology": (
        "training.best_model",
        "training.cv_results",
        "preprocessing.operations",
    ),
    "model_comparison": (
        "training.best_model",
        "training.cv_results",
        "registry.model",
    ),
    "evaluation": ("training.holdout", "training.cv_results"),
    "preprocessing": ("preprocessing.operations",),
    "limitations": ("analysis.limitations", "training.holdout"),
    "explainability": ("explainability.outputs",),
    "conclusion": (
        "training.best_model",
        "training.cv_results",
        "training.holdout",
        "analysis.limitations",
    ),
    "recommendations": (
        "training.best_model",
        "training.cv_results",
        "training.holdout",
        "analysis.limitations",
        "preprocessing.operations",
        "dataset.profile_findings",
        "explainability.outputs",
    ),
    "outcomes": (
        "training.best_model",
        "training.cv_results",
        "training.holdout",
    ),
}


def evidence_refs_for_section(section_key: str, facts: ReportFacts) -> list[str]:
    available = facts.evidence
    return [
        ref for ref in SECTION_EVIDENCE.get(section_key, ())
        if ref in available
    ][:12]


def assign_outline_evidence_refs(
    outline: ReportOutline,
    facts: ReportFacts,
) -> ReportOutline:
    payload = outline.model_dump(mode="python")
    for section in payload["sections"]:
        section["fact_refs"] = evidence_refs_for_section(section["key"], facts)
    return ReportOutline.model_validate(payload)


def assign_document_evidence_refs(
    document: ReportDocument,
    facts: ReportFacts,
) -> ReportDocument:
    payload = document.model_dump(mode="python")
    for section in payload["sections"]:
        section["evidence_refs"] = evidence_refs_for_section(section["key"], facts)
    return ReportDocument.model_validate(payload)
