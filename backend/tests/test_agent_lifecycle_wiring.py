"""C1 regression: the five lifecycle/guidance Agent tools are reachable.

inspect_dataset_versions / get_dataset_import_status are shared by
tabular and image sessions; analyze_image_errors /
image_resume_guidance / image_export_readiness are image-only and
read-only (resume/export still need explicit user action outside chat).
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.pipeline_agent import executor
from app.agents.pipeline_agent.planning import prepare_request_plan
from app.db import crud
from app.db.base import Base
from app.db.models import DatasetImportJob, User


@pytest.mark.parametrize("modality,message,intent,tool", [
    ("tabular", "Show the dataset versions and lineage",
     "dataset_versions", "inspect_dataset_versions"),
    ("tabular", "اعرض إصدارات البيانات وسجل الإصدارات",
     "dataset_versions", "inspect_dataset_versions"),
    ("image", "Show dataset versions",
     "dataset_versions", "inspect_dataset_versions"),
    ("image", "ما هي إصدارات البيانات؟",
     "dataset_versions", "inspect_dataset_versions"),
    ("tabular", "What is the status of my Kaggle import job?",
     "import_status", "get_dataset_import_status"),
    ("tabular", "ما هي حالة الاستيراد؟",
     "import_status", "get_dataset_import_status"),
    ("image", "Show my asynchronous import jobs",
     "import_status", "get_dataset_import_status"),
    ("image", "اعرض مهام الاستيراد وتقدم الاستيراد",
     "import_status", "get_dataset_import_status"),
    ("image", "Analyze the image errors and false positives",
     "image_errors", "analyze_image_errors"),
    ("image", "حلل أخطاء الصور والصور الخاطئة",
     "image_errors", "analyze_image_errors"),
    ("image", "Can I resume the interrupted training?",
     "image_resume", "image_resume_guidance"),
    ("image", "هل يمكن استئناف التدريب المتوقف؟",
     "image_resume", "image_resume_guidance"),
    ("image", "Is the model ready to export to ONNX?",
     "image_export", "image_export_readiness"),
    ("image", "ما هي جاهزية التصدير إلى ONNX؟",
     "image_export", "image_export_readiness"),
])
def test_lifecycle_intents_wired_arabic_and_english(modality, message, intent, tool):
    plan = prepare_request_plan(
        session_id="s", user_message=message, modality=modality,
        current_target="churn",
    )
    assert plan.intent == intent
    assert plan.allowed_tools == frozenset({tool})
    assert plan.execution_order == (tool,)
    # Read-only guidance never authorizes expensive execution.
    assert plan.requires_expensive_execution is False
    assert not (plan.allowed_tools & {
        "train_models", "start_image_training", "rerun_pipeline",
        "load_from_kaggle", "propose_image_training_plan",
    })


def test_guidance_does_not_weaken_approval_gates_or_execution_intents():
    # Resume/export guidance keeps the explicit-action requirement.
    for message in ("Can I resume training?", "ONNX export readiness?"):
        plan = prepare_request_plan(
            session_id="s", user_message=message, modality="image",
        )
        assert any("explicit user action" in item for item in plan.missing_information)
    # Real execution intents are unchanged.
    train = prepare_request_plan(
        session_id="s", user_message="Train an image classifier", modality="image",
    )
    assert train.intent == "propose_image_training"
    assert "start_image_training" not in train.allowed_tools
    kaggle = prepare_request_plan(
        session_id="s", user_message="Import a dataset from Kaggle",
        modality="tabular",
    )
    assert kaggle.intent == "load_kaggle_dataset"
    # Denial wins over guidance wiring.
    denied = prepare_request_plan(
        session_id="s", modality="image",
        user_message="Do not resume training, just show the results",
    )
    assert "image_resume_guidance" not in denied.allowed_tools
    denied_versions = prepare_request_plan(
        session_id="s", modality="tabular", current_target="churn",
        user_message="Do not show dataset versions, train a model",
    )
    assert "inspect_dataset_versions" not in denied_versions.allowed_tools
    assert denied_versions.intent == "train_models"


def _store():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="owner@example.test", hashed_password="x")
        other = User(email="other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        return factory, str(owner.id), str(other.id)


def test_shared_tools_execute_for_tabular_and_enforce_ownership():
    factory, owner_id, other_id = _store()
    with factory() as db:
        tabular = crud.create_session(
            db, user_id=owner_id, name="tab", modality="tabular",
            source_type="upload", source_path="/tmp/a.csv",
            dataset_meta={"rows": 3},
        )
        db.add(DatasetImportJob(
            user_id=owner_id, modality="tabular", source_kind="url",
            status="running", progress_percent=40,
            request_json={"name": "tab-import"},
        ))
        db.commit()

        versions = executor.execute_tool(
            str(tabular.id), "inspect_dataset_versions", {}, db,
            user_id=owner_id,
        )
        assert versions["ok"] is True
        assert versions["versions"]
        assert versions["versions"][0]["modality"] == "tabular"

        imports = executor.execute_tool(
            str(tabular.id), "get_dataset_import_status", {}, db,
            user_id=owner_id,
        )
        assert imports["ok"] is True
        assert imports["import_jobs"][0]["status"] == "running"
        assert imports["import_jobs"][0]["modality"] == "tabular"

        # Ownership is still enforced for the shared tools.
        for tool in ("inspect_dataset_versions", "get_dataset_import_status"):
            denied = executor.execute_tool(
                str(tabular.id), tool, {}, db, user_id=other_id,
            )
            assert denied["ok"] is False

        # Image-only guidance still refuses a tabular session.
        for tool in (
            "analyze_image_errors", "image_resume_guidance",
            "image_export_readiness",
        ):
            refused = executor.execute_tool(
                str(tabular.id), tool, {}, db, user_id=owner_id,
            )
            assert refused["ok"] is False
