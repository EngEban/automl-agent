"""Phase 10: unified Agent image tools, permissions, and confirmation.

The same Pipeline Agent serves tabular and image sessions.  Training is
proposal-first: a chat request only enables proposing a plan, and
starting requires the durable owner-approved plan.  No tool uploads
externally, registers, or deletes a model.
"""
from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.pipeline_agent import executor
from app.agents.pipeline_agent.planning import prepare_request_plan
from app.agents.pipeline_agent.tools import (
    get_tool_schemas,
    validate_tool_arguments,
    validate_tool_registry,
)
from app.config.settings import settings
from app.db import crud
from app.db.base import Base
from app.db.models import AnalysisPlan, AnalysisRun, Session as SessionModel, User
from app.services import image_dataset_service as image_service
from app.services import image_run_service, session_service
from app.services.image_agent_service import (
    ImageAgentError,
    build_plan_config,
    inspect_image_dataset,
    recommend_image_config,
    start_approved_image_training,
)

IMAGE_TOOLS = {
    "inspect_image_dataset", "recommend_image_config",
    "propose_image_training_plan", "start_image_training",
    "get_image_training_status", "explain_image_results",
    "list_image_models", "image_prediction_help", "generate_image_notebook",
}


def _image_bytes(color, size=(48, 48)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        owner = User(email="agent-owner@example.test", hashed_password="x")
        other = User(email="agent-other@example.test", hashed_password="x")
        db.add_all([owner, other])
        db.commit()
        owner_id, other_id = owner.id, other.id
    storage = tmp_path / "storage"
    sessions = storage / "sessions"
    sessions.mkdir(parents=True)
    monkeypatch.setattr(settings, "STORAGE_DIR", storage)
    monkeypatch.setattr(settings, "MODEL_DIR", storage / "models")
    monkeypatch.setattr(settings, "REPORT_DIR", storage / "reports")
    monkeypatch.setattr(session_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(image_run_service, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(executor, "SESSIONS_DIR", sessions)
    # Imbalanced: 12 cats, 3 dogs (4:1), one cross-class duplicate.
    entries = {}
    for index in range(12):
        entries[f"cats/cat{index}.png"] = _image_bytes((200 - index * 10, 30, 30))
    for index in range(3):
        entries[f"dogs/dog{index}.png"] = _image_bytes((30, 30, 200 - index * 40))
    entries["dogs/cat-copy.png"] = entries["cats/cat0.png"]
    archive = tmp_path / "pets.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    with factory() as db:
        session = image_service.create_image_session_from_zip(
            db, user_id=owner_id, name="pets",
            archive_path=archive, original_filename="pets.zip",
        )
        session_id = session.id
        tabular = crud.create_session(
            db, user_id=owner_id, name="table", modality="tabular",
            source_type="csv", source_path="t.csv", status="completed",
            dataset_meta={},
        )
        tabular_id = tabular.id
    return SimpleNamespace(
        factory=factory, owner_id=owner_id, other_id=other_id,
        session_id=session_id, tabular_id=tabular_id, tmp=tmp_path,
    )


def _agent_run(store, session_id=None):
    with store.factory() as db:
        run = crud.create_run(
            db, session_id=session_id or store.session_id,
            requested_by=store.owner_id, status="running",
            config_json={"execution_kind": "agent"},
        )
        return run.id


# --- planning: modality recognition, Arabic + English -------------------

@pytest.mark.parametrize("message,intent", [
    ("Inspect the image dataset and class distribution", "inspect_image_dataset"),
    ("افحص توزيع الفئات في صور الداتا", "inspect_image_dataset"),
    ("Recommend an architecture for these images", "recommend_image_config"),
    ("اقترح معمارية مناسبة لتصنيف الصور", "recommend_image_config"),
    ("Train an image classifier on this dataset", "propose_image_training"),
    ("درّب نموذج تصنيف صور على هذه البيانات", "propose_image_training"),
    ("صنّف الصور", "propose_image_training"),
    ("What is the training status?", "image_training_status"),
    ("ما هي حالة التدريب؟", "image_training_status"),
    ("Explain the results and confusion matrix", "explain_image_results"),
    ("اشرح النتائج ومصفوفة الارتباك", "explain_image_results"),
    ("Show the registered models", "list_image_models"),
    ("اعرض النماذج المسجلة", "list_image_models"),
    ("How do I predict a new image?", "image_prediction_help"),
    ("Generate a notebook for Colab", "generate_image_notebook"),
    ("ولّد دفتر كولاب", "generate_image_notebook"),
])
def test_image_intents_arabic_and_english(message, intent):
    plan = prepare_request_plan(
        session_id="s", user_message=message, modality="image"
    )
    assert plan.intent == intent
    assert plan.modality == "image"
    assert plan.task_type == "image_classification"
    # A chat message alone never enables starting training.
    assert "start_image_training" not in plan.allowed_tools
    assert not (plan.allowed_tools & {"train_models", "inspect_dataset"})


def test_image_training_requires_confirmation_and_denial_wins():
    plan = prepare_request_plan(
        session_id="s", modality="image",
        user_message="Train an image model now, no need to ask",
    )
    assert plan.intent == "propose_image_training"
    assert plan.requires_expensive_execution is False
    assert any("approval" in item for item in plan.missing_information)

    denied = prepare_request_plan(
        session_id="s", modality="image",
        user_message="Do not train an image model, just inspect the classes",
    )
    assert "propose_image_training_plan" not in denied.allowed_tools
    assert "start_image_training" not in denied.allowed_tools

    how_to = prepare_request_plan(
        session_id="s", modality="image",
        user_message="How do I train an image classifier?",
    )
    assert "propose_image_training_plan" not in how_to.allowed_tools or (
        how_to.intent == "recommend_image_config"
    )

    approved = prepare_request_plan(
        session_id="s", modality="image",
        user_message="Execute the approved analysis plan.",
        approved_image_training=True,
    )
    assert approved.intent == "start_image_training"
    assert approved.requires_expensive_execution is True


def test_tabular_planning_unchanged_by_image_tools():
    plan = prepare_request_plan(
        session_id="s", user_message="Train a model to predict churn",
        current_target="churn",
    )
    assert plan.modality == "tabular"
    assert plan.intent == "train_models"
    assert not (plan.allowed_tools & IMAGE_TOOLS)


def test_tool_registry_and_argument_validation():
    validate_tool_registry()
    names = {t["function"]["name"] for t in get_tool_schemas()}
    assert IMAGE_TOOLS <= names
    assert validate_tool_arguments(
        "propose_image_training_plan", {"architecture": "resnet18", "epochs": 5}
    ) == {"architecture": "resnet18", "epochs": 5}
    with pytest.raises(Exception):
        validate_tool_arguments(
            "propose_image_training_plan", {"pretrained": True}
        )
    with pytest.raises(Exception):
        validate_tool_arguments("start_image_training", {"epochs": 5})


# --- inspect / recommend -------------------------------------------------

def test_inspect_reports_distribution_and_quality(store):
    with store.factory() as db:
        session = crud.get_session(db, store.session_id)
        result = inspect_image_dataset(session)
    assert result["total_images"] == 16
    distribution = {d["class_name"]: d["count"] for d in result["class_distribution"]}
    assert distribution == {"cats": 12, "dogs": 4}
    codes = {issue["code"] for issue in result["quality_issues"]}
    assert "imbalance" in codes
    assert "cross_class_duplicates" in codes
    assert result["ready_to_train"] is True


def test_recommendation_is_deterministic_and_no_silent_pretrained(store):
    with store.factory() as db:
        session = crud.get_session(db, store.session_id)
        balanced = recommend_image_config(session)
        speed = recommend_image_config(session, "speed")
        accuracy = recommend_image_config(session, "accuracy")
    assert balanced["recommended_config"]["architecture"] == "mobilenet_v3_small"
    assert balanced["recommended_config"]["class_weighting"] == "balanced"
    assert balanced["recommended_config"]["pretrained"] is False
    assert speed["recommended_config"]["image_size"] <= 160
    assert accuracy["recommended_config"]["architecture"] == "efficientnet_b0"
    assert balanced["requires_confirmation"] is True
    with pytest.raises(ImageAgentError):
        with store.factory() as db:
            recommend_image_config(crud.get_session(db, store.session_id), "magic")


def test_plan_config_overrides_are_allowlisted_and_bounded(store):
    with store.factory() as db:
        session = crud.get_session(db, store.session_id)
        config = build_plan_config(
            session, {"architecture": "resnet18", "epochs": 3, "image_size": 96}
        )
        assert config.architecture == "resnet18"
        assert config.class_names == ["cats", "dogs"]
        assert config.dataset_fingerprint
        with pytest.raises(ImageAgentError):
            build_plan_config(session, {"pretrained": True})
        with pytest.raises(ImageAgentError):
            build_plan_config(session, {"epochs": 999})


# --- executor tools, ownership, modality guards --------------------------

def test_executor_image_tools_and_guards(store):
    run_id = _agent_run(store)
    with store.factory() as db:
        ok = executor.execute_tool(
            store.session_id, "inspect_image_dataset", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert ok["ok"] and ok["total_images"] == 16

        tabular_tool = executor.execute_tool(
            store.session_id, "inspect_dataset", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert not tabular_tool["ok"]
        assert "image" in tabular_tool["error"]

        other_user = executor.execute_tool(
            store.session_id, "inspect_image_dataset", {}, db,
            run_id=run_id, user_id=store.other_id,
        )
        assert not other_user["ok"]

        image_on_tabular = executor.execute_tool(
            store.tabular_id, "inspect_image_dataset", {}, db,
            user_id=store.owner_id,
        )
        assert not image_on_tabular["ok"]

        status = executor.execute_tool(
            store.session_id, "get_image_training_status", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert status["ok"] and status["status"] == "not_started"

        results = executor.execute_tool(
            store.session_id, "explain_image_results", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert results["ok"] and results["status"] == "no_model"

        models = executor.execute_tool(
            store.session_id, "list_image_models", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert models["ok"] and models["models"] == []

        help_result = executor.execute_tool(
            store.session_id, "image_prediction_help", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert help_result["ok"] and help_result["ready_model_count"] == 0

        notebook = executor.execute_tool(
            store.session_id, "generate_image_notebook", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert not notebook["ok"]  # no completed run; nothing invented


def test_propose_then_start_only_after_explicit_approval(store):
    run_id = _agent_run(store)
    dispatched: list[str] = []
    with store.factory() as db:
        # Starting without any plan is refused.
        refused = executor.execute_tool(
            store.session_id, "start_image_training", {}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert not refused["ok"]
        assert "approval" in refused["error"]

        proposed = executor.execute_tool(
            store.session_id, "propose_image_training_plan",
            {"epochs": 2, "image_size": 64}, db,
            run_id=run_id, user_id=store.owner_id,
        )
        assert proposed["ok"] and proposed["status"] == "awaiting_approval"
        plan_id = proposed["plan_id"]

        # A pending plan still cannot start training.
        session = crud.get_session(db, store.session_id)
        with pytest.raises(ImageAgentError, match="approval"):
            start_approved_image_training(
                db, session=session, user_id=store.owner_id,
                agent_run_id=run_id, dispatch=dispatched.append,
            )
        assert dispatched == []
        assert db.scalars(select(AnalysisRun)).all() and all(
            (r.config_json or {}).get("execution_kind") != "image_classification"
            for r in db.scalars(select(AnalysisRun)).all()
        )

        # Explicit owner approval (what the approve endpoint records).
        crud.update_plan(db, plan_id, approval_status="approved",
                         approved_by=store.owner_id)
        started = start_approved_image_training(
            db, session=session, user_id=store.owner_id,
            agent_run_id=run_id, dispatch=dispatched.append,
        )
        assert started["status"] == "queued"
        assert dispatched == [started["training_run_id"]]
        training_run = crud.get_run(db, started["training_run_id"])
        assert training_run.config_json["execution_kind"] == "image_classification"
        assert training_run.config_json["image"]["epochs"] == 2
        assert training_run.config_json["image"]["class_names"] == ["cats", "dogs"]


def test_approved_plan_of_other_run_does_not_authorize(store):
    run_id = _agent_run(store)
    other_run_id = _agent_run(store)
    with store.factory() as db:
        proposed = executor.execute_tool(
            store.session_id, "propose_image_training_plan", {}, db,
            run_id=other_run_id, user_id=store.owner_id,
        )
        crud.update_plan(db, proposed["plan_id"], approval_status="approved",
                         approved_by=store.owner_id)
        session = crud.get_session(db, store.session_id)
        with pytest.raises(ImageAgentError):
            start_approved_image_training(
                db, session=session, user_id=store.owner_id,
                agent_run_id=run_id, dispatch=lambda _id: None,
            )
        plans = db.scalars(select(AnalysisPlan)).all()
        assert len(plans) == 1
        assert isinstance(db.get(SessionModel, store.session_id), SessionModel)
