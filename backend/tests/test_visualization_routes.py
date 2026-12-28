from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from app.api.routes import visualizations as visualization_routes
from app.db.base import Base
from app.db.models import Session as UserSession
from app.db.models import User


@pytest.fixture
def visualization_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    owner = User(email="visual-owner@example.test", hashed_password="test-only")
    other = User(email="visual-other@example.test", hashed_password="test-only")
    db.add_all([owner, other])
    db.flush()
    owner_session = UserSession(
        user_id=owner.id,
        name="shared-name.csv",
        source_type="upload",
        source_path="owner.csv",
        dataset_meta={},
    )
    other_session = UserSession(
        user_id=other.id,
        name="shared-name.csv",
        source_type="upload",
        source_path="other.csv",
        dataset_meta={},
    )
    duplicate_name_session = UserSession(
        user_id=owner.id,
        name="shared-name.csv",
        source_type="upload",
        source_path="owner-duplicate.csv",
        dataset_meta={},
    )
    db.add_all([owner_session, other_session, duplicate_name_session])
    db.commit()
    storage = tmp_path / "storage"
    frames = {
        str(owner_session.id): pd.DataFrame({"value": [1.0, 2.0], "group": ["owner", "owner"]}),
        str(duplicate_name_session.id): pd.DataFrame({"value": [7.0, 8.0], "group": ["duplicate", "duplicate"]}),
        str(other_session.id): pd.DataFrame({"value": [9.0, 10.0], "group": ["other", "other"]}),
    }
    for session_id, frame in frames.items():
        session_dir = storage / "sessions" / session_id
        session_dir.mkdir(parents=True)
        frame.to_pickle(session_dir / "raw.pkl")
    monkeypatch.setattr(visualization_routes.settings, "STORAGE_DIR", str(storage))
    result = SimpleNamespace(
        engine=engine,
        factory=factory,
        db=db,
        owner_id=str(owner.id),
        other_id=str(other.id),
        owner_session_id=str(owner_session.id),
        duplicate_name_session_id=str(duplicate_name_session.id),
        other_session_id=str(other_session.id),
        frames=frames,
        storage=storage,
    )
    try:
        yield result
    finally:
        db.close()
        engine.dispose()


def _user(user_id: str) -> SimpleNamespace:
    return SimpleNamespace(id=user_id)


def _get_visualization(store, user_id: str, session_id: str, **query):
    values = {
        "chart": "histogram",
        "x": None,
        "y": None,
        "group": None,
        "size": None,
        "bins": 24,
        "bin_width": None,
        "histogram_mode": "count",
        "value_min": None,
        "value_max": None,
        "x_min": None,
        "x_max": None,
        "y_min": None,
        "y_max": None,
        "group_a": None,
        "group_b": None,
        "fit": "none",
        "features": None,
        "limit": 2000,
        "run_id": None,
    }
    values.update(query)
    # Phase 9 ETag support (P-04): direct calls pass a fake
    # request/response pair like FastAPI would inject.
    from types import SimpleNamespace as _NS

    from fastapi import Response as _Response

    request = _NS(url=_NS(query=""))
    return visualization_routes.get_visualization(
        session_id, store.db, _user(user_id), request, _Response(),
        if_none_match=None, **values
    )


def test_visualization_uses_selected_session_id_and_preserves_saved_data(visualization_store) -> None:
    store = visualization_store

    result = _get_visualization(
        store,
        store.owner_id,
        store.owner_session_id,
        chart="category_frequency",
        x="group",
    )

    assert result.session_id == store.owner_session_id
    assert result.data == [{"category": "owner", "count": 2, "percent": 100.0}]
    duplicate_name_result = _get_visualization(
        store,
        store.owner_id,
        store.duplicate_name_session_id,
        chart="category_frequency",
        x="group",
    )
    assert duplicate_name_result.session_id == store.duplicate_name_session_id
    assert duplicate_name_result.data == [{"category": "duplicate", "count": 2, "percent": 100.0}]
    saved_after = pd.read_pickle(store.storage / "sessions" / store.owner_session_id / "raw.pkl")
    pd.testing.assert_frame_equal(saved_after, store.frames[store.owner_session_id])


def test_visualization_route_hides_another_owners_session(visualization_store) -> None:
    store = visualization_store

    with pytest.raises(HTTPException) as error:
        _get_visualization(store, store.other_id, store.owner_session_id)

    assert error.value.status_code == 404


def test_visualization_route_forwards_ranges_modes_and_bin_width(visualization_store) -> None:
    store = visualization_store

    result = _get_visualization(
        store,
        store.owner_id,
        store.owner_session_id,
        chart="histogram",
        x="value",
        bin_width=1.0,
        value_min=1.0,
        value_max=2.0,
        histogram_mode="density",
    )

    assert sum(row["count"] for row in result.data) == 2
    assert result.meta["histogram_mode"] == "density"
    assert result.meta["statistics"]["n"] == 2


def test_visualization_route_returns_validation_error_for_unrepresentable_bin_width(visualization_store) -> None:
    store = visualization_store
    frame = pd.DataFrame({"value": [1.0e150, 1.0e150]})
    frame.to_pickle(store.storage / "sessions" / store.owner_session_id / "raw.pkl")

    with pytest.raises(HTTPException) as error:
        _get_visualization(
            store,
            store.owner_id,
            store.owner_session_id,
            chart="histogram",
            x="value",
            bin_width=1.0e-308,
        )

    assert error.value.status_code == 422
    assert "bin width" in error.value.detail.lower()


def test_visualization_route_returns_clear_validation_error_for_invalid_feature(visualization_store) -> None:
    store = visualization_store

    with pytest.raises(HTTPException) as error:
        _get_visualization(
            store,
            store.owner_id,
            store.owner_session_id,
            chart="scatter",
            x="missing",
            y="value",
        )

    assert error.value.status_code == 422
    assert "not available" in error.value.detail


def test_visualization_route_preserves_an_explicit_empty_correlation_selection(visualization_store) -> None:
    store = visualization_store
    result = _get_visualization(
        store,
        store.owner_id,
        store.owner_session_id,
        chart="correlation",
        features="",
    )

    assert result.data == []
    assert result.meta["columns"] == []
    assert "at least two" in result.meta["message"].lower()
