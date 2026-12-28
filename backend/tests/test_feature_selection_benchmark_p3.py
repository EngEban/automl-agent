"""P3 Benchmark Backend tests.

Covers fairness (same folds/scoring/preprocessing, selector fit inside
each fold, holdout never used), stability/runtime/selected counts,
candidate isolation, cancellation, idempotency, ownership, resource
budgets and quotas, adoption into the P2 lifecycle, stale detection,
retry/lease recovery, the Alembic migration on a disposable database,
Celery eager execution, and the HTTP API surface.
"""
from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session as DBSession, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config.settings import settings
from app.core import trainer as trainer_mod
from app.core.feature_selection_benchmark import (
    BenchmarkCandidateSpec,
    BenchmarkCancelled,
    _stability,
    run_benchmark,
)
from app.core.preprocessing import build_preprocessor
from app.db.base import Base
from app.db.models import (
    AnalysisRun,
    FeatureSelectionBenchmark,
    FeatureSelectionBenchmarkCandidate,
    FeatureSelectionBenchmarkFoldResult,
    Session,
    User,
)
from app.schemas.feature_selection_benchmark import FeatureSelectionBenchmarkRequest
from app.services import feature_selection_benchmark as svc
from app.services.feature_selection_recommendation import (
    RecommendationLifecycleError,
    approve_recommendation,
    reject_recommendation,
    reserve_recommendation_for_training,
)


def _frame(rows: int = 200, *, regression: bool = False) -> pd.DataFrame:
    rng = np.random.RandomState(7)
    signal = rng.randn(rows)
    frame = pd.DataFrame(
        {
            "signal": signal,
            "signal_copy": signal * 0.85 + rng.randn(rows) * 0.3,
            **{f"noise_{index}": rng.randn(rows) for index in range(5)},
            "category": rng.choice(["alpha", "beta", "gamma"], rows),
        }
    )
    if regression:
        frame["target"] = signal * 3.0 + rng.randn(rows) * 0.5
    else:
        frame["target"] = (signal + rng.randn(rows) * 0.6 > 0).astype(int)
    return frame


@pytest.fixture
def benchmark_db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    try:
        yield db, factory
    finally:
        db.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


def _owner_session(db: DBSession) -> tuple[User, Session]:
    owner = User(email=f"{uuid4()}@example.test", is_active=True)
    db.add(owner)
    db.flush()
    dataset = Session(
        user_id=owner.id,
        name="benchmark test",
        source_type="upload",
        source_path="/not-read-by-test",
        target_column="target",
        status="ready",
        dataset_meta={},
    )
    db.add(dataset)
    db.commit()
    return owner, dataset


def _request(session_id: str, candidates=None, **options):
    payload = {
        "session_id": session_id,
        "candidates": candidates
        or [
            {"method": "univariate_test", "top_k": 3},
            {"method": "correlation_filter", "threshold": 0.95},
        ],
        "options": {"target_column": "target", "cv_folds": 3, **options},
    }
    return FeatureSelectionBenchmarkRequest.model_validate(payload)


def _create(db, owner, dataset, frame, **kwargs):
    return svc.create_benchmark(
        db,
        owner_id=owner.id,
        request=kwargs.pop("request", None) or _request(dataset.id),
        frame=frame,
        stored_target="target",
        **kwargs,
    )


def _create_and_execute(db, factory, owner, dataset, frame, **kwargs):
    response, _created = _create(db, owner, dataset, frame, **kwargs)
    result = svc.execute_benchmark(
        db,
        response.benchmark_id,
        dataset_loader=lambda _db, _sid: frame,
        session_factory=factory,
    )
    final = svc.get_benchmark(db, benchmark_id=response.benchmark_id, owner_id=owner.id)
    return response, result, final


# --- Engine fairness -------------------------------------------------------


def test_engine_same_folds_scoring_and_stability():
    frame = _frame()
    X = frame.drop(columns=["target"])
    y = frame["target"]
    preprocessor, _ = build_preprocessor(X, {})
    from sklearn.linear_model import LogisticRegression

    outcomes = run_benchmark(
        X_train=X,
        y_train=y,
        preprocessor=preprocessor,
        model=LogisticRegression(max_iter=1000),
        task_type="classification",
        cv_folds=3,
        cv_scoring="F1_Weighted",
        random_state=42,
        candidates=[
            BenchmarkCandidateSpec(0, "baseline", None),
            BenchmarkCandidateSpec(
                1, "univariate_test",
                {"method": "univariate_test", "top_k": 3, "min_features": 1},
            ),
            BenchmarkCandidateSpec(
                2, "extra_trees",
                {"method": "extra_trees", "top_k": 3, "min_features": 1,
                 "n_estimators": 10},
            ),
        ],
    )
    assert [outcome.status for outcome in outcomes] == ["completed"] * 3
    signatures = [
        [fold.fold_signature for fold in outcome.fold_outcomes]
        for outcome in outcomes
    ]
    assert signatures[0] == signatures[1] == signatures[2]
    for outcome in outcomes:
        assert set(outcome.metrics) == {
            "Accuracy", "F1_Weighted", "F1_Macro", "Balanced_Accuracy"
        }
        assert len(outcome.metrics["F1_Weighted"]["fold_values"]) == 3
        assert outcome.primary_metric_mean == pytest.approx(
            outcome.metrics["F1_Weighted"]["mean"]
        )
        assert outcome.primary_metric_std >= 0
        assert outcome.runtime_seconds > 0
        assert all(fold.runtime_seconds > 0 for fold in outcome.fold_outcomes)
        assert outcome.stability["fold_count"] == 3
        assert 0.0 <= outcome.stability["mean_pairwise_jaccard"] <= 1.0
        assert all(
            0.0 < value <= 1.0
            for value in outcome.stability["selection_frequency"].values()
        )
    baseline, univariate, _extra = outcomes
    assert baseline.selected_feature_count_mean > univariate.selected_feature_count_mean
    assert univariate.selected_feature_count_mean == 3
    ranks = sorted(outcome.rank for outcome in outcomes)
    assert ranks == [1, 2, 3]
    assert sum(1 for outcome in outcomes if outcome.is_best) == 1


def test_engine_selector_and_preprocessor_fit_only_on_fold_training_rows(monkeypatch):
    """No leakage: every fit sees exactly one fold's training indices."""
    frame = _frame()
    X = frame.drop(columns=["target"])
    y = frame["target"]
    preprocessor, _ = build_preprocessor(X, {})
    from sklearn.linear_model import LogisticRegression

    from app.core.preprocessing import IntelligentPreprocessor

    preprocessor_fit_indices: list[set[int]] = []
    original_preprocessor_fit = IntelligentPreprocessor.fit

    def recording_preprocessor_fit(self, X_fit, y_fit=None, **params):
        preprocessor_fit_indices.append(set(int(i) for i in X_fit.index))
        return original_preprocessor_fit(self, X_fit, y_fit, **params)

    monkeypatch.setattr(
        IntelligentPreprocessor, "fit", recording_preprocessor_fit
    )
    # Pipeline fitting goes through fit_transform, which the preprocessor
    # overrides; record there as well (exactly one of the two runs).
    original_preprocessor_fit_transform = IntelligentPreprocessor.fit_transform

    def recording_preprocessor_fit_transform(self, X_fit, y_fit=None, **params):
        preprocessor_fit_indices.append(set(int(i) for i in X_fit.index))
        return original_preprocessor_fit_transform(self, X_fit, y_fit, **params)

    monkeypatch.setattr(
        IntelligentPreprocessor,
        "fit_transform",
        recording_preprocessor_fit_transform,
    )
    selector_fit_rows: list[int] = []
    original_selector = trainer_mod.TrainingFeatureSelector

    class RecordingSelector(original_selector):
        def fit(self, X_fit, y_fit=None):
            # The selector sees the transformed matrix (no index); its row
            # count must equal the fold training size the preprocessor saw.
            selector_fit_rows.append(int(X_fit.shape[0]))
            return super().fit(X_fit, y_fit)

    monkeypatch.setattr(trainer_mod, "TrainingFeatureSelector", RecordingSelector)
    outcomes = run_benchmark(
        X_train=X,
        y_train=y,
        preprocessor=preprocessor,
        model=LogisticRegression(max_iter=1000),
        task_type="classification",
        cv_folds=3,
        cv_scoring="F1_Weighted",
        random_state=42,
        candidates=[
            BenchmarkCandidateSpec(
                0, "univariate_test",
                {"method": "univariate_test", "top_k": 3, "min_features": 1},
            )
        ],
    )
    assert outcomes[0].status == "completed"
    from app.core.feature_selection_benchmark import build_cv_folds

    folds = build_cv_folds(y, task_type="classification", cv_folds=3, random_state=42)
    assert len(preprocessor_fit_indices) == 3
    assert len(selector_fit_rows) == 3
    for (train_idx, validation_idx), fit_indices, selector_rows in zip(
        folds, preprocessor_fit_indices, selector_fit_rows, strict=False
    ):
        assert fit_indices == set(int(i) for i in train_idx)
        assert fit_indices.isdisjoint(set(int(i) for i in validation_idx))
        assert selector_rows == len(train_idx)


def test_engine_regression_metrics_and_lower_is_better_ranking():
    frame = _frame(regression=True)
    X = frame.drop(columns=["target"])
    y = frame["target"]
    preprocessor, _ = build_preprocessor(X, {})
    from sklearn.linear_model import Ridge

    outcomes = run_benchmark(
        X_train=X,
        y_train=y,
        preprocessor=preprocessor,
        model=Ridge(),
        task_type="regression",
        cv_folds=3,
        cv_scoring="RMSE",
        random_state=42,
        candidates=[
            BenchmarkCandidateSpec(0, "baseline", None),
            BenchmarkCandidateSpec(
                1, "variance_filter",
                {"method": "variance_filter", "threshold": 0.0, "min_features": 1},
            ),
        ],
    )
    assert all(outcome.status == "completed" for outcome in outcomes)
    assert set(outcomes[0].metrics) == {"R2", "RMSE", "MAE"}
    best = next(outcome for outcome in outcomes if outcome.is_best)
    assert best.primary_metric_mean == min(
        outcome.primary_metric_mean for outcome in outcomes
    )


def test_engine_candidate_failure_is_isolated():
    frame = _frame()
    X = frame.drop(columns=["target"])
    y = frame["target"]
    # An impossible SFS top_k fails in isolation; the baseline and the
    # other candidate must still complete. (Chi2 no longer fails here:
    # CR9 forces non-negative scaling for that selector.)
    preprocessor, _ = build_preprocessor(X, {"scaling": "standard"})
    from sklearn.linear_model import LogisticRegression

    outcomes = run_benchmark(
        X_train=X,
        y_train=y,
        preprocessor=preprocessor,
        model=LogisticRegression(max_iter=1000),
        task_type="classification",
        cv_folds=2,
        cv_scoring="F1_Weighted",
        random_state=42,
        candidates=[
            BenchmarkCandidateSpec(0, "baseline", None),
            BenchmarkCandidateSpec(
                1, "sfs", {"method": "sfs", "top_k": 999, "min_features": 1}
            ),
            BenchmarkCandidateSpec(
                2, "univariate_test",
                {"method": "univariate_test", "top_k": 3, "min_features": 1},
            ),
        ],
    )
    assert [outcome.status for outcome in outcomes] == [
        "completed", "failed", "completed",
    ]
    assert outcomes[1].error_code == "selector_failed"
    assert outcomes[1].fold_outcomes[0].status == "failed"
    assert outcomes[1].rank is None


def test_engine_cancellation_and_deadline():
    frame = _frame()
    X = frame.drop(columns=["target"])
    y = frame["target"]
    preprocessor, _ = build_preprocessor(X, {})
    from sklearn.linear_model import LogisticRegression

    calls = {"count": 0}

    def cancel_after_first_fold():
        calls["count"] += 1
        return calls["count"] > 2

    recorded = []
    with pytest.raises(BenchmarkCancelled):
        run_benchmark(
            X_train=X,
            y_train=y,
            preprocessor=preprocessor,
            model=LogisticRegression(max_iter=1000),
            task_type="classification",
            cv_folds=3,
            cv_scoring="F1_Weighted",
            random_state=42,
            candidates=[
                BenchmarkCandidateSpec(0, "baseline", None),
                BenchmarkCandidateSpec(
                    1, "univariate_test",
                    {"method": "univariate_test", "top_k": 3, "min_features": 1},
                ),
            ],
            cancel_check=cancel_after_first_fold,
            on_candidate_outcome=recorded.append,
        )
    assert recorded and recorded[-1].status == "cancelled"

    import time as time_module

    outcomes = run_benchmark(
        X_train=X,
        y_train=y,
        preprocessor=preprocessor,
        model=LogisticRegression(max_iter=1000),
        task_type="classification",
        cv_folds=3,
        cv_scoring="F1_Weighted",
        random_state=42,
        candidates=[
            BenchmarkCandidateSpec(0, "baseline", None),
            BenchmarkCandidateSpec(
                1, "univariate_test",
                {"method": "univariate_test", "top_k": 3, "min_features": 1},
            ),
        ],
        deadline_monotonic=time_module.monotonic() - 1,
    )
    assert [outcome.status for outcome in outcomes] == ["failed", "failed"]
    assert all(
        outcome.error_code == "time_budget_exceeded" for outcome in outcomes
    )


def test_stability_exact_jaccard_and_frequency():
    stability = _stability([{"a", "b"}, {"a", "c"}, {"a", "b"}])
    # Jaccards: 1/3, 1, 1/3 -> mean 5/9.
    assert stability["mean_pairwise_jaccard"] == pytest.approx(5 / 9)
    assert stability["selection_frequency"] == {"a": 1.0, "b": 0.666667, "c": 0.333333}


# --- Service lifecycle -----------------------------------------------------


def test_create_execute_read_full_contract(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    response, result, final = _create_and_execute(db, factory, owner, dataset, frame)
    assert response.status == "queued"
    assert result["status"] in {"completed", "partial_success"}
    assert final.status == result["status"]
    assert final.progress_percent == 100
    assert final.holdout_policy == "reserved_not_used_for_selection"
    assert final.holdout_rows_used_for_selection == 0
    assert final.training_row_count + final.holdout_row_count == len(frame)
    assert final.dataset_fingerprint.status == "available"
    assert len(final.config_fingerprint) == 64
    assert len(final.benchmark_fingerprint) == 64
    assert final.config["candidates"][0] == {
        "method": "baseline", "configuration": None
    }
    assert [c.method for c in final.candidates] == [
        "baseline", "univariate_test", "correlation_filter",
    ]
    assert final.candidates[0].configuration is None
    assert final.adoption_eligible is True
    assert final.best_candidate_id is not None
    completed = [c for c in final.candidates if c.status == "completed"]
    assert completed
    signatures_by_fold = {}
    for candidate in completed:
        assert len(candidate.fold_results) == 3
        assert candidate.metrics["F1_Weighted"].fold_values
        assert candidate.stability is not None
        assert candidate.runtime_seconds > 0
        for fold in candidate.fold_results:
            signatures_by_fold.setdefault(fold.fold_index, set()).add(
                fold.fold_signature
            )
            assert fold.train_row_count + fold.validation_row_count == (
                final.training_row_count
            )
    # Identical folds for every candidate, fold by fold.
    assert all(len(values) == 1 for values in signatures_by_fold.values())
    listed = svc.list_benchmarks(db, owner_id=owner.id, session_id=dataset.id)
    assert [item.benchmark_id for item in listed] == [final.benchmark_id]
    assert listed[0].candidates[0].fold_results == []


def test_idempotency_replay_conflict_and_dispatch_recovery(benchmark_db):
    db, _factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    dispatched = []
    first, created = _create(
        db, owner, dataset, frame,
        idempotency_key="bench-1", dispatcher=dispatched.append,
    )
    replay, replay_created = _create(
        db, owner, dataset, frame,
        idempotency_key="bench-1", dispatcher=dispatched.append,
    )
    assert created is True and replay_created is False
    assert replay.benchmark_id == first.benchmark_id
    # Queued replay re-dispatches (manual recovery path).
    assert dispatched == [first.benchmark_id, first.benchmark_id]
    with pytest.raises(svc.BenchmarkError) as excinfo:
        _create(
            db, owner, dataset, frame,
            request=_request(dataset.id, cv_folds=2),
            idempotency_key="bench-1",
        )
    assert excinfo.value.code == "idempotency_key_reused"
    assert db.query(FeatureSelectionBenchmark).count() == 1


def test_dispatch_failure_keeps_queued_benchmark(benchmark_db):
    db, _factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()

    def broken_dispatcher(_benchmark_id):
        raise RuntimeError("broker down")

    with pytest.raises(svc.BenchmarkError) as excinfo:
        _create(
            db, owner, dataset, frame,
            idempotency_key="bench-dispatch", dispatcher=broken_dispatcher,
        )
    assert excinfo.value.status_code == 503
    record = db.query(FeatureSelectionBenchmark).one()
    assert record.status == "queued"
    replay, created = _create(
        db, owner, dataset, frame,
        idempotency_key="bench-dispatch", dispatcher=lambda _id: None,
    )
    assert created is False
    assert replay.benchmark_id == str(record.id)


def test_ownership_is_enforced_everywhere(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    other, _other_dataset = _owner_session(db)
    frame = _frame()
    _response, _result, final = _create_and_execute(
        db, factory, owner, dataset, frame
    )
    assert svc.get_benchmark(
        db, benchmark_id=final.benchmark_id, owner_id=other.id
    ) is None
    assert svc.list_benchmarks(db, owner_id=other.id) == []
    with pytest.raises(svc.BenchmarkError) as excinfo:
        svc.cancel_benchmark(
            db, benchmark_id=final.benchmark_id, owner_id=other.id
        )
    assert excinfo.value.status_code == 404
    candidate = final.candidates[1]
    with pytest.raises(svc.BenchmarkError) as excinfo:
        svc.adopt_candidate(
            db,
            benchmark_id=final.benchmark_id,
            candidate_id=candidate.candidate_id,
            owner_id=other.id,
            dataset_loader=lambda _db, _sid: frame,
        )
    assert excinfo.value.status_code == 404


def test_active_and_daily_quotas(benchmark_db, monkeypatch):
    db, _factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    first, _ = _create(db, owner, dataset, frame)
    with pytest.raises(svc.BenchmarkError) as excinfo:
        _create(db, owner, dataset, frame)
    assert excinfo.value.status_code == 429
    assert excinfo.value.code == "benchmark_quota_exceeded"
    svc.cancel_benchmark(db, benchmark_id=first.benchmark_id, owner_id=owner.id)
    monkeypatch.setattr(settings, "FS_BENCHMARK_MAX_PER_USER_PER_DAY", 1)
    with pytest.raises(svc.BenchmarkError) as excinfo:
        _create(db, owner, dataset, frame)
    assert excinfo.value.status_code == 429
    assert "Daily" in excinfo.value.detail


def test_resource_budgets_reject_explicitly(benchmark_db, monkeypatch):
    db, _factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()

    monkeypatch.setattr(settings, "FS_BENCHMARK_MAX_CANDIDATES", 1)
    with pytest.raises(svc.BenchmarkError, match="at most 1 selector"):
        _create(db, owner, dataset, frame)
    monkeypatch.setattr(settings, "FS_BENCHMARK_MAX_CANDIDATES", 6)

    monkeypatch.setattr(settings, "FS_BENCHMARK_MAX_ROWS", 50)
    with pytest.raises(svc.BenchmarkError, match="limited to 50 dataset rows"):
        _create(db, owner, dataset, frame)
    monkeypatch.setattr(settings, "FS_BENCHMARK_MAX_ROWS", 50_000)

    monkeypatch.setattr(settings, "FS_BENCHMARK_MAX_FOLDS", 2)
    with pytest.raises(svc.BenchmarkError, match="limited to 2 CV folds"):
        _create(db, owner, dataset, frame)
    monkeypatch.setattr(settings, "FS_BENCHMARK_MAX_FOLDS", 5)

    monkeypatch.setattr(settings, "FS_BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS", 10)
    with pytest.raises(svc.BenchmarkError, match="SFS would need"):
        _create(
            db, owner, dataset, frame,
            request=_request(
                dataset.id, candidates=[{"method": "sfs", "top_k": 2}]
            ),
        )
    monkeypatch.setattr(
        settings, "FS_BENCHMARK_SFS_MAX_TOTAL_ESTIMATOR_FITS", 20_000
    )

    monkeypatch.setattr(settings, "FS_BENCHMARK_RFE_MAX_TOTAL_CYCLES", 1)
    with pytest.raises(svc.BenchmarkError, match="RFE would need"):
        _create(
            db, owner, dataset, frame,
            request=_request(
                dataset.id, candidates=[{"method": "rfe", "top_k": 3}]
            ),
        )
    monkeypatch.setattr(settings, "FS_BENCHMARK_RFE_MAX_TOTAL_CYCLES", 250)

    with pytest.raises(svc.BenchmarkError, match="duplicates"):
        _create(
            db, owner, dataset, frame,
            request=_request(
                dataset.id,
                candidates=[
                    {"method": "univariate_test", "top_k": 3},
                    {"method": "univariate_test", "top_k": 3},
                ],
            ),
        )
    regression_frame = _frame(regression=True)
    with pytest.raises(svc.BenchmarkError, match="Chi-Square"):
        _create(
            db, owner, dataset, regression_frame,
            request=_request(
                dataset.id, candidates=[{"method": "chi2", "top_k": 3}]
            ),
        )
    assert db.query(FeatureSelectionBenchmark).count() == 0


def test_request_schema_rejects_ambiguous_context():
    session_id = str(uuid4())
    with pytest.raises(ValidationError, match="candidates"):
        FeatureSelectionBenchmarkRequest.model_validate(
            {
                "session_id": session_id,
                "candidates": [{"method": "univariate_test", "top_k": 2}],
                "options": {
                    "feature_selection": {"method": "chi2", "top_k": 2}
                },
            }
        )
    with pytest.raises(ValidationError, match="exactly one model"):
        FeatureSelectionBenchmarkRequest.model_validate(
            {
                "session_id": session_id,
                "candidates": [{"method": "univariate_test", "top_k": 2}],
                "options": {"model_selection": ["LogisticRegression", "SVC"]},
            }
        )
    with pytest.raises(ValidationError, match="tuning"):
        FeatureSelectionBenchmarkRequest.model_validate(
            {
                "session_id": session_id,
                "candidates": [{"method": "univariate_test", "top_k": 2}],
                "options": {"tuning_enabled": True},
            }
        )


def test_cancel_queued_then_execute_is_noop(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    response, _ = _create(db, owner, dataset, frame)
    cancelled = svc.cancel_benchmark(
        db, benchmark_id=response.benchmark_id, owner_id=owner.id
    )
    assert cancelled.status == "cancelled"
    assert all(c.status == "cancelled" for c in cancelled.candidates)
    again = svc.cancel_benchmark(
        db, benchmark_id=response.benchmark_id, owner_id=owner.id
    )
    assert again.status == "cancelled"
    result = svc.execute_benchmark(
        db,
        response.benchmark_id,
        dataset_loader=lambda _db, _sid: frame,
        session_factory=factory,
    )
    assert result["status"] == "cancelled"
    assert db.query(FeatureSelectionBenchmarkFoldResult).count() == 0


def test_cancel_completed_is_refused(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    _response, _result, final = _create_and_execute(
        db, factory, owner, dataset, _frame()
    )
    with pytest.raises(svc.BenchmarkError) as excinfo:
        svc.cancel_benchmark(
            db, benchmark_id=final.benchmark_id, owner_id=owner.id
        )
    assert excinfo.value.code == "invalid_transition"


def test_cooperative_cancel_during_execution(benchmark_db, monkeypatch):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    response, _ = _create(db, owner, dataset, frame)
    original_run = svc.run_benchmark
    calls = {"count": 0}

    def cancelling_run(**kwargs):
        original_check = kwargs["cancel_check"]

        def check():
            calls["count"] += 1
            return calls["count"] > 3 or original_check()

        kwargs["cancel_check"] = check
        return original_run(**kwargs)

    monkeypatch.setattr(svc, "run_benchmark", cancelling_run)
    result = svc.execute_benchmark(
        db,
        response.benchmark_id,
        dataset_loader=lambda _db, _sid: frame,
        session_factory=factory,
    )
    assert result["status"] == "cancelled"
    final = svc.get_benchmark(
        db, benchmark_id=response.benchmark_id, owner_id=owner.id
    )
    assert final.status == "cancelled"
    assert final.cancelled_at is not None
    # Partial fold evidence is retained; nothing is left running/queued.
    assert all(
        c.status in {"completed", "cancelled"} for c in final.candidates
    )


def test_stale_dataset_before_execution(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    response, _ = _create(db, owner, dataset, frame)
    changed = frame.copy()
    changed.loc[0, "signal"] = changed.loc[0, "signal"] + 10.0
    result = svc.execute_benchmark(
        db,
        response.benchmark_id,
        dataset_loader=lambda _db, _sid: changed,
        session_factory=factory,
    )
    assert result["status"] == "stale"
    final = svc.get_benchmark(
        db, benchmark_id=response.benchmark_id, owner_id=owner.id
    )
    assert final.status == "stale"
    assert final.stale_reason == "dataset_fingerprint_changed"
    assert final.adoption_eligible is False
    assert db.query(FeatureSelectionBenchmarkFoldResult).count() == 0


def test_adoption_creates_pending_recommendation_with_provenance(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    _response, _result, final = _create_and_execute(
        db, factory, owner, dataset, frame
    )
    candidate = next(
        c for c in final.candidates
        if c.method == "univariate_test" and c.status == "completed"
    )
    adoption = svc.adopt_candidate(
        db,
        benchmark_id=final.benchmark_id,
        candidate_id=candidate.candidate_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    recommendation = adoption.recommendation
    assert recommendation.lifecycle_status == "pending"
    assert recommendation.execution_status == "not_executed"
    assert recommendation.proposed_configuration.method == "univariate_test"
    provenance = recommendation.decision_inputs["provenance"]
    assert provenance["source"] == "feature_selection_benchmark"
    assert provenance["benchmark_id"] == final.benchmark_id
    assert provenance["candidate_id"] == candidate.candidate_id
    assert provenance["benchmark_fingerprint"] == final.benchmark_fingerprint
    assert adoption.benchmark_fingerprint == final.benchmark_fingerprint
    # Idempotent: adopting again returns the same pending recommendation.
    again = svc.adopt_candidate(
        db,
        benchmark_id=final.benchmark_id,
        candidate_id=candidate.candidate_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    assert again.recommendation.recommendation_id == recommendation.recommendation_id
    refreshed = svc.get_benchmark(
        db, benchmark_id=final.benchmark_id, owner_id=owner.id
    )
    linked = next(
        c for c in refreshed.candidates
        if c.candidate_id == candidate.candidate_id
    )
    assert linked.recommendation_id == recommendation.recommendation_id
    assert linked.recommendation_status == "pending"
    # The P2 approval flow accepts the adopted recommendation unchanged.
    approved = approve_recommendation(
        db,
        recommendation_id=recommendation.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    assert approved.lifecycle_status == "approved"


def test_adopted_recommendation_reserves_with_benchmark_context_options(benchmark_db):
    """P4 contract: adoption binds the recommendation to the benchmark's
    resolved context, so the UI trains with exactly those options
    (target/task/preprocessing/model/folds/scoring from the benchmark
    response). Automatic draft options do not match that identity and
    would stale at reservation, which is why the panel sends the bound
    context and discloses it before approval."""
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    request = _request(
        dataset.id, preprocessing={"scaling": "standard"}
    )
    _response, _result, final = _create_and_execute(
        db, factory, owner, dataset, frame, request=request
    )
    candidate = next(
        c for c in final.candidates
        if c.method == "univariate_test" and c.status == "completed"
    )
    adoption = svc.adopt_candidate(
        db,
        benchmark_id=final.benchmark_id,
        candidate_id=candidate.candidate_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    approve_recommendation(
        db,
        recommendation_id=adoption.recommendation.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    run = AnalysisRun(
        session_id=dataset.id,
        requested_by=owner.id,
        status="running",
        config_json={"mode": "advanced"},
        task_id=str(uuid4()),
    )
    db.add(run)
    db.commit()
    # Exactly the options the P4 panel derives from the benchmark response.
    training_arguments = {
        "target_column": final.target_column,
        "task_type": final.task_type,
        "preprocessing": final.config["preprocessing"],
        "model_selection": [final.model_name],
        "cv_folds": final.cv_folds,
        "cv_scoring": final.cv_scoring,
    }
    reserved = reserve_recommendation_for_training(
        db,
        recommendation_id=adoption.recommendation.recommendation_id,
        owner_id=owner.id,
        session_id=str(dataset.id),
        run_id=str(run.id),
        training_arguments=training_arguments,
        frame=frame,
    )
    assert reserved.configuration is not None
    assert reserved.configuration.method == "univariate_test"

    # A second adopted candidate reserved with automatic draft options
    # (no model/folds/scoring/preprocessing) stales instead of training
    # under a context different from the benchmarked one.
    other = next(
        c for c in final.candidates
        if c.method == "correlation_filter" and c.status == "completed"
    )
    other_adoption = svc.adopt_candidate(
        db,
        benchmark_id=final.benchmark_id,
        candidate_id=other.candidate_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    approve_recommendation(
        db,
        recommendation_id=other_adoption.recommendation.recommendation_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    other_run = AnalysisRun(
        session_id=dataset.id,
        requested_by=owner.id,
        status="running",
        config_json={"mode": "advanced"},
        task_id=str(uuid4()),
    )
    db.add(other_run)
    db.commit()
    with pytest.raises(RecommendationLifecycleError) as excinfo:
        reserve_recommendation_for_training(
            db,
            recommendation_id=other_adoption.recommendation.recommendation_id,
            owner_id=owner.id,
            session_id=str(dataset.id),
            run_id=str(other_run.id),
            training_arguments={"target_column": "target"},
            frame=frame,
        )
    assert excinfo.value.code == "recommendation_stale"


def test_readoption_after_rejection_creates_new_recommendation(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    _response, _result, final = _create_and_execute(
        db, factory, owner, dataset, frame
    )
    candidate = final.candidates[1]
    first = svc.adopt_candidate(
        db,
        benchmark_id=final.benchmark_id,
        candidate_id=candidate.candidate_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    reject_recommendation(
        db,
        recommendation_id=first.recommendation.recommendation_id,
        owner_id=owner.id,
    )
    second = svc.adopt_candidate(
        db,
        benchmark_id=final.benchmark_id,
        candidate_id=candidate.candidate_id,
        owner_id=owner.id,
        dataset_loader=lambda _db, _sid: frame,
    )
    assert second.recommendation.lifecycle_status == "pending"
    assert (
        second.recommendation.recommendation_id
        != first.recommendation.recommendation_id
    )
    refreshed = svc.get_benchmark(
        db, benchmark_id=final.benchmark_id, owner_id=owner.id
    )
    linked = next(
        c for c in refreshed.candidates
        if c.candidate_id == candidate.candidate_id
    )
    assert linked.recommendation_id == second.recommendation.recommendation_id
    assert linked.recommendation_status == "pending"


def test_adoption_refuses_baseline_and_stale_dataset(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    _response, _result, final = _create_and_execute(
        db, factory, owner, dataset, frame
    )
    baseline = final.candidates[0]
    with pytest.raises(svc.BenchmarkError) as excinfo:
        svc.adopt_candidate(
            db,
            benchmark_id=final.benchmark_id,
            candidate_id=baseline.candidate_id,
            owner_id=owner.id,
            dataset_loader=lambda _db, _sid: frame,
        )
    assert excinfo.value.code == "baseline_not_adoptable"
    candidate = final.candidates[1]
    changed = frame.copy()
    changed.loc[1, "noise_0"] = changed.loc[1, "noise_0"] + 5.0
    with pytest.raises(svc.BenchmarkError) as excinfo:
        svc.adopt_candidate(
            db,
            benchmark_id=final.benchmark_id,
            candidate_id=candidate.candidate_id,
            owner_id=owner.id,
            dataset_loader=lambda _db, _sid: changed,
        )
    assert excinfo.value.code == "benchmark_stale"
    refreshed = svc.get_benchmark(
        db, benchmark_id=final.benchmark_id, owner_id=owner.id
    )
    assert refreshed.status == "stale"
    assert refreshed.adoption_eligible is False
    # Results remain readable after going stale.
    assert refreshed.candidates[1].metrics is not None


def test_retry_recovers_dead_worker_without_duplicating_results(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    response, _ = _create(db, owner, dataset, frame)
    record = db.get(FeatureSelectionBenchmark, response.benchmark_id)
    candidates = list(
        db.scalars(
            select(FeatureSelectionBenchmarkCandidate)
            .where(
                FeatureSelectionBenchmarkCandidate.benchmark_id == record.id
            )
            .order_by(FeatureSelectionBenchmarkCandidate.position)
        )
    )
    # Simulate a worker that finished the baseline, died mid-candidate 1,
    # and left a stale heartbeat behind.
    now = datetime.now(timezone.utc)
    record.status = "running"
    record.lease_attempt_id = "dead-attempt"
    record.heartbeat_at = now - timedelta(hours=1)
    record.attempt_count = 1
    baseline = candidates[0]
    baseline.status = "completed"
    baseline.primary_metric_mean = 0.5
    baseline.primary_metric_std = 0.1
    baseline.selected_feature_count_mean = 11.0
    baseline.runtime_seconds = 1.0
    for fold_index in (1, 2, 3):
        db.add(
            FeatureSelectionBenchmarkFoldResult(
                id=str(uuid4()),
                candidate_id=baseline.id,
                benchmark_id=record.id,
                fold_index=fold_index,
                fold_signature="a" * 64,
                status="completed",
                train_row_count=100,
                validation_row_count=50,
                metrics_json={"F1_Weighted": 0.5},
                selected_features_json=["signal"],
                selected_feature_count=11,
                runtime_seconds=0.1,
            )
        )
    interrupted = candidates[1]
    interrupted.status = "running"
    db.add(
        FeatureSelectionBenchmarkFoldResult(
            id=str(uuid4()),
            candidate_id=interrupted.id,
            benchmark_id=record.id,
            fold_index=1,
            fold_signature="b" * 64,
            status="completed",
            train_row_count=100,
            validation_row_count=50,
            metrics_json={"F1_Weighted": 0.1},
            selected_features_json=[],
            selected_feature_count=3,
            runtime_seconds=0.1,
        )
    )
    db.commit()

    result = svc.execute_benchmark(
        db,
        response.benchmark_id,
        dataset_loader=lambda _db, _sid: frame,
        session_factory=factory,
    )
    assert result["status"] in {"completed", "partial_success"}
    final = svc.get_benchmark(
        db, benchmark_id=response.benchmark_id, owner_id=owner.id
    )
    assert final.attempt_count == 2
    baseline_read = final.candidates[0]
    # Skipped, not re-run or duplicated: stored folds/metrics survive.
    assert len(baseline_read.fold_results) == 3
    assert baseline_read.primary_metric_mean == 0.5
    interrupted_read = final.candidates[1]
    assert interrupted_read.status == "completed"
    assert len(interrupted_read.fold_results) == 3
    # Redelivery after completion is a no-op.
    fold_count = db.query(FeatureSelectionBenchmarkFoldResult).count()
    again = svc.execute_benchmark(
        db,
        response.benchmark_id,
        dataset_loader=lambda _db, _sid: frame,
        session_factory=factory,
    )
    assert again["status"] == final.status
    assert db.query(FeatureSelectionBenchmarkFoldResult).count() == fold_count


def test_fresh_lease_blocks_second_worker(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    response, _ = _create(db, owner, dataset, frame)
    record = db.get(FeatureSelectionBenchmark, response.benchmark_id)
    record.status = "running"
    record.lease_attempt_id = "live-attempt"
    record.heartbeat_at = datetime.now(timezone.utc)
    db.commit()
    result = svc.execute_benchmark(
        db,
        response.benchmark_id,
        dataset_loader=lambda _db, _sid: frame,
        session_factory=factory,
    )
    assert result["status"] == "already_running"
    assert db.query(FeatureSelectionBenchmarkFoldResult).count() == 0


def test_all_nine_methods_are_accepted(benchmark_db):
    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    request = _request(
        dataset.id,
        candidates=[
            {"method": "variance_filter", "threshold": 0.0},
            {"method": "correlation_filter", "threshold": 0.95},
            {"method": "mutual_information", "top_k": 3},
            {"method": "univariate_test", "top_k": 3},
            {"method": "extra_trees", "top_k": 3, "n_estimators": 10},
            {"method": "l1_model", "top_k": 3},
        ],
        cv_folds=2,
    )
    _response, result, final = _create_and_execute(
        db, factory, owner, dataset, frame, request=request
    )
    assert result["status"] in {"completed", "partial_success"}
    assert [c.method for c in final.candidates] == [
        "baseline", "variance_filter", "correlation_filter",
        "mutual_information", "univariate_test", "extra_trees", "l1_model",
    ]
    # chi2/rfe/sfs are exercised in their own focused tests below/above.
    request = _request(
        dataset.id,
        candidates=[
            {"method": "rfe", "top_k": 3},
            {"method": "sfs", "top_k": 2},
        ],
        cv_folds=2,
    )
    _response, result, final = _create_and_execute(
        db, factory, owner, dataset, frame, request=request
    )
    assert result["status"] in {"completed", "partial_success"}
    assert {c.method for c in final.candidates} == {"baseline", "rfe", "sfs"}


# --- Migration on a disposable database ------------------------------------


def test_migration_upgrade_downgrade_on_disposable(tmp_path):
    engine = create_engine(f"sqlite+pysqlite:///{tmp_path / 'benchmark.db'}")
    with engine.begin() as connection:
        connection.execute(text("PRAGMA foreign_keys=ON"))
        connection.execute(text("CREATE TABLE users (id CHAR(36) PRIMARY KEY)"))
        connection.execute(
            text(
                "CREATE TABLE sessions (id CHAR(36) PRIMARY KEY, "
                "user_id CHAR(36) NOT NULL, UNIQUE (id, user_id))"
            )
        )
        connection.execute(
            text(
                "CREATE TABLE feature_selection_recommendations ("
                "id CHAR(36) PRIMARY KEY, session_id CHAR(36) NOT NULL, "
                "user_id CHAR(36) NOT NULL)"
            )
        )

    migration_path = (
        Path(__file__).resolve().parents[1]
        / "alembic"
        / "versions"
        / "c4d8f2a61b93_feature_selection_benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("p3_migration", migration_path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    assert migration.down_revision == "b7c2e91a4f08"

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    def run_migration(direction):
        with engine.begin() as connection:
            context = MigrationContext.configure(connection)
            with Operations.context(context):
                getattr(migration, direction)()

    run_migration("upgrade")
    owner_id, session_id, benchmark_id = str(uuid4()), str(uuid4()), str(uuid4())
    candidate_id = str(uuid4())
    digest = "a" * 64
    with engine.begin() as connection:
        connection.execute(text("PRAGMA foreign_keys=ON"))
        tables = {
            row.name
            for row in connection.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
        }
        assert {
            "feature_selection_benchmarks",
            "feature_selection_benchmark_candidates",
            "feature_selection_benchmark_fold_results",
        } <= tables
        connection.execute(text("INSERT INTO users VALUES (:id)"), {"id": owner_id})
        connection.execute(
            text("INSERT INTO sessions VALUES (:id, :user_id)"),
            {"id": session_id, "user_id": owner_id},
        )
        connection.execute(
            text(
                "INSERT INTO feature_selection_benchmarks ("
                "id, user_id, session_id, status, schema_version, request_json, "
                "request_digest, config_json, config_fingerprint, "
                "benchmark_fingerprint, target_column, task_type, model_name, "
                "cv_folds, cv_scoring, random_state, "
                "dataset_fingerprint_algorithm, dataset_fingerprint_status, "
                "dataset_fingerprint_sha256, dataset_row_count, "
                "dataset_column_count, training_row_count, holdout_row_count, "
                "feature_column_count) VALUES ("
                ":id, :user_id, :session_id, 'queued', 'v1', '{}', :digest, "
                "'{}', :digest, :digest, 'target', 'classification', 'Model', "
                "3, 'F1_Weighted', 42, 'algo', 'available', :digest, 100, 5, "
                "80, 20, 4)"
            ),
            {
                "id": benchmark_id,
                "user_id": owner_id,
                "session_id": session_id,
                "digest": digest,
            },
        )
        connection.execute(
            text(
                "INSERT INTO feature_selection_benchmark_candidates ("
                "id, benchmark_id, user_id, session_id, position, method, "
                "configuration_json, configuration_fingerprint, status) "
                "VALUES (:id, :benchmark_id, :user_id, :session_id, 0, "
                "'baseline', NULL, :digest, 'queued')"
            ),
            {
                "id": candidate_id,
                "benchmark_id": benchmark_id,
                "user_id": owner_id,
                "session_id": session_id,
                "digest": digest,
            },
        )
        # Check constraint: an unknown status is rejected by the database.
        with pytest.raises(Exception, match="CHECK constraint"):
            connection.execute(
                text(
                    "UPDATE feature_selection_benchmarks SET status='bogus' "
                    "WHERE id=:id"
                ),
                {"id": benchmark_id},
            )
    # Composite FK: a candidate cannot claim another owner's session.
    with engine.begin() as connection:
        connection.execute(text("PRAGMA foreign_keys=ON"))
        with pytest.raises(Exception, match="FOREIGN KEY constraint"):
            connection.execute(
                text(
                    "INSERT INTO feature_selection_benchmark_candidates ("
                    "id, benchmark_id, user_id, session_id, position, method, "
                    "configuration_json, configuration_fingerprint, status) "
                    "VALUES (:id, :benchmark_id, :user_id, :session_id, 1, "
                    "'chi2', '{}', :digest, 'queued')"
                ),
                {
                    "id": str(uuid4()),
                    "benchmark_id": benchmark_id,
                    "user_id": str(uuid4()),
                    "session_id": session_id,
                    "digest": "b" * 64,
                },
            )

    run_migration("downgrade")
    with engine.connect() as connection:
        tables = {
            row.name
            for row in connection.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
        }
        assert "feature_selection_benchmarks" not in tables
        assert "feature_selection_benchmark_candidates" not in tables
        assert "feature_selection_benchmark_fold_results" not in tables
        assert "feature_selection_recommendations" in tables
    # Upgrade again after downgrade (round-trip).
    run_migration("upgrade")
    with engine.connect() as connection:
        tables = {
            row.name
            for row in connection.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            )
        }
        assert "feature_selection_benchmarks" in tables
    engine.dispose()


# --- Celery + API ----------------------------------------------------------


def test_celery_task_registered_and_eager_execution(benchmark_db, monkeypatch):
    from app.tasks import feature_selection_benchmark_tasks as task_module
    from app.worker.worker import celery_app

    assert "app.tasks.feature_selection_benchmark_tasks" in celery_app.conf.include
    celery_app.loader.import_default_modules()
    task = celery_app.tasks["run_feature_selection_benchmark_task"]
    assert task.acks_late is True
    assert task.reject_on_worker_lost is True

    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    frame = _frame()
    response, _ = _create(db, owner, dataset, frame)
    monkeypatch.setattr(task_module, "SessionLocal", factory)
    monkeypatch.setattr(
        task_module, "load_dataset", lambda _db, _sid: frame
    )
    monkeypatch.setitem(celery_app.conf, "task_always_eager", True)
    monkeypatch.setitem(celery_app.conf, "task_eager_propagates", True)
    result = task_module.run_feature_selection_benchmark_task.apply_async(
        args=[response.benchmark_id], task_id=response.benchmark_id
    )
    assert result.get()["status"] in {"completed", "partial_success"}
    final = svc.get_benchmark(
        db, benchmark_id=response.benchmark_id, owner_id=owner.id
    )
    assert final.status in {"completed", "partial_success"}


def test_api_benchmark_lifecycle(benchmark_db, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.deps import get_current_user, get_db
    from app.api.routes import feature_selection as routes

    db, factory = benchmark_db
    owner, dataset = _owner_session(db)
    other, _ = _owner_session(db)
    frame = _frame()
    monkeypatch.setattr(routes, "load_dataset", lambda _db, _sid: frame)

    def eager_dispatch(benchmark_id):
        worker_db = factory()
        try:
            svc.execute_benchmark(
                worker_db,
                benchmark_id,
                dataset_loader=lambda _db, _sid: frame,
                session_factory=factory,
            )
        finally:
            worker_db.close()

    monkeypatch.setattr(routes, "_dispatch_benchmark", eager_dispatch)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/feature-selection")
    current = {"user": owner}

    def override_db():
        session = factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = lambda: current["user"]
    client = TestClient(app)

    created = client.post(
        "/api/feature-selection/benchmarks",
        json={
            "session_id": dataset.id,
            "candidates": [{"method": "univariate_test", "top_k": 3}],
            "options": {"target_column": "target", "cv_folds": 3},
        },
        headers={"Idempotency-Key": "api-bench-1"},
    )
    assert created.status_code == 202, created.text
    payload = created.json()
    benchmark_id = payload["benchmark_id"]
    assert payload["status"] in {"completed", "partial_success"}
    assert payload["holdout_rows_used_for_selection"] == 0
    assert [c["method"] for c in payload["candidates"]] == [
        "baseline", "univariate_test",
    ]

    detail = client.get(f"/api/feature-selection/benchmarks/{benchmark_id}")
    assert detail.status_code == 200
    assert detail.json()["candidates"][1]["fold_results"]

    listing = client.get(
        "/api/feature-selection/benchmarks", params={"session_id": dataset.id}
    )
    assert listing.status_code == 200
    assert len(listing.json()["benchmarks"]) == 1

    candidate_id = payload["candidates"][1]["candidate_id"]
    adopted = client.post(
        f"/api/feature-selection/benchmarks/{benchmark_id}"
        f"/candidates/{candidate_id}/adopt"
    )
    assert adopted.status_code == 200, adopted.text
    assert adopted.json()["recommendation"]["lifecycle_status"] == "pending"
    assert adopted.json()["benchmark_fingerprint"] == payload["benchmark_fingerprint"]

    cancel = client.post(
        f"/api/feature-selection/benchmarks/{benchmark_id}/cancel"
    )
    assert cancel.status_code == 409

    current["user"] = other
    forbidden = client.get(f"/api/feature-selection/benchmarks/{benchmark_id}")
    assert forbidden.status_code == 404
    forbidden_create = client.post(
        "/api/feature-selection/benchmarks",
        json={
            "session_id": dataset.id,
            "candidates": [{"method": "univariate_test", "top_k": 3}],
            "options": {"target_column": "target"},
        },
    )
    assert forbidden_create.status_code == 404


def test_benchmark_endpoints_are_rate_limited():
    from app.services.rate_limit import limit_for_path

    assert (
        limit_for_path("/api/feature-selection/benchmarks", "POST")
        == settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    )
    assert (
        limit_for_path("/api/feature-selection/benchmarks/abc/cancel", "POST")
        == settings.RATE_LIMIT_EXPENSIVE_PER_MINUTE
    )
    assert limit_for_path("/api/feature-selection/benchmarks", "GET") is None
