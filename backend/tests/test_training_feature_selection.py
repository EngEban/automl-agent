from __future__ import annotations

from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from app.agents.pipeline_agent import agent as pipeline_agent
from app.agents.pipeline_agent import executor
from app.agents.pipeline_agent.planning import RequestPlan
from app.core import feature_selection, trainer
from app.core.model_selector import get_candidate_models
from app.core.preprocessing import IntelligentPreprocessor, build_preprocessor
from app.schemas.chat import AnalysisOptions, ChatRequest
from app.services import inference_service


SELECTOR_CONFIGS = {
    "variance_filter": {"method": "variance_filter", "threshold": 0.0},
    "correlation_filter": {"method": "correlation_filter", "threshold": 0.95, "top_k": 3},
    "mutual_information": {"method": "mutual_information", "top_k": 3},
    "univariate_test": {"method": "univariate_test", "top_k": 3},
    "extra_trees": {"method": "extra_trees", "top_k": 3, "n_estimators": 10},
}


def _dataset(rows: int = 60, task_type: str = "classification"):
    rng = np.random.default_rng(2026)
    ids = np.arange(rows)
    signal = ids.astype(float) + rng.normal(0, 0.05, rows)
    values = rng.normal(size=rows)
    values[::11] = np.nan
    X = pd.DataFrame({
        "row_id": ids,
        "signal": signal,
        "near_signal": signal * 2.0,
        "measurement": values,
        "category": np.where(ids % 3 == 0, "north", np.where(ids % 3 == 1, "south", "west")),
    })
    if task_type == "classification":
        y = pd.Series(ids % 2, name="target")
    else:
        y = pd.Series(signal * 0.4 + rng.normal(0, 0.1, rows), name="target")
    return X, y


def _quiet_training(monkeypatch):
    # Chart helpers may receive keyword arguments (e.g. the ML-21
    # effective random_state passed to _plot_regression_eval).
    monkeypatch.setattr(trainer, "_plot_confusion_matrix", lambda *_, **_kw: "confusion")
    monkeypatch.setattr(trainer, "_plot_regression_eval", lambda *_, **_kw: ("actual", "residual"))
    monkeypatch.setattr(trainer, "_importance_chart", lambda *_, **_kw: "importance")
    monkeypatch.setattr(trainer, "_comparison_chart", lambda *_, **_kw: "comparison")
    monkeypatch.setattr(
        trainer,
        "permutation_importance",
        lambda _model, X, *_args, **_kwargs: SimpleNamespace(
            importances_mean=np.zeros(X.shape[1])
        ),
    )


def test_analysis_options_validate_and_persist_selection_configuration():
    config = {
        "method": "mutual_information",
        "top_k": 4,
        "min_features": 2,
    }
    request = ChatRequest(
        mode="advanced",
        message="Train with feature selection",
        analysis_options={"feature_selection": config},
    )
    saved = request.analysis_options.model_dump(exclude_none=True)
    assert saved["feature_selection"] == config
    assert AnalysisOptions.model_validate(saved).feature_selection.method == "mutual_information"

    with pytest.raises(ValueError):
        AnalysisOptions.model_validate({"feature_selection": {"method": "unknown"}})
    with pytest.raises(ValueError):
        AnalysisOptions.model_validate({
            "feature_selection": {"method": "mutual_information", "top_k": 2, "min_features": 3}
        })
    with pytest.raises(ValueError):
        AnalysisOptions.model_validate({
            "feature_selection": {"method": "extra_trees", "top_k": 2, "n_estimators": 500}
        })
    with pytest.raises(ValueError):
        AnalysisOptions.model_validate({
            "feature_selection": {"method": "univariate_test", "top_k": 2, "threshold": 0.2}
        })

    normalized = pipeline_agent._validate_mode_options("advanced", {"feature_selection": config})
    plan = RequestPlan(
        intent="train", mode="advanced", session_id="session-1",
        target_column="target", task_type="classification",
        allowed_tools=frozenset({"train_models"}), execution_order=("train_models",),
        missing_information=(), requires_expensive_execution=True,
    )
    trusted = pipeline_agent._apply_trusted_options("train_models", {
        "feature_selection": {"method": "extra_trees", "top_k": 3, "n_estimators": 10},
    }, normalized, plan)
    assert trusted["feature_selection"] == config
    assert "feature_selection" not in pipeline_agent._apply_trusted_options(
        "train_models", {"feature_selection": config}, {}, plan
    )


def test_advanced_training_controls_are_strict_and_task_compatible():
    request = ChatRequest(
        mode="advanced",
        message="Train with selected controls",
        analysis_options={
            "task_type": "classification",
            "model_selection": ["RandomForest", "DecisionTree"],
            "cv_folds": 4,
            "cv_scoring": "F1_Macro",
            "tuning_enabled": True,
            "tuning_trials": 6,
        },
    )
    assert request.analysis_options.model_dump(exclude_none=True) == {
        "task_type": "classification",
        "model_selection": ["RandomForest", "DecisionTree"],
        "cv_folds": 4,
        "cv_scoring": "F1_Macro",
        "tuning_enabled": True,
        "tuning_trials": 6,
    }

    with pytest.raises(ValueError):
        AnalysisOptions.model_validate({"model_selection": ["UnknownModel"]})
    with pytest.raises(ValueError, match="cannot be set"):
        AnalysisOptions.model_validate({"tuning_enabled": False, "tuning_trials": 2})
    with pytest.raises(ValueError, match="incompatible"):
        get_candidate_models("classification", requested_models=["LinearRegression"])
    selected = get_candidate_models(
        "classification", requested_models=["RandomForest", "DecisionTree"]
    )
    assert [name for name, _ in selected] == ["RandomForest", "DecisionTree"]

    preprocessing = {
        "numeric_imputation": "constant",
        "numeric_fill_value": 0.0,
        "categorical_imputation": "constant",
        "categorical_fill_value": "__MISSING__",
        "numeric_missing_indicator": True,
        "categorical_unknown_handling": "ignore",
        "scaling": "standard",
        "rare_threshold": 0.1,
        "max_categories": 20,
    }
    advanced = ChatRequest(
        mode="advanced",
        message="Train with preprocessing",
        analysis_options={"preprocessing": preprocessing},
    )
    assert advanced.analysis_options.preprocessing.model_dump(exclude_none=True) == preprocessing
    with pytest.raises(ValueError, match="required"):
        AnalysisOptions.model_validate({"preprocessing": {"numeric_imputation": "constant"}})
    with pytest.raises(ValueError, match="only when"):
        AnalysisOptions.model_validate({"preprocessing": {"numeric_fill_value": 1.0}})
    with pytest.raises(ValueError):
        AnalysisOptions.model_validate({"preprocessing": {"unknown_option": True}})


def test_cv_controls_and_metric_direction_are_applied_without_changing_holdout_boundary():
    X, y = _dataset(rows=60)
    splitter = trainer._cv_configuration(y, "classification", requested_folds=3)
    assert splitter.n_splits == 3
    assert trainer._validated_cv_scoring("classification", "F1_Macro") == "F1_Macro"
    assert trainer._selection_score({"RMSE": 2.0}, "RMSE") == -2.0
    with pytest.raises(ValueError, match="not compatible"):
        trainer._validated_cv_scoring("classification", "RMSE")

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            trainer,
            "get_candidate_models",
            lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
        )
        _quiet_training(monkeypatch)
        result = trainer.train_and_evaluate(
            X,
            y,
            build_preprocessor(X)[0],
            "classification",
            model_selection=["DecisionTree"],
            cv_folds=3,
            cv_scoring="F1_Macro",
            tuning_enabled=False,
        )
    finally:
        monkeypatch.undo()
    assert result["training_controls"] == {
        "model_selection": ["DecisionTree"],
        "cv_folds": 3,
        "cv_scoring": "F1_Macro",
        "tuning_enabled": False,
        "tuning_trials": None,
        "split_strategy": "random",
        "group_column": None,
        "time_column": None,
        # ML-21 provenance: effective seed + where it came from.
        "random_state": trainer.settings.RANDOM_STATE,
        "random_state_source": "settings_default",
    }
    assert result["evaluation"]["method"] == "stratified_holdout"
    assert result["evaluation"]["test_rows"] < len(X)


def test_trainer_keeps_user_preprocessing_configuration_in_the_fitted_bundle(monkeypatch):
    X, y = _dataset(rows=60)
    config = {
        "numeric_imputation": "mean",
        "categorical_imputation": "constant",
        "categorical_fill_value": "__MISSING__",
        "scaling": "none",
        "categorical_unknown_handling": "ignore",
    }
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    _quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        X,
        y,
        build_preprocessor(X, config)[0],
        "classification",
        preprocessing_config=config,
        tuning_enabled=False,
    )

    fitted_preprocessor = result["best_model"].named_steps["prep"]
    assert result["preprocessing_config"] == config
    assert fitted_preprocessor.scaling == "none"
    assert fitted_preprocessor.named_transformers_["num"].named_steps["imputer"].strategy == "mean"
    assert fitted_preprocessor.named_transformers_["cat"].named_steps["encoder"].handle_unknown == "ignore"


def test_approved_analysis_plan_persists_feature_selection(monkeypatch):
    captured = {}
    run = SimpleNamespace(id="run-1", session_id="session-1", progress_percent=10)
    monkeypatch.setattr(executor, "get_run", lambda *_: run)
    monkeypatch.setattr(
        executor, "_load_raw",
        lambda *_: pd.DataFrame({"signal": [0, 1, 2, 3], "target": [0, 1, 0, 1]}),
    )
    monkeypatch.setattr(executor, "create_plan", lambda _db, **kwargs: captured.update(kwargs) or SimpleNamespace(id="plan-1"))
    monkeypatch.setattr(executor, "emit_event", lambda *_args, **_kwargs: None)

    result = executor._tool_propose_plan(
        "session-1",
        {
            "target_column": "target",
            "task_type": "classification",
            "feature_selection": {"method": "variance_filter"},
            "model_selection": ["DecisionTree"],
            "cv_folds": 3,
            "cv_scoring": "F1_Macro",
            "tuning_enabled": False,
            "preprocessing": {
                "numeric_imputation": "mean",
                "scaling": "none",
            },
        },
        object(),
        run_id="run-1",
    )

    assert captured["plan_json"]["feature_selection"] == {
        "method": "variance_filter", "threshold": 0.0, "min_features": 1,
    }
    assert result["feature_selection"] == captured["plan_json"]["feature_selection"]
    assert captured["plan_json"]["model_selection"] == ["DecisionTree"]
    assert result["training_controls"]["cv_folds"] == 3
    assert captured["plan_json"]["preprocessing"] == {
        "numeric_imputation": "mean", "scaling": "none",
    }
    assert result["preprocessing"] == captured["plan_json"]["preprocessing"]


def test_approved_plan_passes_feature_selection_to_rerun_training(monkeypatch):
    from app.db import crud

    run = SimpleNamespace(id="run-1", session_id="session-1")
    plan = SimpleNamespace(
        approval_status="approved",
        plan_json={
            "target_column": "target",
            "task_type": "classification",
            "feature_selection": {
                "method": "univariate_test", "top_k": 2, "min_features": 1,
            },
            "model_selection": ["DecisionTree"],
            "cv_folds": 3,
            "cv_scoring": "F1_Macro",
            "tuning_enabled": False,
            "preprocessing": {"numeric_imputation": "mean", "scaling": "none"},
        },
    )
    session = SimpleNamespace(id="session-1", target_column="target", user_id="user-1")
    session_reads = iter([session, None])
    captured = {}
    monkeypatch.setattr(executor, "_check_run_cancellation", lambda *_: None)
    monkeypatch.setattr(executor, "get_run", lambda *_: run)
    monkeypatch.setattr(crud, "get_latest_plan_for_run", lambda *_: plan)
    monkeypatch.setattr(executor, "get_session", lambda *_: next(session_reads))
    monkeypatch.setattr(executor, "_tool_set_target_column", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(executor, "_tool_run_eda", lambda *_args, **_kwargs: {"status": "success"})
    monkeypatch.setattr(executor, "_tool_run_preprocessing", lambda *_args, **_kwargs: {"status": "success"})
    monkeypatch.setattr(
        executor,
        "_tool_train_models",
        lambda _session, args, *_args, **_kwargs: captured.update(args) or {
            "status": "success", "best_model": "DecisionTree", "task_type": "classification",
        },
    )
    monkeypatch.setattr(executor, "_tool_generate_report", lambda *_args, **_kwargs: {"status": "success"})
    monkeypatch.setattr(executor, "_load_state", lambda *_: {})
    monkeypatch.setattr(executor, "_save_state", lambda *_: None)
    monkeypatch.setattr(executor, "emit_event", lambda *_args, **_kwargs: None)

    result = executor._tool_rerun_pipeline("session-1", {}, object(), run_id="run-1")

    assert result["status"] == "success"
    assert captured["feature_selection"] == plan.plan_json["feature_selection"]
    assert captured["model_selection"] == ["DecisionTree"]
    assert captured["cv_folds"] == 3
    assert captured["cv_scoring"] == "F1_Macro"
    assert captured["tuning_enabled"] is False
    assert captured["preprocessing"] == plan.plan_json["preprocessing"]


@pytest.mark.parametrize("method", tuple(SELECTOR_CONFIGS))
def test_every_selector_trains_inside_the_actual_classifier_pipeline(monkeypatch, method):
    X, y = _dataset()
    config = SELECTOR_CONFIGS[method]
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    _quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        X,
        y,
        build_preprocessor(X)[0],
        "classification",
        feature_selection_config=config,
    )

    selection = result["feature_selection"]
    assert result["best_model"].named_steps["feature_selection"].method == method
    assert selection["enabled"] is True
    assert selection["retained_features"] >= 1
    assert selection["input_features"] >= selection["retained_features"]
    assert selection["fit_partition"] == "all_rows_after_evaluation"
    assert selection["summary_scope"] == "production_refit"
    assert selection["evaluation_summary"]["fit_partition"] == (
        "training_partition_excluding_holdout")
    assert len(selection["cross_validation_folds"]) >= 2
    assert all(
        fold["fit_rows"] < selection["cross_validation_fit_rows"]
        for fold in selection["cross_validation_folds"]
    )


@pytest.mark.parametrize("method", tuple(SELECTOR_CONFIGS))
def test_every_selector_accepts_numeric_regression_targets(method):
    X, y = _dataset(task_type="regression")
    preprocessor = build_preprocessor(X)[0]
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("feature_selection", feature_selection.TrainingFeatureSelector(
            **SELECTOR_CONFIGS[method],
            task_type="regression",
        )),
        ("model_input", "passthrough"),
        ("model", LinearRegression()),
    ])
    pipeline.fit(X, y)
    assert pipeline.named_steps["feature_selection"].n_features_selected_ >= 1
    assert len(pipeline.predict(X)) == len(X)


def test_selector_fits_exclude_holdout_until_production_refit(monkeypatch):
    X, y = _dataset()
    original_split = trainer._split_data
    X_train, X_holdout, y_train, _ = original_split(X, y, "classification")
    training_ids = set(X_train["row_id"].astype(int))
    holdout_ids = set(X_holdout["row_id"].astype(int))
    events = {"latest_rows": (), "selector_fits": []}

    original_preprocessor_fit = IntelligentPreprocessor._fit_transform_state

    def record_preprocessor_fit(self, values, target=None, **kwargs):
        events["latest_rows"] = tuple(values["row_id"].astype(int))
        return original_preprocessor_fit(self, values, target, **kwargs)

    original_selector_fit = feature_selection.TrainingFeatureSelector.fit

    def record_selector_fit(self, values, target=None):
        events["selector_fits"].append({
            "selector": self,
            "rows": events["latest_rows"],
            "target": tuple(np.asarray(target).tolist()),
        })
        return original_selector_fit(self, values, target)

    monkeypatch.setattr(IntelligentPreprocessor, "_fit_transform_state", record_preprocessor_fit)
    monkeypatch.setattr(feature_selection.TrainingFeatureSelector, "fit", record_selector_fit)
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    _quiet_training(monkeypatch)

    result = trainer.train_and_evaluate(
        X, y, build_preprocessor(X)[0], "classification",
        feature_selection_config=SELECTOR_CONFIGS["mutual_information"],
    )

    # CR10: CV folds + evaluation fit + final production refit on all rows.
    assert len(events["selector_fits"]) == len(result["feature_selection"]["cross_validation_folds"]) + 2
    assert len({id(event["selector"]) for event in events["selector_fits"]}) == len(events["selector_fits"])
    # Every selection/evaluation fit excludes the holdout; only the final
    # post-evaluation production refit sees all rows.
    assert all(set(event["rows"]).issubset(training_ids) for event in events["selector_fits"][:-1])
    assert all(set(event["rows"]).isdisjoint(holdout_ids) for event in events["selector_fits"][:-1])
    assert set(events["selector_fits"][-1]["rows"]) == training_ids | holdout_ids
    for event in events["selector_fits"]:
        expected = tuple(y.loc[list(event["rows"])].tolist())
        assert event["target"] == expected
    assert set(events["selector_fits"][-2]["rows"]) == training_ids
    assert result["best_model"].named_steps["feature_selection"].n_samples_fit_ == len(X)
    assert result["feature_selection"]["fit_rows"] == len(X)
    assert result["feature_selection"]["evaluation_summary"][
        "fit_rows"] == len(X_train)
    assert not set(X_holdout["row_id"]).intersection(
        value for fold in result["feature_selection"]["cross_validation_folds"]
        for value in fold.get("row_ids", [])
    )


def test_optuna_evaluates_the_selector_inside_each_training_fold(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier

    # XOR target: a depth-1 default cannot learn it, the tuned depth-3
    # forest can, so the tuned params are genuinely retained (ML-14).
    rng = np.random.default_rng(11)
    signal = rng.normal(size=80)
    partner = rng.normal(size=80)
    X = pd.DataFrame({
        "row_id": np.arange(80),
        "signal": signal,
        "partner": partner,
        "noise": rng.normal(size=80),
    })
    y = pd.Series(((signal > 0) != (partner > 0)).astype(int), name="target")
    X_train, X_holdout, y_train, _ = trainer._split_data(X, y, "classification")
    holdout_ids = set(X_holdout["row_id"].astype(int))
    events = {"latest_rows": (), "selector_rows": []}
    original_preprocessor_fit = IntelligentPreprocessor._fit_transform_state
    original_selector_fit = feature_selection.TrainingFeatureSelector.fit

    def capture_preprocessor(self, values, target=None, **kwargs):
        events["latest_rows"] = tuple(values["row_id"].astype(int))
        return original_preprocessor_fit(self, values, target, **kwargs)

    def capture_selector(self, values, target=None):
        events["selector_rows"].append((self, events["latest_rows"]))
        return original_selector_fit(self, values, target)

    class Trial:
        def suggest_int(self, _name, low, _high):
            return low

        def suggest_float(self, _name, low, _high, **_kwargs):
            return low

    class Study:
        best_params = {"n_estimators": 50, "max_depth": 3, "min_samples_split": 2}
        trials = []
        best_value = None

        def optimize(self, objective, **_kwargs):
            value = objective(Trial())
            self.trials = [SimpleNamespace(value=value)]
            self.best_value = value

    monkeypatch.setattr(IntelligentPreprocessor, "_fit_transform_state", capture_preprocessor)
    monkeypatch.setattr(feature_selection.TrainingFeatureSelector, "fit", capture_selector)
    monkeypatch.setattr(trainer.optuna, "create_study", lambda **_kwargs: Study())

    tuned, params = trainer._tune_with_optuna(
        build_preprocessor(X)[0],
        RandomForestClassifier(n_estimators=1, max_depth=1, random_state=4),
        X_train,
        y_train,
        "classification",
        "F1_Weighted",
        feature_selection_config=SELECTOR_CONFIGS["variance_filter"],
    )

    assert params["n_estimators"] == 50
    assert tuned.n_estimators == 50
    # True-default baseline CV (5 folds) + one tuned trial (5 folds).
    assert len(events["selector_rows"]) == 10
    assert all(set(rows).isdisjoint(holdout_ids) for _, rows in events["selector_rows"])
    assert len({id(selector) for selector, _ in events["selector_rows"]}) == 10


def test_fitted_selector_round_trips_and_prediction_reuses_it(monkeypatch, tmp_path):
    X, y = _dataset()
    preprocessor = build_preprocessor(X)[0]
    pipeline = trainer._pipeline(
        preprocessor,
        DecisionTreeClassifier(random_state=7),
        feature_selection_config=feature_selection.selector_config_dict(
            SELECTOR_CONFIGS["mutual_information"]
        ),
        task_type="classification",
    )
    pipeline.fit(X, y)
    selection_metadata = trainer._feature_selection_summary(
        pipeline, fit_rows=len(X), include_scores=True
    )
    expected = pipeline.predict(X.iloc[:3])
    artifact_path = tmp_path / "selected-model.pkl"
    joblib.dump({
        "artifact_format_version": 1,
        "pipeline": pipeline,
        "target_encoder": None,
        "task_type": "classification",
        "input_columns": list(X.columns),
        "feature_selection": selection_metadata,
    }, artifact_path)
    model_version = SimpleNamespace(
        id="model-1",
        model_name="DecisionTree",
        artifact_uri=str(artifact_path),
        schema_json={column: str(dtype) for column, dtype in X.dtypes.items()},
    )
    monkeypatch.setattr(inference_service, "get_model_version", lambda *_: model_version)
    monkeypatch.setattr(inference_service, "_validated_artifact_path", lambda path: tmp_path / "selected-model.pkl")

    records = [
        {
            # M8: non-finite numerics are rejected; explicit null is
            # the imputation signal (JSON has no NaN either).
            key: (None if isinstance(value, float)
                  and not np.isfinite(value) else value)
            for key, value in record.items()
        }
        for record in X.iloc[:3].loc[:, list(reversed(X.columns))]
        .to_dict(orient="records")
    ]
    result = inference_service.run_inference(object(), "model-1", records)

    reloaded = joblib.load(artifact_path)
    assert reloaded["feature_selection"]["selected_feature_names"] == selection_metadata["selected_feature_names"]
    assert result.predictions == expected.tolist()
    assert reloaded["pipeline"].named_steps["feature_selection"].n_features_selected_ == selection_metadata["retained_features"]


def test_disabled_configuration_leaves_pipeline_without_selector(monkeypatch):
    X, _ = _dataset()
    pipeline = trainer._pipeline(build_preprocessor(X)[0], DecisionTreeClassifier())
    assert "feature_selection" not in pipeline.named_steps


def test_explicit_selector_failure_does_not_fall_back_to_unselected_training(monkeypatch):
    X, y = _dataset()
    monkeypatch.setattr(
        trainer,
        "get_candidate_models",
        lambda *_args, **_kwargs: [("DecisionTree", DecisionTreeClassifier(random_state=7))],
    )
    _quiet_training(monkeypatch)

    with pytest.raises(feature_selection.FeatureSelectionError, match="below min_features"):
        trainer.train_and_evaluate(
            X,
            y,
            build_preprocessor(X)[0],
            "classification",
            feature_selection_config={
                "method": "variance_filter",
                "threshold": 1_000_000,
                "min_features": 1,
            },
        )
