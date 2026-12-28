"""Phase-1 repair-program regression tests (see REPAIR_PROGRAM_AR.md)."""
from __future__ import annotations

import pytest

from app.core.source_url import (
    safe_source_url,
    sanitize_source_path,
    scrub_sensitive,
    url_has_secret,
)
from app.services.dataset_import_service import _sanitize_request

SECRET = "s3cr3t-value"


@pytest.mark.parametrize(
    "raw",
    [
        f"example.com/data.csv?token={SECRET}",
        f"//example.com/data.csv?token={SECRET}",
        f"example.com/x.csv#token={SECRET}",
        f"user:{SECRET}@example.com/data.csv",
        f"https://user:{SECRET}@example.com/data.csv?sig={SECRET}",
    ],
)
def test_cr3_01_schemeless_signed_url_never_persists_plaintext(raw):
    assert url_has_secret(raw) is True
    cleaned = safe_source_url(raw)
    assert SECRET not in cleaned
    assert "?" not in cleaned and "#" not in cleaned and "@" not in cleaned
    assert SECRET not in str(sanitize_source_path(raw))


def test_cr3_01_plain_paths_and_filenames_pass_through():
    assert sanitize_source_path("/srv/data/file.csv") == "/srv/data/file.csv"
    assert sanitize_source_path("data/file.csv") == "data/file.csv"
    assert url_has_secret("owner/dataset-name") is False


def test_cr3_01_scrub_embedded_urls_and_sensitive_pairs_in_text():
    text = (
        f"see example.com/data.csv?token={SECRET} or "
        f"https://example.com/a.csv?auth={SECRET} (key={SECRET})"
    )
    cleaned = scrub_sensitive({"notes": text, "auth": SECRET, "keep": "yes"})
    assert SECRET not in str(cleaned)
    assert cleaned["keep"] == "yes"
    assert "auth" not in cleaned


def test_cr3_01_import_request_scrubs_free_text_fields(monkeypatch):
    monkeypatch.setattr(
        "app.services.dataset_import_service.encrypt_provider_credential",
        lambda url: ("ciphertext", "v1"),
    )
    clean, ciphertext, _version, _secret = _sanitize_request(
        "tabular",
        "url",
        {
            "name": f"from example.com/d.csv?token={SECRET}",
            "notes": f"mirror //example.com/d.csv#token={SECRET}",
            "url": f"example.com/d.csv?token={SECRET}",
        },
    )
    assert SECRET not in str(clean)
    assert ciphertext == "ciphertext"
    assert clean["url"] == "example.com/d.csv"


def test_cr3_benchmark_nan_metric_fails_candidate_never_crowned(monkeypatch):
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge

    from app.core import trainer as trainer_mod
    from app.core.feature_selection_benchmark import (
        BenchmarkCandidateOutcome,
        BenchmarkCandidateSpec,
        rank_candidates,
        run_benchmark,
    )
    from app.core.preprocessing import build_preprocessor

    # Ranking defence: a stored NaN mean can never rank first in RMSE.
    nan_outcome = BenchmarkCandidateOutcome(
        position=0, method="baseline", status="completed",
        primary_metric_mean=float("nan"),
    )
    good_outcome = BenchmarkCandidateOutcome(
        position=1, method="variance", status="completed",
        primary_metric_mean=2.5,
    )
    rank_candidates([nan_outcome, good_outcome], primary_metric="RMSE")
    assert good_outcome.rank == 1 and good_outcome.is_best
    assert nan_outcome.rank is None and not nan_outcome.is_best

    # Engine: NaN fold metrics fail the candidate outright.
    rng = np.random.RandomState(3)
    X = pd.DataFrame({"a": rng.randn(60), "b": rng.randn(60)})
    y = pd.Series(rng.randn(60), name="target")
    preprocessor, _ = build_preprocessor(X, {})
    monkeypatch.setattr(
        trainer_mod,
        "_calculate_metrics",
        lambda *_args, **_kwargs: {"RMSE": float("nan"), "MAE": 1.0, "R2": 0.0},
    )
    outcomes = run_benchmark(
        X_train=X, y_train=y, preprocessor=preprocessor, model=Ridge(),
        task_type="regression", cv_folds=3, cv_scoring="RMSE",
        random_state=42,
        candidates=[BenchmarkCandidateSpec(0, "baseline", None)],
    )
    assert outcomes[0].status == "failed"
    assert outcomes[0].error_code == "non_finite_metric"
    assert outcomes[0].rank is None and not outcomes[0].is_best
    assert outcomes[0].primary_metric_mean is None


def _group_frame(rows_per_group: int = 10, groups: int = 10):
    import numpy as np
    import pandas as pd

    rng = np.random.RandomState(11)
    frame = pd.DataFrame(
        {
            "signal": rng.randn(rows_per_group * groups),
            "grp": [f"g{i}" for i in range(groups) for _ in range(rows_per_group)],
        }
    )
    frame["target"] = (frame["signal"] > 0).astype(int)
    return frame


def test_cr2_policy_partition_uses_group_holdout_not_random():
    from app.config.settings import settings
    from app.core.split_strategy import holdout_indices
    from app.services.core_execution_service import _policy_training_partition

    frame = _group_frame()
    X, y = frame.drop(columns=["target"]), frame["target"]
    X_train, y_train, task = _policy_training_partition(
        X, y, task_type="classification", target_is_categorical=False,
        target_name="target", split_strategy="group", split_column="grp",
    )
    expected_idx, test_idx, _ = holdout_indices(
        X, y, strategy="group", split_column="grp",
        task_type="classification", test_size=float(settings.TEST_SIZE),
        random_state=int(settings.RANDOM_STATE),
    )
    assert task == "classification"
    assert list(X_train.index) == list(X.index[expected_idx])
    assert "grp" not in X_train.columns
    train_groups = set(frame.iloc[expected_idx]["grp"])
    test_groups = set(frame.iloc[test_idx]["grp"])
    assert train_groups.isdisjoint(test_groups)
    assert len(y_train) == len(expected_idx)


def test_cr1_notebook_reproduces_group_holdout_and_drops_split_column(
    tmp_path, monkeypatch
):
    import json

    from app.config.settings import settings
    from app.core import code_generator
    from app.core.code_generator import generate_notebook

    monkeypatch.setattr(code_generator.settings, "STORAGE_DIR", tmp_path)
    from app.core.split_strategy import holdout_indices

    frame = _group_frame()
    X, y = frame.drop(columns=["target"]), frame["target"]
    _train_idx, test_idx, _ = holdout_indices(
        X, y, strategy="group", split_column="grp",
        task_type="classification", test_size=float(settings.TEST_SIZE),
        random_state=int(settings.RANDOM_STATE),
    )
    frame.to_csv(tmp_path / "data.csv", index=False)
    notebook_path = generate_notebook(
        session_id="s1",
        dataset_filename="data.csv",
        target_column="target",
        task_type="classification",
        best_model_name="LogisticRegression",
        feature_selection={"enabled": False},
        preprocessing_config={},
        evaluation={
            "split_method": "group_holdout",
            "split_strategy": "group",
            "group_column": "grp",
            "test_size": float(settings.TEST_SIZE),
            "random_state": int(settings.RANDOM_STATE),
            "test_rows": int(len(test_idx)),
        },
    )
    notebook = json.loads(notebook_path.read_text())
    sources = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    split_cell = next(s for s in sources if "Prepare X/y" in s)
    assert "holdout_indices" in split_cell
    assert '\\"strategy\\": \\"group\\"' in "".join(sources)
    assert '\\"split_column\\": \\"grp\\"' in "".join(sources)

    # Execute config + load + split cells against the dataset.
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for source in sources:
        exec(compile(source, "<notebook-cell>", "exec"), namespace)
        if "Prepare X/y" in source:
            break
    assert "grp" not in namespace["X_train"].columns
    assert "grp" not in namespace["X"].columns
    assert len(namespace["X_test"]) == len(test_idx)
    train_groups = set(frame.iloc[namespace["X_train"].index]["grp"])
    test_groups = set(frame.iloc[namespace["X_test"].index]["grp"])
    assert train_groups.isdisjoint(test_groups)


def test_cr4_column_name_collisions_preserve_every_column():
    import pandas as pd

    from app.core.data_loader import _clean_columns, load_from_bytes

    frame = pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=["a b", "a_b", "a_b__2"])
    cleaned = _clean_columns(frame)
    assert len(set(cleaned.columns)) == 3
    assert cleaned.iloc[0].tolist() == [1, 2, 3]
    assert cleaned.attrs["column_renames"]

    loaded = load_from_bytes(b"a b,a_b,target\n1,2,0\n3,4,1\n5,6,0\n", "d.csv")
    assert len(set(loaded.columns)) == 3
    assert loaded.attrs["loading_metadata"]["column_renames"]


def test_cr4_preprocessor_int_str_and_reserved_prefix_columns():
    import numpy as np
    import pandas as pd

    from app.core.preprocessing import build_preprocessor

    rng = np.random.RandomState(5)
    frame = pd.DataFrame(
        {
            1: rng.randn(40),
            "1": rng.randn(40) + 10,
            "__automl_date_0_year": rng.choice(["x", "y"], 40),
            "when": pd.date_range("2024-01-01", periods=40, freq="D").astype(str),
        }
    )
    preprocessor, _ = build_preprocessor(frame, {})
    transformed = preprocessor.fit_transform(frame)
    assert transformed.shape[0] == 40
    sources = preprocessor.expanded_feature_sources_
    # Both 1 and "1" survive as distinct expanded features.
    assert list(sources.values()).count(1) == 1
    assert list(sources.values()).count("1") == 1
    # The reserved-prefix user column is categorical, not a date part.
    assert "__automl_date_0_year" in preprocessor.categorical_features_
    assert "__automl_date_0_year" not in preprocessor.date_feature_keys_
