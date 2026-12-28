# ADR 0001: Refit and evaluation policy

- Model selection and tuning use cross-validation on the training partition only.
- Holdout metrics come from a pipeline fitted only on training rows; holdout never selects models, feature-selection methods, or fallbacks.
- Without explicit Feature Selection configuration, the production artifact is refit on all available rows only after holdout evaluation is complete. Its recorded holdout metrics therefore describe the training-only evaluation pipeline, not the refit artifact.
- With explicit Feature Selection configuration, the evaluated training-only pipeline is preserved as the artifact to avoid holdout leakage through selector refitting.
- Seeds: `RANDOM_STATE` governs splits, CV, sampling, permutation importance, estimator defaults, and Optuna TPE sampling. Record seed/config in execution metadata where available.
- Group/time-aware splitting is not yet a supported configuration; datasets with repeated entities or temporal dependence must not be presented as leakage-safe until that configuration exists.
