# Artifact trust design (Phase 1.4)

## Inventory of deserialization paths
- Supervised model bundles: `inference_service` joblib loads (prediction and explanation).
- Targetless model/result bundles: `targetless_artifacts` joblib load after manifest/digest preflight.
- Dataset caches: `raw.pkl` read in executor/core/sessions/visualizations.
- UCI preview cache and UCI worker result: pickle files under storage/temp.
- Writes: core supervised dump, targetless/composition dumps, legacy analyze dump, dataset `to_pickle`, preprocessor/target dumps (not currently loaded by a product path).

## Design
- New artifacts are signed after writing with HMAC-SHA256 in a sidecar `<file>.sig.json`.
- The MAC binds file bytes (SHA-256), file name, artifact kind, and caller-supplied critical metadata (for example manifest digest/task/estimator where available).
- `ARTIFACT_SIGNING_KEY` is dedicated and must differ from JWT/Fernet keys in remote deployments. Local development derives a domain-separated key from `SECRET_KEY` only when no dedicated key is configured.
- Verification checks regular-file status, maximum size, sidecar shape, metadata, and MAC with constant-time comparison before any pickle/joblib deserialization.
- Tampered signed artifacts are always rejected.
- Unsigned legacy artifacts: rejected in remote deployments and when `REQUIRE_SIGNED_ARTIFACTS=true`. In explicitly local development they may load with a warning so existing models are not silently destroyed; operators should retrain or re-export them, then enable `REQUIRE_SIGNED_ARTIFACTS=true`. No mass migration/retraining is performed automatically.
- Dataset caches are rebuildable: unsigned/tampered caches are not trusted remotely; callers with a source rebuild, API-only readers reject.
- Rollback: reverting code leaves sidecars harmless. Do not delete sidecars while signed-artifact verification is enabled. Rotating the signing key requires re-signing only artifacts whose provenance is independently verified, or retraining; never bulk-sign unknown files.
