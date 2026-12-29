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
- Unsigned legacy artifacts (BE-17): rejected by default everywhere, including local development. They load only with the explicit operator acknowledgement `ALLOW_UNSIGNED_LEGACY_ARTIFACTS=true` together with `REQUIRE_SIGNED_ARTIFACTS=false` on a non-remote deployment; startup refuses the flag remotely. Operators should retrain or re-export them, then turn the flag back off. No mass migration/retraining is performed automatically.
- Binding (BE-14): newly signed artifacts record `_bound_path` (storage-relative location) plus owner/session/run metadata at the sign sites that know them, all inside the MAC. Verification rejects a file+sidecar transplanted to a different bound path and expected owner/session/run metadata that is present but different. Legacy sidecars signed before binding (no `_bound_path`/owner metadata) still verify; they gain binding when the producing flow rewrites them (dataset-cache rebuild, retraining, new preview). This is the migration path — do not bulk re-sign unknown files.
- Load sites (BE-15) deserialize from single-handle verified bytes (`read_verified_artifact_bytes`), never verify-then-reopen. Dataset caches and UCI previews are published temp → sign bound to the final path → atomic rename under a per-destination lock, so a published cache is never unsigned and concurrent publishers cannot interleave a mismatched data/sidecar pair.
- Dataset caches are rebuildable: unsigned/tampered caches are not trusted remotely; callers with a source rebuild, API-only readers reject.
- Rollback: reverting code leaves sidecars harmless. Do not delete sidecars while signed-artifact verification is enabled. Rotating the signing key requires re-signing only artifacts whose provenance is independently verified, or retraining; never bulk-sign unknown files.
