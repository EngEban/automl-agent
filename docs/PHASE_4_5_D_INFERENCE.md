# Composite new-row inference

The artifact API resolves the exact stage references recorded in a successfully completed composition. It uses the existing targetless model loader and manifest compatibility policy. Training results are referenced through their registered metadata and are not loaded into the prediction matrix.

Use `GET /api/artifacts/{session_id}/composite/{run_id}` to inspect the saved schemas and capabilities. Submit `{"records": [...]}` to `POST /api/artifacts/{session_id}/composite/{run_id}/predict`. Each record must contain the saved input columns. Columns are reordered to the saved schema, while output row indices retain request order. The response contains coordinates, cluster assignments, component names, and bounded execution diagnostics.

The fitted preprocessing pipeline transforms each batch, followed by the fitted reduction estimator and the clustering estimator. K-Means, MiniBatch K-Means, and Birch support assignment when their manifests declare it. DBSCAN and Agglomerative remain available for inspection and return an unsupported-operation response for prediction.

Requests are limited to 1,000 rows and the smaller of the saved memory budget and 128 MiB. Preflight estimates include input, response, preprocessing, reduction workspace, and clustering prediction workspace. Batches contain at most 64 rows and can shrink to fit the estimate. NMF processes the entire request together because its iterative stopping criterion can depend on the batch. Requests exceeding its budget are rejected. Estimates are conservative approximations, not measurements or process-wide memory limits. The HTTP framework parses the request before service-level memory checks.

No prediction history or raw request records are persisted. Composite UI integration remains outside this phase. Independent ownership and filesystem security verification remains outstanding and was not performed in this phase.
