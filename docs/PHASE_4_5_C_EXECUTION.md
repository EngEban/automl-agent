# Composite dimensionality reduction and clustering

The targetless run accepts the existing explicit composition configuration. The worker loads the dataset once, prepares shared features once, fits dimensionality reduction, and passes the resulting component matrix and row mapping directly to clustering. The API may separately load data for request validation through its existing path.

## Resource estimates

The worker estimates preparation, reduction, clustering, and publication peaks before fitting. Estimates include retained source data, prepared features, component output, row mapping, fitted reduction state, clustering workspace, and publication buffers. The largest phase estimate is compared with the configured memory budget. These estimates are conservative approximations and do not enforce a process-wide memory limit. Estimator cancellation is cooperative at supported checkpoints.

## Results and failure handling

Both stages use the existing model and result artifact formats. The clustering artifacts reference the reduction artifacts, and the run records stage status and bounded provenance. Publication uses a database transaction and tracks files created by the current attempt for cleanup on failure. Individual file publication uses the existing storage mechanisms. A process crash can leave orphaned files because filesystem and database operations do not share a transaction.

This phase leaves composite inference and dedicated UI integration outside its scope. Ownership and filesystem security verification remain outstanding and were not performed in this phase.
