# Melyron Pipeline Agent

This document describes the in-product Pipeline Agent. It is not a coding-agent guide. Repository contributor instructions are in the root [AGENTS.md](../AGENTS.md).

## Architecture

The Pipeline Agent is implemented in `backend/app/agents/pipeline_agent`. The chat API creates an owner-scoped `AnalysisRun` and queues `run_agent_task`. A Celery worker resolves the user's Pipeline Agent provider assignment, runs a bounded tool-calling loop, persists messages and ordered run events, and records a terminal or waiting state.

The Agent coordinates a workflow; it is not the machine-learning implementation. Its fixed tools call backend services. Training, evaluation, model persistence, and report generation use the shared deterministic Core Execution Service also used by Standard AutoML.

## Simple and Advanced modes

- **Simple** accepts a natural-language message without `analysis_options`. The Agent chooses among its tools based on the request and available state.
- **Advanced** accepts the same message plus validated `analysis_options` such as target/task, feature selection, preprocessing, model candidates, cross-validation, and bounded tuning. Options are validated against the dataset and cannot be supplied in Simple mode.
- Both modes use the same authenticated run lifecycle, provider resolution, tool allowlist, and deterministic execution services.

An Agent provider is required to run the orchestration loop. Agent execution is recorded with provenance origin `agent` and `execution_provider_required: true`. Provider identity is recorded as safe attribution; secret values are not included. See [API.md](API.md) for request and response contracts.

## Tool registry and boundaries

Tool names and JSON schemas are registered in `pipeline_agent/tools.py`. The executor rejects unknown tools and malformed arguments, and rechecks the owned session and run before operations.

| Tool | Boundary |
| --- | --- |
| `get_session_status` | Read saved pipeline state, target/task information, model metrics, and artifact types. |
| `inspect_dataset` | Read profile, shape, types, missingness, cardinality, quality warnings, and target suggestions. Raw sample rows are never returned to the model or stored in Agent history; inspect examples in the authenticated dataset UI. |
| `run_eda` | Compute descriptive exploratory analysis and save its summary/figures; does not train models. |
| `run_preprocessing` | Validate and save a preprocessing blueprint for an existing target; learned preprocessing values are fit in training folds during training. |
| `set_target_column` | Set an existing dataset column as the selected prediction target. |
| `train_models` | Call the shared Core Execution Service for validated model training and evaluation; requires trusted run context. |
| `recommend_feature_selection` | In Advanced Mode, persist a pending proposal without fitting a selector. The result includes a durable recommendation ID; the tool cannot approve it. `train_models` can consume that ID only after the authenticated owner has approved it through the recommendation API. |
| `run_clustering` | Run only for an explicit clustering/grouping request. Accepts a stable ID from the five implemented clustering estimators, selected features, an optional evaluation-only label, and allowlisted parameters; validates and executes through the targetless Core service in the Agent run context. |
| `run_anomaly_detection` | Run only for an explicit anomaly/outlier request. Accepts one of the four anomaly catalog IDs, selected features, optional evaluation-only label with an explicit anomaly-value mapping, and allowlisted parameters; validates and executes through the same targetless service. LOF novelty mode is respected. |
| `propose_plan` | Create a bounded plan that can wait for explicit owner approval before execution. |
| `rerun_pipeline` | Repeat the supported training workflow using validated options and run context. |
| `generate_report` | Generate and register a report using the standard report service and saved pipeline facts. |
| `get_operations_log` | Read recorded preprocessing/analysis operations. |
| `load_from_kaggle` | Load a dataset through the configured Kaggle connector for an owned session. |
| `inspect_image_dataset` | Image sessions only: class distribution, imbalance, duplicates, dimensions, and quality issues. Read-only. |
| `recommend_image_config` | Recommend a V1 image architecture/config with rationale; does not train and never enables pretrained downloads silently. |
| `propose_image_training_plan` | Save an image training workflow as a pending plan for explicit owner approval; never starts training. |
| `start_image_training` | Queue training only from the owner-approved plan of the current run, unchanged; refuses without durable approval. |
| `get_image_training_status` | Monitor the latest image run (status, progress, epoch metrics). |
| `explain_image_results` | Explain the newest registered image model's recorded evaluation and top confusions. |
| `list_image_models` / `image_prediction_help` | List registered image versions; explain Playground single/batch prediction (chat does not run inference). |
| `generate_image_notebook` | Generate the portable notebook locally from a completed run's recorded config; no external upload. Colab/Kaggle handoff needs explicit user action. |
| `profile_image_dataset` | Bounded image quality/representation profile (near-duplicates, blur/brightness, PCA/clustering/anomaly summary); read-only. |
| `recommend_image_automl` | Recommend bounded image AutoML candidates; benchmark training still requires explicit confirmation outside chat. |
| `compare_image_runs` | Compare recorded image run metrics/configs; does not train or adopt a model. |

The same Agent serves both modalities: trusted planning reads the session's explicit `modality` and only enables that modality's tools (Arabic and English image requests are both recognized). Tabular tools refuse image sessions and image tools refuse tabular sessions. No Agent tool uploads data externally, registers/activates/archives/deletes a model, or deletes/relabels data.

Tool parameter schemas disallow additional properties and bound user-selectable values. Dataset paths and artifacts are validated by their owning services; the Agent does not execute model-produced Python or shell commands.

## Provider resolution

Provider profiles and role assignments are managed through the authenticated AI Provider Settings API. Each run resolves the current user's assignment and checks connection status and required model capabilities before making the provider call. The Pipeline Agent requires chat completion and tool-calling capability. Credentials are decrypted only for the provider request and are not exposed in API responses or provenance.

Optional Standard AutoML planning also uses the user's Pipeline Agent assignment, but it is a separate workflow: it receives a user request and bounded dataset metadata, returns validated settings and an approval receipt, and does not create a run. Standard execution after approval does not require an execution provider. Details are in [Architecture](ARCHITECTURE.md).

The provider schema still includes the legacy role value `report_agent`. It is not an active report-generation component; current reports use the standard report service.

## Run lifecycle, cancellation, and retries

The API creates a run and initial events before dispatching to Celery. The worker obtains an attempt-scoped Redis lease, claims the run, and renews its heartbeat. Run status and event history are durable in PostgreSQL; the frontend can page history or resume the SSE stream with `Last-Event-ID`.

Cancellation is cooperative. A request is recorded and checked at safe execution checkpoints. The worker does not forcibly terminate an in-progress model operation. Completed outputs may remain available when a later stage fails; run state can therefore report partial completion.

The public queued-run retry endpoint only redelivers an unclaimed queued task when no execution lease exists. It is bounded and does not restart a run that has started or reached a terminal state. Agent side effects are not automatically replayed as a failed worker retry.

## Shared Core Execution Service and reports

`app.services.core_execution_service` owns dataset loading, configuration validation/adaptation, deterministic training/evaluation, persistence of operations/experiments/model versions/artifacts, and standard report generation. The Pipeline Agent executor is an adapter around those services; Standard AutoML calls them directly.

There is no active separate Report Agent or LangGraph report workflow. The standard report service builds a report from recorded dataset, EDA, preprocessing, and training facts. The report generator does not claim an operation occurred unless that fact is represented in the saved workflow results.

## Dimensionality reduction

The Pipeline Agent exposes `run_dimensionality_reduction` for explicit requests and `propose_dimensionality_reduction_plan` for requests that require review first. Both use catalog estimator IDs, selected features, supported parameters, and targetless preprocessing. Server resource limits remain authoritative.

For an explicit request to reduce dimensions and then cluster, the Agent proposes a composition with `propose_composition_plan`. After approval, `run_composition` executes the saved configuration through the existing targetless service. Independent reduction and clustering requests retain their own tools.

The proposal uses the existing run plan and approval workflow. Execution compares the validated configuration with the approved configuration. Missing targets and failed supervised operations never select reduction. The Agent returns bounded dimensions, diagnostics, warnings, resource information, artifact references, and links to Results and Visualization Lab. Reduction produces continuous coordinates and may lose information. It never automatically starts clustering.

## Validation and safety constraints

- Every tool execution is tied to an authenticated owner, their dataset session, and (for run operations) the matching AnalysisRun.
- Target columns must exist in the dataset; task type, model choices, preprocessing, feature selection, and training controls are validated against the actual schema and task.
- A missing target does not authorize clustering or anomaly detection. Both use the explicit feature-only targetless contract, exclude any evaluation label from fitting, and preserve source-row mapping. Anomaly evaluation requires an explicit value that means anomaly; the Agent must not guess it.
- Training uses existing leakage-aware splits and preprocessing; dataset sampling and memory safeguards remain enforced in the core services.
- Tool names and arguments are allowlisted; tool and iteration limits bound the orchestration loop.
- Cancellation is observed between operations; run events are persisted before they are streamed.
- A proposal ID, copied selector settings, or an Agent conversation response cannot authorize Advanced Feature Selection. Training checks the durable owner-scoped approval, freshness, policy and request context, then consumes it once for the claimed run.
- Standard AutoML can execute without an LLM provider. AI planning is optional and requires explicit user approval before execution.

## Advanced image gap tools

The unified optional Agent can inspect dataset versions, asynchronous import status, recorded image errors, resume eligibility, and ONNX/deployment readiness. These tools are read-only: adaptive training, cancellation, resume, model activation, export, and external operations require explicit user action/approval outside chat.
