"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { useEffect, useRef, useState } from "react";
import { UUID_PATTERN } from "../../lib/shared.ts";
import Link from "next/link";
import { ArrowLeft, Download, ExternalLink, RefreshCw, WandSparkles } from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert, Skeleton } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import { downloadModelRegistryArtifact, getModelRegistryDetail } from "@/features/models/model-registry-api";
import { hasRecordedMetadata, isCurrentModelRegistryRequest, modelArtifactLabel, modelLifecycleStatusLabel, modelLifecycleStatusTone, modelMetricSummary, modelRegistryFailureMessage, modelResultsHref } from "@/features/models/model-registry-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { ModelRegistryDetail } from "@/types/api";
import { featureSelectionDisplay, truncationNote } from "@/features/models/feature-selection-registry-state";
import styles from "./model-version-detail-page.module.css";
import dynamic from "next/dynamic";
// FE-16: image evaluation panel loads on demand.
const ImageEvaluationPanel = dynamic(
  () => import("@/features/image/image-panels").then((m) => m.ImageEvaluationPanel),
  { loading: () => <Skeleton /> },
);


interface DetailResult {
  key: string;
  state: "ready" | "error" | "cancelled";
  model?: ModelRegistryDetail;
  error?: string;
}

function displayValue(value: unknown): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (value === null || value === undefined) return "Not recorded";
  try {
    return JSON.stringify(value);
  } catch {
    return "Metadata unavailable";
  }
}

function MetadataTable({ title, values }: { title: string; values: Record<string, unknown> }) {
  const entries = Object.entries(values);
  return (
    <Card className="model-detail-card">
      <h2>{title}</h2>
      {!hasRecordedMetadata(values) ? <p className="model-detail-unavailable">No metadata was recorded for this version.</p> : (
        <dl className="model-detail-metadata">
          {entries.map(([key, value]) => <div key={key}><dt>{key.replaceAll("_", " ")}</dt><dd>{displayValue(value)}</dd></div>)}
        </dl>
      )}
    </Card>
  );
}

function FeatureSelectionCard({ model }: { model: ModelRegistryDetail }) {
  const display = featureSelectionDisplay(model);
  const { summary, execution, shadow } = display;
  const benchmark = execution?.benchmark_provenance;
  const fingerprint =
    execution?.dataset_fingerprint?.sha256 ?? shadow?.dataset_fingerprint?.sha256;
  const rankingAvailable = Boolean(
    summary &&
      summary.importance_scores_available !== false &&
      [...summary.selected.rows, ...summary.excluded.rows].some(
        (row) => row.rank != null || row.score != null,
      ),
  );
  const parameterEntries = Object.entries(summary?.configuration ?? {}).filter(
    ([, value]) => value !== null && value !== undefined,
  );
  return (
    <Card className="model-detail-card">
      <span className="section-overline">FEATURE SELECTION</span>
      <h2>{display.statusLabel}</h2>
      <dl className="model-detail-metadata">
        {display.sourceLabel && <div><dt>Source</dt><dd>{display.sourceLabel}</dd></div>}
        {execution?.outcome && <div><dt>Outcome</dt><dd>{execution.outcome}</dd></div>}
        {execution?.policy?.policy_version && (
          <div><dt>Policy</dt><dd>{execution.policy.policy_rule_id ?? "—"} · version {execution.policy.policy_version}</dd></div>
        )}
        {execution?.fallback_used != null && (
          <div><dt>Fallback used</dt><dd>{execution.fallback_used ? "Yes — see attempts" : "No"}</dd></div>
        )}
        {summary?.input_features != null && (
          <div><dt>Transformed features</dt><dd>{summary.input_features} in · {summary.retained_features ?? "—"} retained{summary.fit_rows != null ? ` · fitted on ${summary.fit_rows} training rows` : ""}</dd></div>
        )}
        {fingerprint && <div><dt>Dataset fingerprint</dt><dd><code>{fingerprint}</code></dd></div>}
        {benchmark && (
          <div><dt>Benchmark provenance</dt><dd>Benchmark <code>{benchmark.benchmark_id}</code>{benchmark.rank != null ? ` · rank ${benchmark.rank}` : ""}{benchmark.benchmark_fingerprint ? <> · fingerprint <code>{benchmark.benchmark_fingerprint}</code></> : null}</dd></div>
        )}
      </dl>
      {execution?.policy?.decision_reason && (
        <p className="model-detail-unavailable">Decision reason: {execution.policy.decision_reason}</p>
      )}
      {execution?.outcome === "opted_out" && (
        <p className="model-detail-unavailable">
          The user opted out of automatic feature selection
          {execution.opt_out?.reason ? `: ${execution.opt_out.reason}` : "."}
        </p>
      )}
      {parameterEntries.length > 0 && (
        <dl className="model-detail-metadata">
          {parameterEntries.map(([key, value]) => (
            <div key={key}><dt>{key.replaceAll("_", " ")}</dt><dd>{displayValue(value)}</dd></div>
          ))}
        </dl>
      )}
      {execution?.attempts && execution.attempts.length > 0 && (
        <>
          <h3>Selection attempts</h3>
          <ul>
            {execution.attempts.map((attempt, index) => (
              <li key={index}>
                #{attempt.attempt ?? index + 1} {attempt.method ?? "—"} → {attempt.status ?? "—"}
                {attempt.failure_category ? ` (${attempt.failure_category})` : ""}
                {attempt.final_effective_method ? " · final effective" : ""}
              </li>
            ))}
          </ul>
        </>
      )}
      {summary?.selection_order && summary.selection_order.length > 0 && (
        <>
          <h3>Selection order (no importance ranking)</h3>
          <ol>
            {summary.selection_order.map((step, index) => (
              <li key={index}>{step.action ?? "selected"}: {step.feature}</li>
            ))}
          </ol>
        </>
      )}
      {summary && summary.selected.rows.length > 0 && (
        <>
          <h3>Selected features ({summary.selected.shown} of {summary.selected.total})</h3>
          <ul>
            {summary.selected.rows.map((row) => (
              <li key={row.name}>
                <code>{row.name}</code>
                {row.source_feature ? <> ← {row.source_feature}</> : null}
                {rankingAvailable && row.rank != null ? <> · rank {row.rank}</> : null}
                {rankingAvailable && row.score != null ? <> · score {row.score}</> : null}
              </li>
            ))}
          </ul>
          {truncationNote(summary.selected) && (
            <p className="model-detail-unavailable">{truncationNote(summary.selected)}</p>
          )}
        </>
      )}
      {summary && summary.excluded.rows.length > 0 && (
        <>
          <h3>Excluded features ({summary.excluded.shown} of {summary.excluded.total})</h3>
          <ul>
            {summary.excluded.rows.map((row) => (
              <li key={row.name}>
                <code>{row.name}</code>
                {row.source_feature ? <> ← {row.source_feature}</> : null}
                {rankingAvailable && row.rank != null ? <> · rank {row.rank}</> : null}
                {row.reason ? <> · {row.reason}</> : null}
              </li>
            ))}
          </ul>
          {truncationNote(summary.excluded) && (
            <p className="model-detail-unavailable">{truncationNote(summary.excluded)}</p>
          )}
        </>
      )}
      {summary?.original_feature_mapping && (
        <p className="model-detail-unavailable">
          {summary.original_feature_mapping.available
            ? `Original-to-transformed mapping recorded for ${summary.original_feature_mapping.total} original features` +
              (summary.original_feature_mapping.display_truncated
                ? ` (this view shows the first ${summary.original_feature_mapping.shown}).`
                : ".")
            : "Original-to-transformed mapping was not available in the saved record."}
        </p>
      )}
      {shadow && (
        <p className="model-detail-unavailable">
          Shadow proposal (audit only, never applied): {shadow.proposed_method ?? "none"}
          {shadow.policy_version ? ` · policy version ${shadow.policy_version}` : ""}
          {shadow.decision_reason ? `. ${shadow.decision_reason}` : ""}
        </p>
      )}
    </Card>
  );
}

export function ModelVersionDetailPage({ modelVersionId }: { modelVersionId: string }) {
  const { accessToken, user, logout } = useAuth();
  const [reloadGeneration, setReloadGeneration] = useState(0);
  const [result, setResult] = useState<DetailResult | null>(null);
  const [downloadState, setDownloadState] = useState<"idle" | "loading" | "error">("idle");
  const [downloadError, setDownloadError] = useState("");
  const requestGeneration = useRef(0);
  const validId = UUID_PATTERN.test(modelVersionId);
  const requestKey = `${user?.id ?? ""}:${modelVersionId}:${reloadGeneration}`;
  const currentResult = result?.key === requestKey ? result : null;

  useEffect(() => {
    if (!accessToken || !validId) return;
    const requestId = ++requestGeneration.current;
    let active = true;
    const controller = new AbortController();
    getModelRegistryDetail(accessToken, modelVersionId, controller.signal)
      .then((model) => {
        if (!isCurrentModelRegistryRequest(active, requestId, requestGeneration.current)) return;
        setResult({ key: requestKey, state: "ready", model });
      })
      .catch((error: unknown) => {
        if (!isCurrentModelRegistryRequest(active, requestId, requestGeneration.current)) return;
        if (isApiCancelled(error)) {
          setResult({ key: requestKey, state: "cancelled" });
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          void logout();
          return;
        }
        setResult({ key: requestKey, state: "error", error: modelRegistryFailureMessage(error, { detail: true }) });
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [accessToken, logout, modelVersionId, requestKey, validId]);

  const model = currentResult?.state === "ready" ? currentResult.model : undefined;

  async function downloadArtifact() {
    if (!accessToken || !model) return;
    setDownloadState("loading");
    setDownloadError("");
    try {
      const file = await downloadModelRegistryArtifact(accessToken, model.id);
      const url = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = file.filename ?? `model_${model.id}.pkl`;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setDownloadState("idle");
    } catch (downloadFailure) {
      setDownloadState("error");
      setDownloadError(
        downloadFailure instanceof ApiError && downloadFailure.status === 404
          ? "The registered model artifact is missing or unavailable."
          : modelRegistryFailureMessage(downloadFailure, { detail: true }),
      );
    }
  }
  const error = !validId
    ? "The model version link contains an invalid identifier."
    : currentResult?.state === "error"
      ? currentResult.error ?? "Model version details could not be loaded."
      : "";
  const operationEntries = Object.entries(model?.supported_operations ?? {});
  const outputSemanticsEntries = Object.entries(model?.output_semantics ?? {});
  const dependencyEntries = Object.entries(model?.dependency_versions ?? {});

  return (
    <AppShell
      title="Model Version Details"
      eyebrow="MODEL REGISTRY"
      description="Inspect the metadata recorded for this model version. Model bundles are not loaded to render this page."
      breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Models", href: "/workspace/models" }, { label: "Version details" }]}
      activeItem="Models"
      homeHref="/workspace"
      actions={<div className="model-detail-actions"><Link className="button button-outline" href={`/workspace/playground?model_id=${encodeURIComponent(modelVersionId)}`}><WandSparkles size={14} aria-hidden="true" />Open in Playground</Link><Link className="button button-outline" href="/workspace/models"><ArrowLeft size={14} aria-hidden="true" />Back to models</Link></div>}
    >
      <div className={styles.page}>
      {error && (
        <div className="model-registry-error-row">
          <Alert tone="error" title="Model version unavailable">{error}</Alert>
          {validId && <Button type="button" variant="outline" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} onClick={() => setReloadGeneration((value) => value + 1)}>Try again</Button>}
        </div>
      )}
      {currentResult?.state === "cancelled" && (
        <div className="model-registry-error-row">
          <Alert tone="info" title="Model detail request cancelled">The request was stopped before this version loaded.</Alert>
          <Button type="button" variant="outline" leadingIcon={<RefreshCw size={14} aria-hidden="true" />} onClick={() => setReloadGeneration((value) => value + 1)}>Retry</Button>
        </div>
      )}
      {!model && !error && currentResult?.state !== "cancelled" && <div className="model-registry-skeleton" role="status" aria-label="Loading model version"><Skeleton /><Skeleton /><Skeleton /></div>}
      {model && (
        <div className="model-version-detail">
          <Card className="model-detail-summary">
            <div className="model-detail-title-row">
              <div>
                <span className="section-overline">{model.experiment_name ?? "Training experiment"}</span>
                <h2>{model.model_name ?? "Model name unavailable"} <span>v{model.version}</span></h2>
                <p>{model.dataset_name ?? "Dataset name unavailable"} · {model.task_type ?? "Task type unavailable"}</p>
              </div>
              <Badge tone={model.artifact_available ? "green" : "amber"}>{modelArtifactLabel(model.artifact_available)}</Badge>
            </div>
            <dl className="model-detail-metadata">
              <div><dt>Model version ID</dt><dd><code>{model.id}</code></dd></div>
              <div><dt>Algorithm</dt><dd>{model.model_name ?? "Not recorded"}</dd></div>
              <div><dt>Lifecycle status</dt><dd><Badge tone={modelLifecycleStatusTone(model.lifecycle_status)}>{modelLifecycleStatusLabel(model.lifecycle_status)}</Badge></dd></div>
              <div><dt>Experiment ID</dt><dd><code>{model.experiment_id}</code></dd></div>
              <div><dt>Associated run</dt><dd><Link href={modelResultsHref(model)}>{model.run_id}<ExternalLink size={13} aria-hidden="true" /></Link></dd></div>
              <div><dt>Modality</dt><dd>{model.modality === "image" ? "Image classification" : "Tabular"}</dd></div>
              {model.modality === "image" ? (
                <>
                  <div><dt>Architecture</dt><dd>{model.image_architecture ?? "Not recorded"}</dd></div>
                  <div><dt>Classes</dt><dd>{model.image_class_names.join(", ") || "Not recorded"}</dd></div>
                </>
              ) : (
                <div><dt>Target column</dt><dd>{model.target_column ?? "Not recorded for this version"}</dd></div>
              )}
              <div><dt>Created</dt><dd><time dateTime={model.created_at}>{new Date(model.created_at).toLocaleString(intlLocale(currentLocale()))}</time></dd></div>
            </dl>
            <p className="model-detail-download">
              {model.artifact_available && (
                <Button
                  type="button"
                  variant="outline"
                  leadingIcon={<Download size={14} aria-hidden="true" />}
                  disabled={downloadState === "loading"}
                  onClick={() => void downloadArtifact()}
                >
                  {downloadState === "loading" ? "Preparing download..." : "Download model artifact"}
                </Button>
              )}
              {downloadError && <span role="alert">{downloadError}</span>}
            </p>
            {!model.artifact_available && <p className="model-detail-unavailable">The registered model artifact is missing or unavailable. Prediction and download behavior are unchanged.</p>}
          </Card>
          <Card className="model-detail-card model-detail-contract-card">
            <span className="section-overline">ARTIFACT CONTRACT</span>
            <h2>Compatibility and capabilities</h2>
            <dl className="model-detail-metadata model-detail-capability-metadata">
              <div><dt>Estimator ID</dt><dd><code>{model.estimator_id ?? "Not recorded"}</code></dd></div>
              <div><dt>Artifact format</dt><dd>{model.artifact_format_version === null ? "Not recorded" : `Version ${model.artifact_format_version}`}</dd></div>
              <div><dt>Bundle format</dt><dd>{model.bundle_format_version === null ? "Not recorded" : `Version ${model.bundle_format_version}`}</dd></div>
              <div><dt>Manifest schema</dt><dd>{model.manifest_schema_version === null ? "Not recorded" : `Version ${model.manifest_schema_version}`}</dd></div>
              <div><dt>Dependency compatibility</dt><dd>
                <Badge tone={model.dependency_compatibility === "verified" ? "green" : model.dependency_compatibility === "incompatible" ? "red" : "amber"}>
                  {model.dependency_compatibility === "verified" ? "Verified" : model.dependency_compatibility === "incompatible" ? "Incompatible" : "Unverified"}
                </Badge>
              </dd></div>
              <div><dt>New-row inference</dt><dd>{model.new_row_inference ? "Supported by the registered capability" : "Not declared"}</dd></div>
              <div><dt>Class probabilities</dt><dd>{model.probability_available === null ? "Not recorded" : model.probability_available ? "Available" : "Not available"}</dd></div>
            </dl>
            <div className="model-detail-contract-grid">
              <section>
                <h3>Supported operations</h3>
                {operationEntries.length ? <dl className="model-detail-contract-list">
                  {operationEntries.map(([scope, operations]) => <div key={scope}><dt>{scope.replaceAll("_", " ")}</dt><dd>{operations.length ? operations.join(", ") : "None declared"}</dd></div>)}
                </dl> : <p className="model-detail-unavailable">No operation capabilities were recorded.</p>}
              </section>
              <section>
                <h3>Output semantics</h3>
                {outputSemanticsEntries.length ? <dl className="model-detail-contract-list">
                  {outputSemanticsEntries.map(([name, value]) => <div key={name}><dt>{name.replaceAll("_", " ")}</dt><dd>{value}</dd></div>)}
                </dl> : <p className="model-detail-unavailable">No output semantics were recorded.</p>}
              </section>
            </div>
            <section className="model-detail-dependencies">
              <h3>Recorded dependency versions</h3>
              {dependencyEntries.length ? <dl className="model-detail-dependency-list">
                {dependencyEntries.map(([name, version]) => <div key={name}><dt>{name}</dt><dd><code>{version}</code></dd></div>)}
              </dl> : <p className="model-detail-unavailable">No dependency versions were recorded.</p>}
            </section>
          </Card>
          <Card className="model-detail-card">
            <h2>Version history</h2>
            {model.versions.length === 0
              ? <p className="model-detail-unavailable">No related versions were recorded for this model family.</p>
              : <div className="model-registry-table-scroll"><table className="model-registry-table">
                <thead><tr><th scope="col">Version</th><th scope="col">Status</th><th scope="col">Source run</th><th scope="col">Dataset</th><th scope="col">Evaluation</th><th scope="col">Created</th></tr></thead>
                <tbody>{model.versions.map((version) => (
                  <tr key={version.id}>
                    <th scope="row"><Link href={`/workspace/models/detail?id=${encodeURIComponent(version.id)}`}>v{version.version}</Link></th>
                    <td data-label="Status"><Badge tone={modelLifecycleStatusTone(version.lifecycle_status)}>{modelLifecycleStatusLabel(version.lifecycle_status)}</Badge></td>
                    <td data-label="Source run"><Link href={modelResultsHref(version)}>{version.run_id}</Link></td>
                    <td data-label="Dataset">{version.dataset_name ?? "Dataset name unavailable"}</td>
                    <td data-label="Evaluation">{modelMetricSummary(version.metrics)}</td>
                    <td data-label="Created"><time dateTime={version.created_at}>{new Date(version.created_at).toLocaleString(intlLocale(currentLocale()))}</time></td>
                  </tr>
                ))}</tbody>
              </table></div>}
          </Card>
          {model.modality === "image" && model.image_evaluation && (
            <Card className="model-detail-card">
              <span className="section-overline">IMAGE EVALUATION</span>
              <h2>Evaluation results</h2>
              <ImageEvaluationPanel evaluation={model.image_evaluation} />
            </Card>
          )}
          {model.modality === "image" && model.image_config && (
            <MetadataTable
              title="Image training configuration"
              values={model.image_config as unknown as Record<string, unknown>}
            />
          )}
          {model.modality !== "image" && <FeatureSelectionCard model={model} />}
          <MetadataTable title="Evaluation metrics" values={Object.fromEntries(Object.entries(model.metrics).filter(([key]) => !key.startsWith("feature_selection")))} />
          <MetadataTable title="Training configuration" values={Object.fromEntries(Object.entries(model.training_configuration).filter(([key]) => !key.startsWith("feature_selection")))} />
          <MetadataTable title="Hyperparameters" values={model.hyperparameters} />
          <Card className="model-detail-card">
            <h2>Input features</h2>
            {Object.keys(model.feature_schema).length === 0
              ? <p className="model-detail-unavailable">Feature metadata was not recorded for this version.</p>
              : <div className="model-registry-table-scroll"><table className="model-registry-table"><thead><tr><th scope="col">Feature</th><th scope="col">Recorded type</th><th scope="col">Logical type</th></tr></thead><tbody>{Object.entries(model.feature_schema).map(([name, type]) => <tr key={name}><th scope="row">{name}</th><td data-label="Recorded type">{type}</td><td data-label="Logical type">{model.feature_metadata?.[name]?.logical_type ?? "Not recorded"}</td></tr>)}</tbody></table></div>}
          </Card>
        </div>
      )}
      </div>
    </AppShell>
  );
}
