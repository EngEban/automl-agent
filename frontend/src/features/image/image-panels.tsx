"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

/**
 * Shared image-classification panels (Phase 11), mounted inside the
 * existing Datasets / Models / Playground / Results pages rather than a
 * parallel image section.  Carbon & Citrus tokens + shared UI controls.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { Play, Square, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { createPollLoop, type PollLoop } from "@/lib/polling";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { CheckboxField, SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import {
  adoptImageBenchmarkRun,
  cancelAdaptiveImageSearch,
  cancelRun,
  createAdaptiveImageSearch,
  downloadImageModelOnnx,
  exportImageModelOnnx,
  getImageGradCam,
  getImageRunErrors,
  resumeImageRun,
  cloneImageDataset,
  compareImageRuns,
  createImageBenchmark,
  exportImageDataset,
  getImageAutomlRecommendation,
  getImageProfile,
  downloadImagePreview,
  getImageSummary,
  getImageIntegrity,
  getImageModelDeployment,
  getImageSamples,
  type ImageDeploymentReadiness,
  type ImageIntegrity,
  type ImageSample,
  getRunEvents,
  getRunStatus,
  listImagePlaygroundModels,
  listImageRegistryModels,
  predictImageBatch,
  predictImageSingle,
  startImageTraining,
  type ImageAutomlRecommendation,
  type ImageProfile,
  type ImageErrorAnalysis,
  type ImageGradCamResult,
  type ImageRunComparison,
} from "@/features/image/image-api";
import {
  classDistribution,
  defaultOnnxModelId,
  gradCamModelVersionId,
  imageModelIdentityLabel,
  runSelectionSummary,
  confusionCells,
  curvePolyline,
  epochHistoryFromEvents,
  formatPercent,
  imageQualityNotes,
  isTerminalRunStatus,
  PRETRAINED_WEIGHTS,
  recommendedImageConfig,
  seriesPolyline,
  topConfusions,
  validateImageConfig,
  type EpochPoint,
} from "@/features/image/image-state";
import { saveBlobAsDownload } from "@/lib/download";
import { isDesktopRuntime } from "@/lib/runtime";
import { isApiCancelled } from "@/lib/api/client";
import { shortId } from "@/lib/shared";
import { apiErrorMessage } from "@/lib/api/errors";
import { getModelRegistryDetail } from "@/features/models/model-registry-api";
import {
  downloadSessionReport,
  generateSessionReport,
} from "@/features/reports/reports-api";
import type {
  AnalysisRunStatus,
  ImageDatasetMeta,
  ImageEvaluationSummary,
  ImageModelOption,
  ImagePredictionResponse,
  ImageTrainingConfig,
  ModelRegistryItem,
  RunEventRead,
} from "@/types/api";
import styles from "./image-panels.module.css";
import { validateImageBatch } from "@/lib/validation";
import { createPreviewUrls } from "@/features/image/preview-urls";
import { createMutationGuard, mutationIdentity } from "@/lib/mutation-identity";

const errorMessage = apiErrorMessage;


export function ImageDatasetPanel({
  token,
  sessionId,
  onSummary,
}: {
  token: string;
  sessionId: string;
  onSummary?: (meta: ImageDatasetMeta) => void;
}) {
  const [meta, setMeta] = useState<ImageDatasetMeta | null>(null);
  const [error, setError] = useState("");
  const [previews, setPreviews] = useState<Array<{ url: string; className: string }>>([]);
  const [integrity, setIntegrity] = useState<ImageIntegrity | null>(null);
  const [integrityBusy, setIntegrityBusy] = useState(false);
  const [samples, setSamples] = useState<{ total: number; items: ImageSample[] } | null>(null);
  const [samplesBusy, setSamplesBusy] = useState(false);
  const [toolsError, setToolsError] = useState("");
  // Latest-callback ref: the summary fetch keys off token/session, so a
  // new parent callback identity must not refetch, but the fetch must
  // still notify the current callback.
  const onSummaryRef = useRef(onSummary);
  useEffect(() => {
    onSummaryRef.current = onSummary;
  });

  useEffect(() => {
    const controller = new AbortController();
    getImageSummary(token, sessionId, controller.signal)
      .then((summary) => {
        setMeta(summary);
        onSummaryRef.current?.(summary);
      })
      .catch((err: unknown) => {
        if (!isApiCancelled(err)) {
          setError(errorMessage(err, "Image dataset summary could not be loaded."));
        }
      });
    return () => controller.abort();
  }, [token, sessionId]);

  useEffect(() => {
    if (!meta) return;
    // Lifecycle-safe previews: dispose aborts in-flight downloads
    // and revokes every object URL, including any that would have
    // been created after unmount/session switch (the old inline
    // effect leaked those). See preview-urls.ts.
    const previewsLoader = createPreviewUrls(meta.preview.slice(0, 12), {
      fetchBlob: async (item, signal) =>
        (await downloadImagePreview(token, sessionId, item.relative_path, signal)).blob,
    });
    let cancelled = false;
    previewsLoader.load().then((items) => {
      if (!cancelled) {
        setPreviews(items.map(({ item, url }) => ({ url, className: item.class_name })));
      }
    });
    return () => {
      cancelled = true;
      previewsLoader.dispose();
    };
  }, [meta, token, sessionId]);

  if (error) return <Alert tone="error" title="Image dataset">{error}</Alert>;
  if (!meta) return <Skeleton />;
  const distribution = classDistribution(meta);
  const notes = imageQualityNotes(meta);
  return (
    <div className={styles.panel}>
      <div className={styles.grid}>
        <div className={styles.metric}><span>Images</span><strong>{meta.total_images.toLocaleString(intlLocale(currentLocale()))}</strong></div>
        <div className={styles.metric}><span>Classes</span><strong>{meta.classes.length}</strong></div>
        <div className={styles.metric}><span>Imbalance</span><strong>{meta.imbalance_ratio.toFixed(1)}:1</strong></div>
        <div className={styles.metric}>
          <span>Mean size</span>
          <strong>
            {meta.dimensions.mean_width ? `${Math.round(meta.dimensions.mean_width)}×${Math.round(meta.dimensions.mean_height ?? 0)}` : "—"}
          </strong>
        </div>
      </div>
      <section aria-label="Class distribution">
        <h4>Class distribution</h4>
        <div className={styles.bars}>
          {distribution.map((row) => (
            <div className={styles.barRow} key={row.name}>
              <span title={row.name}>{row.name}</span>
              <div className={styles.barTrack} role="img" aria-label={`${row.name}: ${row.count} images`}>
                <div className={styles.barFill} style={{ width: `${Math.max(2, row.share * 100)}%` }} />
              </div>
              <span>{row.count.toLocaleString(intlLocale(currentLocale()))} ({formatPercent(row.share)})</span>
            </div>
          ))}
        </div>
      </section>
      {notes.map((note) => (
        <Alert key={note} tone="warning" title="Data quality">{note}</Alert>
      ))}
      {previews.length > 0 && (
        <section aria-label="Image preview">
          <h4>Preview</h4>
          <div className={styles.previews}>
            {previews.map((preview) => (
              <figure className={styles.preview} key={preview.url}>
                {/* Authenticated blob preview; next/image cannot carry the token. */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={preview.url} alt={`Example from class ${preview.className}`} />
                <figcaption>{preview.className}</figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}
      <section aria-label="Dataset integrity and samples">
        <h4>Integrity &amp; samples</h4>
        <div className={styles.actions}>
          <Button type="button" variant="outline" loading={integrityBusy}
            onClick={() => void (async () => {
              setIntegrityBusy(true); setToolsError("");
              try { setIntegrity(await getImageIntegrity(token, sessionId)); }
              catch (err) { setToolsError(errorMessage(err, "Integrity check failed.")); }
              finally { setIntegrityBusy(false); }
            })()}>
            Verify file integrity
          </Button>
          <Button type="button" variant="outline" loading={samplesBusy}
            onClick={() => void (async () => {
              setSamplesBusy(true); setToolsError("");
              try {
                const page = await getImageSamples(token, sessionId, { limit: 20 });
                setSamples({ total: page.total, items: page.items });
              } catch (err) { setToolsError(errorMessage(err, "Samples could not be loaded.")); }
              finally { setSamplesBusy(false); }
            })()}>
            Browse samples
          </Button>
        </div>
        {toolsError && <Alert tone="error" title="Dataset tools">{toolsError}</Alert>}
        {integrity && (
          <Alert tone={integrity.ok ? "success" : "warning"} title="Integrity check">
            Checked {integrity.checked} files.{" "}
            {integrity.ok
              ? "All files match the recorded hashes."
              : `${integrity.missing.length} missing, ${integrity.mismatched.length} mismatched` +
                (integrity.missing.length ? ` — missing: ${integrity.missing.slice(0, 5).join(", ")}` : "") +
                (integrity.mismatched.length ? ` — mismatched: ${integrity.mismatched.slice(0, 5).join(", ")}` : "")}
          </Alert>
        )}
        {samples && (
          <div>
            <p className={styles.note}>
              Showing {samples.items.length} of {samples.total.toLocaleString(intlLocale(currentLocale()))} samples.
            </p>
            <ul>
              {samples.items.map((sample) => (
                <li key={sample.relative_path}>
                  <code>{sample.relative_path}</code> · {sample.class_name}
                  {sample.source_split ? ` · ${sample.source_split}` : ""}
                  {sample.width && sample.height ? ` · ${sample.width}×${sample.height}` : ""}
                  {sample.format ? ` · ${sample.format}` : ""}
                </li>
              ))}
            </ul>
            {samples.items.length < samples.total && (
              <Button type="button" variant="ghost" loading={samplesBusy}
                onClick={() => void (async () => {
                  setSamplesBusy(true);
                  try {
                    const page = await getImageSamples(token, sessionId, {
                      limit: 20, offset: samples.items.length,
                    });
                    setSamples({ total: page.total, items: [...samples.items, ...page.items] });
                  } catch (err) { setToolsError(errorMessage(err, "More samples could not be loaded.")); }
                  finally { setSamplesBusy(false); }
                })()}>
                Load more samples
              </Button>
            )}
          </div>
        )}
      </section>
      <ImageParityPanel token={token} sessionId={sessionId} />
      <ImageGapsPanel token={token} sessionId={sessionId} />
      <p className={styles.note}>
        Formats: {Object.entries(meta.format_counts).map(([name, count]) => `${name} ${count}`).join(", ") || "—"}
        {" · "}Duplicates: {meta.duplicate_image_count}
        {" · "}Cross-class duplicates: {meta.cross_class_duplicate_count}
      </p>
    </div>
  );
}


export function ImageParityPanel({ token, sessionId }: { token: string; sessionId: string }) {
  const [profile, setProfile] = useState<ImageProfile | null>(null);
  const [recommendation, setRecommendation] = useState<ImageAutomlRecommendation | null>(null);
  const [comparison, setComparison] = useState<ImageRunComparison | null>(null);
  const [benchmarkId, setBenchmarkId] = useState<string | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  async function run(action: string, fn: () => Promise<void>) {
    setBusy(action);
    setError("");
    try {
      await fn();
    } catch (err) {
      if (!isApiCancelled(err)) setError(errorMessage(err, "The action could not be completed."));
    } finally {
      setBusy("");
    }
  }

  return (
    <section aria-label="Image quality and AutoML" className={styles.panel}>
      <h4>Quality, representation &amp; AutoML</h4>
      <p className={styles.note}>
        Profile checks quality and visual representation without training.
        AutoML proposes a bounded candidate set; benchmark training only
        starts after your explicit confirmation and runs sequentially on
        identical splits.
      </p>
      <div className={styles.actions}>
        <Button type="button" variant="outline" loading={busy === "profile"}
          onClick={() => void run("profile", async () => setProfile(await getImageProfile(token, sessionId)))}>
          Profile quality
        </Button>
        <Button type="button" variant="outline" loading={busy === "recommend"}
          onClick={() => void run("recommend", async () => setRecommendation(await getImageAutomlRecommendation(token, sessionId)))}>
          Recommend AutoML candidates
        </Button>
        <Button type="button" variant="outline" loading={busy === "compare"}
          onClick={() => void run("compare", async () => setComparison(await compareImageRuns(token, sessionId)))}>
          Compare runs
        </Button>
        <Button type="button" variant="ghost" loading={busy === "clone"}
          onClick={() => void run("clone", async () => {
            const clone = await cloneImageDataset(token, sessionId);
            setNotice(`Cloned as “${clone.name}”. Refresh the dataset list to open it.`);
          })}>
          Clone dataset
        </Button>
        <Button type="button" variant="ghost" loading={busy === "export"}
          onClick={() => void run("export", async () => {
            const file = await exportImageDataset(token, sessionId);
            saveBlobAsDownload(file.blob, file.filename || "image-dataset.zip");
          })}>
          Export ZIP
        </Button>
      </div>
      {error && <Alert tone="error" title="Image tools">{error}</Alert>}
      {notice && <Alert tone="success" title="Done">{notice}</Alert>}
      {profile && (
        <div className={styles.panel} aria-live="polite">
          <div className={styles.grid}>
            <div className={styles.metric}><span>Quality score</span><strong>{profile.quality_score.toFixed(0)}/100</strong></div>
            <div className={styles.metric}><span>Sampled</span><strong>{profile.sampled_images}/{profile.total_images}</strong></div>
            <div className={styles.metric}><span>Near-duplicates</span><strong>{profile.near_duplicate_pairs_sampled}</strong></div>
            <div className={styles.metric}><span>Blurry</span><strong>{profile.blurry_sampled}</strong></div>
          </div>
          {profile.issues.map((issue) => (
            <Alert key={issue.code} tone={issue.severity === "error" ? "error" : issue.severity === "warning" ? "warning" : "success"} title="Quality">
              {issue.message}
            </Alert>
          ))}
          <p className={styles.note}>
            Representation PCA variance: {profile.representation.pca_explained_variance_ratio.map((v) => v.toFixed(2)).join(", ") || "—"}
            {profile.representation.clustering ? ` · Clusters k=${profile.representation.clustering.k}, silhouette ${profile.representation.clustering.silhouette ?? "—"}` : ""}
            {profile.representation.anomaly ? ` · Anomaly rate ${(profile.representation.anomaly.anomaly_rate * 100).toFixed(1)}%` : ""}
          </p>
        </div>
      )}
      {recommendation && (
        <div className={styles.panel} aria-live="polite">
          <h4>AutoML candidates</h4>
          <ul>
            {recommendation.candidates.map((candidate) => (
              <li key={candidate.candidate_index}>{candidate.label}</li>
            ))}
          </ul>
          <p className={styles.note}>{recommendation.note}</p>
          <Button type="button" loading={busy === "benchmark"}
            onClick={() => void run("benchmark", async () => {
              const created = await createImageBenchmark(token, {
                session_id: sessionId,
                max_candidates: recommendation.candidates.length,
                epochs: recommendation.budget.epochs_each,
                image_size: recommendation.budget.image_size,
                confirm: true,
              });
              setBenchmarkId(created.benchmark_id);
              setNotice(`Benchmark queued with ${created.runs.length} candidates running sequentially.`);
              setComparison(await compareImageRuns(token, sessionId));
            })}>
            Confirm &amp; start benchmark
          </Button>
        </div>
      )}
      {comparison && comparison.runs.length > 0 && (
        <div className={styles.panel} aria-live="polite">
          <h4>Run comparison ({comparison.completed}/{comparison.total} completed)</h4>
          {(comparison.selection_note || comparison.selection_metric) && (
            <p className={styles.note}>
              {comparison.selection_note
                || `Ranking uses ${comparison.selection_metric} on the ${comparison.selection_split ?? "validation"} selection split.`}
            </p>
          )}
          <ul>
            {comparison.runs.map((row) => (
              <li key={row.run_id}>
                {row.label || row.config.architecture || row.run_id} · {row.status}
                {row.metrics?.macro_f1 != null ? ` · macro F1 ${row.metrics.macro_f1.toFixed(3)}` : ""}
                {row.metrics?.accuracy != null ? ` · accuracy ${row.metrics.accuracy.toFixed(3)}` : ""}
                {runSelectionSummary(row.metrics) ? ` · ${runSelectionSummary(row.metrics)}` : ""}
                {row.metrics?.evaluated_on ? ` · evaluated on ${row.metrics.evaluated_on}` : ""}
                {row.adopted ? " · adopted" : ""}
                {benchmarkId && row.status === "completed" && !row.adopted && (
                  <Button type="button" variant="ghost"
                    onClick={() => void run("adopt", async () => {
                      await adoptImageBenchmarkRun(token, benchmarkId, row.run_id);
                      setComparison(await compareImageRuns(token, sessionId));
                    })}>
                    Adopt
                  </Button>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}

export function ImageGapsPanel({ token, sessionId }: { token: string; sessionId: string }) {
  const [errors, setErrors] = useState<ImageErrorAnalysis | null>(null);
  const [gradcam, setGradcam] = useState<ImageGradCamResult | null>(null);
  const [models, setModels] = useState<ModelRegistryItem[]>([]);
  const [modelsTotal, setModelsTotal] = useState(0);
  const [onnxModelId, setOnnxModelId] = useState("");
  const [searchId, setSearchId] = useState<string | null>(null);
  const [confirmAdaptive, setConfirmAdaptive] = useState(false);
  const [deploymentState, setDeploymentState] = useState<{
    modelId: string;
    value: ImageDeploymentReadiness | null;
  } | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  async function run(action: string, fn: () => Promise<void>) {
    setBusy(action); setError("");
    try { await fn(); } catch (err) {
      if (!isApiCancelled(err)) setError(errorMessage(err, "The action could not be completed."));
    } finally { setBusy(""); }
  }

  // Load registered models up front so the exact ONNX export target is
  // visible (name, version, architecture, lifecycle, id) before export,
  // instead of silently exporting whichever model is newest.
  useEffect(() => {
    const controller = new AbortController();
    listImageRegistryModels(token, controller.signal, sessionId)
      .then((page) => {
        const items = page.items.filter((item) => item.session_id === sessionId);
        setModels(items);
        setModelsTotal(page.total);
        setOnnxModelId((current) => current || defaultOnnxModelId(items));
      })
      .catch((err: unknown) => {
        if (!isApiCancelled(err)) {
          setError(errorMessage(err, "Registered image models could not be loaded."));
        }
      });
    return () => controller.abort();
  }, [token, sessionId]);

  const onnxModel = models.find((model) => model.id === onnxModelId) ?? null;

  // CR4-17: readiness first, so export/download failures are explained
  // before the user clicks.
  useEffect(() => {
    if (!onnxModelId) return;
    const controller = new AbortController();
    getImageModelDeployment(token, onnxModelId, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) {
          setDeploymentState({ modelId: onnxModelId, value: result });
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setDeploymentState({ modelId: onnxModelId, value: null });
        }
      });
    return () => controller.abort();
  }, [token, onnxModelId]);
  const deployment = deploymentState?.modelId === onnxModelId
    ? deploymentState.value
    : null;
  const errorModelId = gradCamModelVersionId(errors);

  return (
    <section aria-label="Advanced image tools" className={styles.panel}>
      <h4>Advanced image tools</h4>
      <p className={styles.note}>
        Bounded Optuna search, error inspection, Grad-CAM for the exact
        model that produced those errors, resume, and validated ONNX
        export of the model you select below. Dataset versions and
        import jobs are in the shared Versions &amp; import jobs section.
        Expensive training only starts after explicit confirmation.
      </p>
      <div className={styles.actions}>
        <Button type="button" variant="outline" loading={busy === "errors"}
          onClick={() => void run("errors", async () => {
            const comparison = await compareImageRuns(token, sessionId);
            const best = comparison.best_run_id || comparison.runs.find((r) => r.status === "completed")?.run_id;
            if (!best) throw new Error("No completed image run is available for error analysis.");
            setGradcam(null);
            setErrors(await getImageRunErrors(token, best));
          })}>
          Inspect errors
        </Button>
        <Button type="button" variant="outline" loading={busy === "gradcam"}
          disabled={!errors || !errorModelId || errors.examples.length === 0}
          onClick={() => void run("gradcam", async () => {
            const example = errors?.examples[0];
            if (!errorModelId || !example) {
              throw new Error(
                "Load error analysis first; Grad-CAM uses the model_version_id recorded with those errors.",
              );
            }
            const result = await getImageGradCam(token, errorModelId, sessionId, example.relative_path);
            if (result.model_version_id !== errorModelId) {
              throw new Error("Grad-CAM response model did not match the error analysis model.");
            }
            setGradcam(result);
          })}>
          Grad-CAM first error
        </Button>
        <Button type="button" variant="ghost" loading={busy === "resume"}
          onClick={() => void run("resume", async () => {
            const comparison = await compareImageRuns(token, sessionId);
            const interrupted = comparison.runs.find((r) => ["failed", "cancelled"].includes(r.status));
            if (!interrupted) throw new Error("No interrupted run is available to resume.");
            const resumed = await resumeImageRun(token, interrupted.run_id);
            setNotice(`Resume queued as run ${resumed.run_id}.`);
          })}>
          Resume interrupted run
        </Button>
      </div>
      {models.length > 0 ? (
        <div className={styles.panel}>
          <SelectField
            label="ONNX export model"
            value={onnxModelId}
            options={models.map((model) => ({
              label: imageModelIdentityLabel(model),
              value: model.id,
            }))}
            onChange={(event) => setOnnxModelId(event.currentTarget.value)}
          />
          {onnxModel && (
            <p className={styles.note} aria-live="polite">
              Export target: {imageModelIdentityLabel(onnxModel)}
              {onnxModel.lifecycle_status === "archived"
                ? " — this model version is archived; export only if that is intentional."
                : ""}
            </p>
          )}
          {deployment && (
            <p className={styles.note} aria-live="polite">
              Deployment readiness: {deployment.architecture} ·{" "}
              {deployment.onnx_supported
                ? deployment.onnx_exported
                  ? `ONNX exported and verified${deployment.onnx_sha256 ? ` (sha256 ${deployment.onnx_sha256.slice(0, 12)}…)` : ""}.`
                  : deployment.onnx_stale_or_unverified
                    ? "an ONNX file exists but is stale/unverified; export again to refresh it."
                    : "ONNX supported; not exported yet."
                : "ONNX export is not supported for this architecture."}
            </p>
          )}
          <div className={styles.actions}>
            <Button type="button" variant="outline" loading={busy === "onnx"}
              disabled={!onnxModel || deployment?.onnx_supported === false}
              onClick={() => void run("onnx", async () => {
                if (!onnxModel) throw new Error("Select a registered image model first.");
                const exported = await exportImageModelOnnx(token, onnxModel.id);
                const file = await downloadImageModelOnnx(token, onnxModel.id);
                saveBlobAsDownload(file.blob, file.filename || "model.onnx");
                setNotice(
                  `ONNX exported for ${imageModelIdentityLabel(onnxModel)} ` +
                  `(validated, max diff ${exported.max_abs_diff}).`,
                );
              })}>
              Export ONNX
            </Button>
          </div>
        </div>
      ) : (
        <p className={styles.note}>
          No registered image model is available for ONNX export yet.
        </p>
      )}
      <CheckboxField label="I confirm bounded adaptive Optuna training (4 trials × 6 epochs)"
        checked={confirmAdaptive} onChange={(event) => setConfirmAdaptive(event.target.checked)} />
      <div className={styles.actions}>
        <Button type="button" disabled={!confirmAdaptive} loading={busy === "adaptive"}
          onClick={() => void run("adaptive", async () => {
            const created = await createAdaptiveImageSearch(token, sessionId);
            setSearchId(created.search_id);
            setNotice("Adaptive search queued; trials run sequentially.");
          })}>
          Start adaptive search
        </Button>
        {searchId && (
          <Button type="button" variant="ghost" loading={busy === "cancel-search"}
            onClick={() => void run("cancel-search", async () => {
              await cancelAdaptiveImageSearch(token, searchId);
              setNotice("Adaptive search cancellation requested.");
            })}>
            Cancel adaptive search
          </Button>
        )}
      </div>
      {modelsTotal > models.length && (
        <p className={styles.note} role="note">
          Showing the {models.length} most recent of {modelsTotal} registered
          image models for this dataset.
        </p>
      )}
      {error && <Alert tone="error" title="Advanced image tools">{error}</Alert>}
      {notice && <Alert tone="success" title="Done">{notice}</Alert>}
      {errors && (
        <div className={styles.panel} aria-live="polite">
          <h4>Errors ({errors.filtered_total} shown, {errors.total_errors} total)</h4>
          <p className={styles.note}>
            Run <code>{errors.run_id}</code>
            {errorModelId
              ? <> · model version <code>{errorModelId}</code> (Grad-CAM uses this exact model)</>
              : " · no model version was recorded with these errors, so Grad-CAM is unavailable"}
          </p>
          <ul>{errors.examples.slice(0, 20).map((example) => (
            <li key={example.relative_path}>
              {example.relative_path}: {example.true_class} → {example.predicted_class}
              {" "}({formatPercent(example.confidence)})
            </li>
          ))}</ul>
          {Object.keys(errors.per_class).length > 0 && (
            <ul aria-label="Per-class errors">
              {Object.entries(errors.per_class).map(([name, row]) => (
                <li key={name}>
                  {name}: FP {row.false_positives} · FN {row.false_negatives}
                  {" "}· errors {row.errors}/{row.support}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
      {gradcam && (
        <figure className={styles.preview}>
          {/* Base64 overlay returned by the authenticated Grad-CAM endpoint. */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`data:image/png;base64,${gradcam.overlay_png_base64}`}
            alt={`Grad-CAM overlay for ${gradcam.relative_path}`} />
          <figcaption>
            {gradcam.predicted_class} · {formatPercent(gradcam.confidence)}
            {" "}· model <code>{gradcam.model_version_id}</code>
          </figcaption>
        </figure>
      )}
    </section>
  );
}


export function ImageTrainingPanel({
  token,
  sessionId,
  meta,
  onRunStarted,
}: {
  token: string;
  sessionId: string;
  meta: ImageDatasetMeta;
  onRunStarted?: (runId: string) => void;
}) {
  const [config, setConfig] = useState<ImageTrainingConfig>(() => recommendedImageConfig(meta, { desktop: isDesktopRuntime() }));
  const [run, setRun] = useState<AnalysisRunStatus | null>(null);
  const [epochs, setEpochs] = useState<EpochPoint[]>([]);
  const [busy, setBusy] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const pollRef = useRef<PollLoop | null>(null);
  const pollAbortRef = useRef<AbortController | null>(null);
  const pollGenerationRef = useRef(0);
  const eventsRef = useRef<RunEventRead[]>([]);
  const cursorRef = useRef<string | null>(null);

  const errors = useMemo(() => validateImageConfig(config), [config]);

  // CR4-21: polling is identity-bound (session + run + generation),
  // aborted on unmount/switch, and follows the events cursor so the
  // epoch curve does not freeze at the first 200 events.
  function stopPolling() {
    pollGenerationRef.current += 1;
    pollRef.current?.stop();
    pollRef.current = null;
    pollAbortRef.current?.abort();
    pollAbortRef.current = null;
  }

  function poll(runId: string) {
    stopPolling();
    const generation = pollGenerationRef.current;
    const controller = new AbortController();
    pollAbortRef.current = controller;
    eventsRef.current = [];
    cursorRef.current = null;
    const isCurrent = () => generation === pollGenerationRef.current
      && !controller.signal.aborted;
    const readOnce = async (): Promise<boolean> => {
      const status = await getRunStatus(token, runId, controller.signal);
      // Drain every available events page (bounded per tick).
      for (let page = 0; page < 10; page += 1) {
        const events = await getRunEvents(token, runId, controller.signal, cursorRef.current);
        if (!isCurrent()) return false;
        const known = new Set(eventsRef.current.map((event) => event.id ?? event.sequence));
        for (const event of events.items) {
          if (!known.has(event.id ?? event.sequence)) eventsRef.current.push(event);
        }
        cursorRef.current = events.next_cursor;
        if (!events.has_more || !events.next_cursor) break;
      }
      if (!isCurrent()) return false;
      setRun(status);
      setEpochs(epochHistoryFromEvents(eventsRef.current));
      setError("");
      return !isTerminalRunStatus(status.status);
    };
    const loop = createPollLoop({
      intervalMs: 3000,
      // Batch 07: survive a full sidecar restart on a slow laptop
      // (backoff caps at 24s; 40 consecutive failures ≈ 15 minutes)
      // instead of silently freezing a live training run after
      // ~3 minutes, and say so honestly if even that is exhausted.
      maxConsecutiveErrors: 40,
      run: readOnce,
      onError: (err) => {
        if (isCurrent() && !isApiCancelled(err)) {
          setError(errorMessage(err, "Training status could not be refreshed."));
        }
      },
      onGiveUp: () => {
        if (isCurrent()) {
          setError(
            "Training status could not be refreshed for an extended period, so live updates stopped. The run itself was not cancelled; reopen this dataset to check its current status.",
          );
        }
      },
    });
    pollRef.current = loop;
    void readOnce()
      .then((keepGoing) => { if (keepGoing && isCurrent()) loop.start(); })
      .catch((err: unknown) => {
        if (isCurrent() && !isApiCancelled(err)) {
          setError(errorMessage(err, "Training status could not be refreshed."));
        }
        if (isCurrent()) loop.start();
      });
  }

  useEffect(() => stopPolling, []);
  // Starting only gates until the first run status arrives.
  const startingActive = starting && run === null;

  function update(patch: Partial<ImageTrainingConfig>) {
    setConfig((current) => ({ ...current, ...patch }));
  }

  async function start() {
    if (busy || startingActive || (run !== null && !isTerminalRunStatus(run.status))) return;
    setBusy(true);
    setStarting(true);
    setError("");
    try {
      const accepted = await startImageTraining(token, sessionId, config);
      onRunStarted?.(accepted.run_id);
      poll(accepted.run_id);
    } catch (err) {
      setError(errorMessage(err, "Image training could not be started."));
      setStarting(false);
    } finally {
      setBusy(false);
    }
  }

  const running = startingActive || (run !== null && !isTerminalRunStatus(run.status));
  return (
    <Card className={styles.panel}>
      <h3>Train image classifier</h3>
      <p className={styles.note}>
        Simple setup: choose a model and how long to train — the defaults suit{" "}
        {meta.total_images.toLocaleString(intlLocale(currentLocale()))} images across {meta.classes.length} classes.
        No AI key is needed. Open Advanced only if you want to tune the details.
      </p>
      <div className={styles.formGrid}>
        <SelectField
          label="Architecture"
          value={config.architecture}
          options={[
            { label: "ResNet18", value: "resnet18" },
            { label: "MobileNetV3 Small", value: "mobilenet_v3_small" },
            { label: "EfficientNet B0", value: "efficientnet_b0" },
          ]}
          onChange={(event) => {
            const architecture = event.currentTarget.value as ImageTrainingConfig["architecture"];
            update({ architecture, pretrained_weights: config.pretrained ? PRETRAINED_WEIGHTS[architecture] : null });
          }}
        />
        <SelectField
          label="Training mode"
          value={config.training_mode}
          options={[
            { label: "Transfer (freeze, then fine-tune)", value: "transfer" },
            { label: "Feature extraction (head only)", value: "feature_extraction" },
            { label: "Fine-tuning (all layers)", value: "fine_tuning" },
          ]}
          onChange={(event) => update({ training_mode: event.currentTarget.value as ImageTrainingConfig["training_mode"] })}
        />
        <TextInput label="Epochs (passes over your images)" type="number" min={1} max={200} value={config.epochs}
          onChange={(event) => update({ epochs: Number(event.currentTarget.value) })} />
      </div>
      <details className={styles.advancedDetails}>
        <summary>Advanced training settings</summary>
        <div className={styles.formGrid}>
        <TextInput label="Batch size" type="number" min={1} max={512} value={config.batch_size}
          onChange={(event) => update({ batch_size: Number(event.currentTarget.value) })} />
        <TextInput label="Image size" type="number" min={32} max={512} step={32}
          value={config.preprocessing.image_size}
          onChange={(event) => update({ preprocessing: { ...config.preprocessing, image_size: Number(event.currentTarget.value) } })} />
        <TextInput label="Learning rate" type="number" step="0.0001" min={0} value={config.learning_rate}
          onChange={(event) => update({ learning_rate: Number(event.currentTarget.value) })} />
        <SelectField
          label="Class weighting"
          value={config.class_weighting}
          options={[
            { label: "None", value: "none" },
            { label: "Balanced", value: "balanced" },
          ]}
          onChange={(event) => update({ class_weighting: event.currentTarget.value as ImageTrainingConfig["class_weighting"] })}
        />
        <SelectField
          label="Split strategy"
          value={config.splits.strategy ?? "stratified"}
          options={[
            { label: "Stratified (seeded)", value: "stratified" },
            { label: "Group (filename groups stay together)", value: "group" },
            { label: "Time (per-class chronological, filename-inferred dates)", value: "time" },
            { label: "Source split (recorded train/val/test)", value: "source_split" },
          ]}
          onChange={(event) => update({
            splits: {
              ...config.splits,
              strategy: event.currentTarget.value as NonNullable<ImageTrainingConfig["splits"]["strategy"]>,
            },
          })}
        />
        <SelectField label="Optimizer" value={config.optimizer} options={[{label:"AdamW",value:"adamw"},{label:"SGD + momentum",value:"sgd"}]} onChange={(event)=>update({optimizer:event.currentTarget.value as ImageTrainingConfig["optimizer"]})} />
        <SelectField label="Loss" value={config.loss} options={[{label:"Cross entropy",value:"cross_entropy"},{label:"Focal",value:"focal"}]} onChange={(event)=>update({loss:event.currentTarget.value as ImageTrainingConfig["loss"]})} />
        <TextInput label="Weight decay" type="number" step="0.0001" min={0} max={1} value={config.weight_decay} onChange={(event)=>update({weight_decay:Number(event.currentTarget.value)})} />
        <TextInput label="Label smoothing" type="number" step="0.01" min={0} max={0.99} value={config.label_smoothing} onChange={(event)=>update({label_smoothing:Number(event.currentTarget.value)})} />
        <TextInput label="Freeze backbone epochs" type="number" min={0} max={config.epochs} value={config.freeze_backbone_epochs} hint={config.training_mode === "transfer" && config.freeze_backbone_epochs === 0 ? "Transfer with 0 frozen epochs never freezes the backbone — this is fine-tuning in effect. Set 1 or more for a frozen warm-up." : undefined} onChange={(event)=>update({freeze_backbone_epochs:Number(event.currentTarget.value)})} />
        <CheckboxField label="Deterministic algorithms (seeded workers; may be slower)" checked={config.deterministic_algorithms ?? false} onChange={(event)=>update({deterministic_algorithms:event.currentTarget.checked})} />
        <TextInput label="Early stopping patience" type="number" min={1} max={100} value={config.early_stopping_patience ?? ""} onChange={(event)=>update({early_stopping_patience:event.currentTarget.value ? Number(event.currentTarget.value) : null})} />
        <TextInput label="Seed" type="number" min={0} value={config.seed} onChange={(event)=>update({seed:Number(event.currentTarget.value),splits:{...config.splits,seed:Number(event.currentTarget.value)}})} />
        <TextInput label="Train ratio" type="number" step="0.05" min={0.05} max={0.95} value={config.splits.train_ratio} onChange={(event)=>update({splits:{...config.splits,train_ratio:Number(event.currentTarget.value)}})} />
        <TextInput label="Validation ratio" type="number" step="0.05" min={0} max={0.95} value={config.splits.val_ratio} onChange={(event)=>update({splits:{...config.splits,val_ratio:Number(event.currentTarget.value)}})} />
        <TextInput label="Test ratio" type="number" step="0.05" min={0} max={0.95} value={config.splits.test_ratio} onChange={(event)=>update({splits:{...config.splits,test_ratio:Number(event.currentTarget.value)}})} />
        <CheckboxField label="Stratify split by class" checked={config.splits.stratify ?? true} onChange={(event)=>update({splits:{...config.splits,stratify:event.currentTarget.checked}})} />
        <SelectField label="Group split by" value={config.splits.group_by ?? "filename_prefix"} options={[{label:"Filename prefix",value:"filename_prefix"},{label:"Recorded source split",value:"source_split"},{label:"Exact duplicate",value:"duplicate"},{label:"Explicit group manifest (filename → group_id)",value:"explicit"}]} onChange={(event)=>{const groupBy=event.currentTarget.value as NonNullable<ImageTrainingConfig["splits"]["group_by"]>;update({splits:{...config.splits,group_by:groupBy,strategy:groupBy==="explicit"?"group":config.splits.strategy,group_manifest_csv:groupBy==="explicit"?config.splits.group_manifest_csv:null}});}} />
        {config.splits.group_by === "explicit" && (
          <>
            <TextInput
              label="Group manifest CSV (filename,group_id or filename;group_id)"
              type="file"
              accept=".csv,text/csv"
              hint={config.splits.group_manifest_csv ? "Manifest loaded; it is parsed and validated by the server before training starts." : "One row per image: dataset-relative path or filename, and its group_id. Every image needs a group; groups never cross splits."}
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                if (!file) return;
                void file.text().then((text) => update({
                  splits: { ...config.splits, strategy: "group", group_by: "explicit", group_manifest_csv: text },
                }));
              }}
            />
          </>
        )}
        <p className="image-note">Group split keeps each filename-prefix group in one split. A filename prefix is not a verified patient/entity ID — for medical data, name files so the prefix is the patient ID, or leakage can still occur.</p>
        <TextInput label="Horizontal flip probability" type="number" step="0.05" min={0} max={1} value={config.preprocessing.augmentation?.horizontal_flip_p ?? 0} onChange={(event)=>update({preprocessing:{...config.preprocessing,augmentation:{horizontal_flip_p:Number(event.currentTarget.value),rotation_degrees:config.preprocessing.augmentation?.rotation_degrees ?? 0,color_jitter_brightness:config.preprocessing.augmentation?.color_jitter_brightness ?? 0.2,color_jitter_contrast:config.preprocessing.augmentation?.color_jitter_contrast ?? 0.2,color_jitter_saturation:config.preprocessing.augmentation?.color_jitter_saturation ?? 0.2,random_resized_crop_scale_min:config.preprocessing.augmentation?.random_resized_crop_scale_min ?? 0.8,random_resized_crop_enabled:config.preprocessing.augmentation?.random_resized_crop_enabled ?? false,label_safety_confirmed:config.preprocessing.augmentation?.label_safety_confirmed ?? false}}})} />
        <TextInput label="Rotation degrees" type="number" step="1" min={0} max={180} value={config.preprocessing.augmentation?.rotation_degrees ?? 0} onChange={(event)=>update({preprocessing:{...config.preprocessing,augmentation:{horizontal_flip_p:config.preprocessing.augmentation?.horizontal_flip_p ?? 0,rotation_degrees:Number(event.currentTarget.value),color_jitter_brightness:config.preprocessing.augmentation?.color_jitter_brightness ?? 0.2,color_jitter_contrast:config.preprocessing.augmentation?.color_jitter_contrast ?? 0.2,color_jitter_saturation:config.preprocessing.augmentation?.color_jitter_saturation ?? 0.2,random_resized_crop_scale_min:config.preprocessing.augmentation?.random_resized_crop_scale_min ?? 0.8,random_resized_crop_enabled:config.preprocessing.augmentation?.random_resized_crop_enabled ?? false,label_safety_confirmed:config.preprocessing.augmentation?.label_safety_confirmed ?? false}}})} />
        <CheckboxField label="Random resized crop" checked={config.preprocessing.augmentation?.random_resized_crop_enabled ?? false} onChange={(event)=>update({preprocessing:{...config.preprocessing,augmentation:{horizontal_flip_p:config.preprocessing.augmentation?.horizontal_flip_p ?? 0,rotation_degrees:config.preprocessing.augmentation?.rotation_degrees ?? 0,color_jitter_brightness:config.preprocessing.augmentation?.color_jitter_brightness ?? 0.2,color_jitter_contrast:config.preprocessing.augmentation?.color_jitter_contrast ?? 0.2,color_jitter_saturation:config.preprocessing.augmentation?.color_jitter_saturation ?? 0.2,random_resized_crop_scale_min:config.preprocessing.augmentation?.random_resized_crop_scale_min ?? 0.8,random_resized_crop_enabled:event.currentTarget.checked,label_safety_confirmed:config.preprocessing.augmentation?.label_safety_confirmed ?? false}}})} />
        <CheckboxField label="Flip, rotation, and crop preserve the label for this dataset" checked={config.preprocessing.augmentation?.label_safety_confirmed ?? false} onChange={(event)=>update({preprocessing:{...config.preprocessing,augmentation:{horizontal_flip_p:config.preprocessing.augmentation?.horizontal_flip_p ?? 0,rotation_degrees:config.preprocessing.augmentation?.rotation_degrees ?? 0,color_jitter_brightness:config.preprocessing.augmentation?.color_jitter_brightness ?? 0.2,color_jitter_contrast:config.preprocessing.augmentation?.color_jitter_contrast ?? 0.2,color_jitter_saturation:config.preprocessing.augmentation?.color_jitter_saturation ?? 0.2,random_resized_crop_scale_min:config.preprocessing.augmentation?.random_resized_crop_scale_min ?? 0.8,random_resized_crop_enabled:config.preprocessing.augmentation?.random_resized_crop_enabled ?? false,label_safety_confirmed:event.currentTarget.checked}}})} />
        {!config.preprocessing.augmentation?.label_safety_confirmed && (
          <p className="image-note">Augmentation warning: horizontal flip, rotation, and random resized crop can change the label for some datasets (text, laterality, orientation-sensitive features, or small objects a crop can remove). Confirm they preserve the label above, or disable them (flip probability 0, rotation 0, crop off).</p>
        )}
        {config.splits.strategy === "time" && (
          <p className="image-note">Time split is per-class chronological using filename-inferred dates: each class fills train/validation/test in date order. It is not a single global time cutoff, and filename dates may not be the true capture dates.</p>
        )}
        <SelectField
          label="Device"
          value={config.device}
          options={[
            { label: "Auto (GPU if available)", value: "auto" },
            { label: "CPU", value: "cpu" },
            { label: "CUDA", value: "cuda" },
          ]}
          onChange={(event) => update({ device: event.currentTarget.value as ImageTrainingConfig["device"] })}
        />
        <CheckboxField
          label="Use pretrained weights (explicit download)"
          checked={config.pretrained}
          onChange={(event) => update({
            pretrained: event.currentTarget.checked,
            pretrained_weights: event.currentTarget.checked ? PRETRAINED_WEIGHTS[config.architecture] : null,
          })}
        />
        {config.pretrained && (
          <SelectField
            label="Pretrained weights"
            value={config.pretrained_weights ?? PRETRAINED_WEIGHTS[config.architecture]}
            options={[{ label: PRETRAINED_WEIGHTS[config.architecture], value: PRETRAINED_WEIGHTS[config.architecture] }]}
            onChange={(event) => update({ pretrained_weights: event.currentTarget.value })}
          />
        )}
        </div>
      </details>
      {errors.map((message) => (
        <Alert key={message} tone="warning" title="Configuration">{message}</Alert>
      ))}
      {error && <Alert tone="error" title="Training">{error}</Alert>}
      <div className={styles.actions}>
        <Button type="button" loading={busy} disabled={errors.length > 0 || running}
          leadingIcon={<Play size={15} aria-hidden="true" />} onClick={() => void start()}>
          Start training
        </Button>
        {running && run && (
          <Button type="button" variant="outline"
            leadingIcon={<Square size={15} aria-hidden="true" />}
            onClick={() => void cancelRun(token, run.id).then(() => poll(run.id))}>
            Cancel run
          </Button>
        )}
        {run && <Badge tone={running ? "running" : "neutral"}>{run.status.replaceAll("_", " ")}</Badge>}
      </div>
      {run && (
        <div className={styles.panel} aria-live="polite">
          <div className={styles.progressTrack} role="progressbar"
            aria-valuenow={run.progress_percent} aria-valuemin={0} aria-valuemax={100}
            aria-label="Training progress">
            <div className={styles.progressFill} style={{ width: `${run.progress_percent}%` }} />
          </div>
          <p className={styles.note}>
            Run <code title={run.id}>{shortId(run.id)}</code> · {run.progress_percent}% ·{" "}
            {epochs.length} epoch(s) recorded
            {run.error_message ? ` · ${run.error_message}` : ""}
          </p>
          {epochs.length > 1 && (
            <div className={styles.curves}>
              <div className={styles.curve}>
                <h4>Loss by epoch</h4>
                <svg viewBox="0 0 260 120" role="img" aria-label="Training and validation loss curves">
                  <polyline points={seriesPolyline(epochs.map((point) => point.trainLoss))} />
                  <polyline className={styles.secondary} points={seriesPolyline(epochs.map((point) => point.valLoss))} />
                </svg>
                <p className={styles.note}>Train (orange) · Validation (teal)</p>
              </div>
              <div className={styles.curve}>
                <h4>Accuracy by epoch</h4>
                <svg viewBox="0 0 260 120" role="img" aria-label="Training and validation accuracy curves">
                  <polyline points={seriesPolyline(epochs.map((point) => point.trainAccuracy))} />
                  <polyline className={styles.secondary} points={seriesPolyline(epochs.map((point) => point.valAccuracy))} />
                </svg>
                <p className={styles.note}>Train (orange) · Validation (teal)</p>
              </div>
            </div>
          )}
          {isTerminalRunStatus(run.status) && (
            <p className={styles.note}>
              Finished runs register a candidate model version automatically.
              See Results for evaluation, report, and notebook export, or the
              Playground to predict.
            </p>
          )}
        </div>
      )}
    </Card>
  );
}

export function ImageEvaluationPanel({
  evaluation,
}: {
  evaluation: ImageEvaluationSummary;
}) {
  const cells = confusionCells(evaluation);
  const confusions = topConfusions(evaluation);
  return (
    <div className={styles.panel}>
      <div className={styles.grid}>
        <div className={styles.metric}><span>Accuracy ({evaluation.evaluated_on})</span><strong>{formatPercent(evaluation.accuracy)}</strong></div>
        <div className={styles.metric}><span>Macro F1</span><strong>{evaluation.macro_f1.toFixed(3)}</strong></div>
        <div className={styles.metric}><span>Weighted F1</span><strong>{evaluation.weighted_f1.toFixed(3)}</strong></div>
        <div className={styles.metric}><span>ROC AUC</span><strong>{evaluation.roc_auc?.toFixed(3) ?? "—"}</strong></div>
        <div className={styles.metric}><span>PR AUC</span><strong>{evaluation.pr_auc?.toFixed(3) ?? "—"}</strong></div>
        <div className={styles.metric}><span>Samples</span><strong>{evaluation.sample_count}</strong></div>
        <div className={styles.metric}><span>Balanced accuracy</span><strong>{evaluation.balanced_accuracy != null ? formatPercent(evaluation.balanced_accuracy) : "—"}</strong></div>
        <div className={styles.metric}><span>Top-3 accuracy</span><strong>{evaluation.top_3_accuracy != null ? formatPercent(evaluation.top_3_accuracy) : "—"}</strong></div>
        <div className={styles.metric}><span>MCC</span><strong>{evaluation.matthews_correlation?.toFixed(3) ?? "—"}</strong></div>
        <div className={styles.metric}><span>Calibration error</span><strong>{evaluation.expected_calibration_error?.toFixed(3) ?? "—"}</strong></div>
      </div>
      {evaluation.evaluation_is_selection_split && (
        <Alert tone="warning" title="Selection split evaluation">
          This evaluation uses the {evaluation.evaluated_on} split that also selected the best checkpoint, so it can be optimistic. Use a separate test split for an unbiased estimate.
        </Alert>
      )}
      <section aria-label="Per-class metrics">
        <h4>Per-class metrics</h4>
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
            <tbody>
              {Object.entries(evaluation.per_class).map(([name, metrics]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td data-label="Precision">{formatPercent(metrics.precision)}</td>
                  <td data-label="Recall">{formatPercent(metrics.recall)}</td>
                  <td data-label="F1">{metrics.f1.toFixed(3)}</td>
                  <td data-label="Support">{metrics.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      {cells.length > 0 && (
        <section aria-label="Confusion matrix">
          <h4>Confusion matrix (rows = actual, columns = predicted)</h4>
          <div className={styles.tableWrap}>
            <table className={`${styles.table} ${styles.confusion}`}>
              <thead>
                <tr><th aria-label="Actual versus predicted" />{evaluation.class_names.map((name) => <th key={name}>{name}</th>)}</tr>
              </thead>
              <tbody>
                {cells.map((row, index) => (
                  <tr key={evaluation.class_names[index] ?? index}>
                    <th scope="row">{evaluation.class_names[index]}</th>
                    {row.map((cell) => (
                      <td
                        key={`${cell.actual}-${cell.predicted}`}
                        data-label={cell.predicted}
                        title={`${cell.actual} → ${cell.predicted}: ${cell.count}`}
                        style={{
                          background: cell.diagonal
                            ? `color-mix(in srgb, var(--chart-2) ${Math.round(cell.intensity * 55)}%, transparent)`
                            : `color-mix(in srgb, var(--chart-1) ${Math.round(cell.intensity * 55)}%, transparent)`,
                        }}
                      >
                        {cell.count}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {confusions.length > 0 && (
            <p className={styles.note}>
              Top confusions: {confusions.map((item) => `${item.actual} → ${item.predicted} (${item.count})`).join(", ")}
            </p>
          )}
        </section>
      )}
      {(evaluation.roc_curve.length > 1 || evaluation.pr_curve.length > 1) && (
        <div className={styles.curves}>
          {evaluation.roc_curve.length > 1 && (
            <div className={styles.curve}>
              <h4>ROC curve</h4>
              <svg viewBox="0 0 260 160" role="img" aria-label="ROC curve">
                <polyline className={styles.diagonal} points="0,160 260,0" />
                <polyline points={curvePolyline(evaluation.roc_curve)} />
              </svg>
            </div>
          )}
          {evaluation.pr_curve.length > 1 && (
            <div className={styles.curve}>
              <h4>Precision–recall curve</h4>
              <svg viewBox="0 0 260 160" role="img" aria-label="Precision recall curve">
                <polyline points={curvePolyline(evaluation.pr_curve)} />
              </svg>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function ImagePlaygroundPanel({ token }: { token: string }) {
  const [models, setModels] = useState<ImageModelOption[] | null>(null);
  const [modelId, setModelId] = useState("");
  const [mode, setMode] = useState<"single" | "batch">("single");
  const [files, setFiles] = useState<File[]>([]);
  const [result, setResult] = useState<ImagePredictionResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    listImagePlaygroundModels(token, undefined, controller.signal)
      .then((items) => {
        setModels(items);
        const ready = items.find((item) => item.artifact_available);
        if (ready) setModelId(ready.model_version_id);
      })
      .catch((err: unknown) => {
        if (!isApiCancelled(err)) {
          setError(errorMessage(err, "Image models could not be loaded."));
          setModels([]);
        }
      });
    return () => controller.abort();
  }, [token]);

  const predictGuardRef = useRef(createMutationGuard());
  async function predict() {
    if (!modelId || files.length === 0) return;
    const validation = validateImageBatch(files);
    if (validation) {
      setError(validation);
      return;
    }
    const identity = mutationIdentity(token, `${modelId}:${mode}`);
    const ticket = predictGuardRef.current.begin(identity);
    setBusy(true);
    setError("");
    try {
      const response = mode === "single"
        ? await predictImageSingle(token, modelId, files[0])
        : await predictImageBatch(token, modelId, files);
      // CR4-22: a late result for a previous model/mode is dropped.
      if (predictGuardRef.current.isCurrent(ticket, identity)) setResult(response);
    } catch (err) {
      if (predictGuardRef.current.isCurrent(ticket, identity)) {
        setError(errorMessage(err, "Prediction failed."));
      }
    } finally {
      if (predictGuardRef.current.isCurrent(ticket, identity)) setBusy(false);
    }
  }

  if (models === null) return <Skeleton />;
  if (models.length === 0) {
    return (
      <EmptyState
        variant="model"
        title="No registered image models yet"
        description="Upload an image dataset and complete a training run; the registered candidate model will appear here for single and batch prediction."
      />
    );
  }
  return (
    <div className={styles.panel}>
      <div className={styles.formGrid}>
        <SelectField
          label="Image model version"
          value={modelId}
          options={models.map((model) => ({
            label: `${model.model_name ?? model.architecture} v${model.version} · ${model.architecture}` +
              (model.accuracy !== null ? ` · ${formatPercent(model.accuracy)}` : "") +
              (model.artifact_available ? "" : " (artifact unavailable)"),
            value: model.model_version_id,
            disabled: !model.artifact_available,
          }))}
          onChange={(event) => { predictGuardRef.current.invalidate(); setResult(null); setModelId(event.currentTarget.value); }}
        />
        <SelectField
          label="Prediction mode"
          value={mode}
          options={[
            { label: "Single image", value: "single" },
            { label: "Batch (up to 32 images)", value: "batch" },
          ]}
          onChange={(event) => {
            predictGuardRef.current.invalidate();
            setMode(event.currentTarget.value as "single" | "batch");
            setFiles([]);
            setResult(null);
          }}
        />
        <TextInput
          label={mode === "single" ? "Image file" : "Image files"}
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp"
          multiple={mode === "batch"}
          onChange={(event) => {
            const selected = Array.from(event.currentTarget.files ?? []);
            setFiles(selected);
            setError(selected.length ? validateImageBatch(selected) ?? "" : "");
          }}
        />
      </div>
      <p className={styles.note}>
        Uploaded prediction images are processed in memory and are not added
        to any dataset.
      </p>
      {error && <Alert tone="error" title="Prediction">{error}</Alert>}
      <div className={styles.actions}>
        <Button type="button" loading={busy} disabled={!modelId || files.length === 0}
          leadingIcon={<Upload size={15} aria-hidden="true" />} onClick={() => void predict()}>
          Predict
        </Button>
        {files.length > 0 && <span className={styles.note}>{files.length} file(s) selected</span>}
      </div>
      {result && (
        <div className={styles.results} aria-live="polite">
          <p className={styles.note}>
            {result.successful_images}/{result.total_images} succeeded ·{" "}
            {result.architecture} · {result.duration_ms} ms
          </p>
          {result.predictions.map((item) => (
            <div className={styles.resultCard} key={item.index}>
              <strong>{item.filename}</strong>
              {item.status === "error" ? (
                <Alert tone="error" title="Could not predict">{item.error ?? "Invalid image."}</Alert>
              ) : (
                <>
                  <span>
                    Predicted <Badge tone="brand">{item.predicted_class}</Badge>{" "}
                    confidence {formatPercent(item.confidence)}
                  </span>
                  {[...item.probabilities]
                    .sort((a, b) => b.probability - a.probability)
                    .map((probability) => (
                      <div className={styles.probRow} key={probability.class_name}>
                        <span>{probability.class_name}</span>
                        <div className={styles.barTrack}>
                          <div className={styles.barFill} style={{ width: `${probability.probability * 100}%` }} />
                        </div>
                        <span>{formatPercent(probability.probability)}</span>
                      </div>
                    ))}
                </>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ImageResultsPanel({
  token,
  sessionId,
  runId,
}: {
  token: string;
  sessionId: string;
  runId?: string | null;
}) {
  const [evaluation, setEvaluation] = useState<ImageEvaluationSummary | null>(null);
  const [modelLabel, setModelLabel] = useState("");
  const [candidates, setCandidates] = useState<Array<{id:string;label:string}>>([]);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [state, setState] = useState<"loading" | "ready" | "empty" | "error">("loading");
  const [error, setError] = useState("");
  const [reportBusy, setReportBusy] = useState(false);
  const [reportNotice, setReportNotice] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    (async () => {
      try {
        const page = await listImageRegistryModels(token, controller.signal, sessionId, runId);
        const candidates = page.items.filter(
          (item) => item.session_id === sessionId && (!runId || item.run_id === runId),
        );
        if (candidates.length === 0) {
          setState("empty");
          return;
        }
        setCandidates(candidates.map((item) => ({
          id: item.id,
          label: `${item.model_name ?? item.image_architecture ?? "Image model"} v${item.version}`,
        })));
        setSelectedModelId(candidates[0].id);
        const detail = await getModelRegistryDetail(token, candidates[0].id, controller.signal);
        setModelLabel(
          `${detail.model_name ?? detail.image_architecture ?? "Image model"} v${detail.version}` +
            (detail.image_architecture ? ` · ${detail.image_architecture}` : ""),
        );
        setEvaluation(detail.image_evaluation);
        setState("ready");
      } catch (err) {
        if (!isApiCancelled(err)) {
          setError(errorMessage(err, "Image results could not be loaded."));
          setState("error");
        }
      }
    })();
    return () => controller.abort();
  }, [token, sessionId, runId]);

  async function selectModel(modelId: string) {
    setSelectedModelId(modelId);
    try {
      const detail = await getModelRegistryDetail(token, modelId);
      setModelLabel(`${detail.model_name ?? detail.image_architecture ?? "Image model"} v${detail.version}` + (detail.image_architecture ? ` · ${detail.image_architecture}` : ""));
      setEvaluation(detail.image_evaluation);
    } catch (err) {
      if (!isApiCancelled(err)) setError(errorMessage(err, "Image model could not be loaded."));
    }
  }

  async function generateAndDownloadReport() {
    setReportBusy(true);
    setError("");
    setReportNotice("");
    try {
      const generated = await generateSessionReport(token, sessionId, runId ?? undefined);
      if (generated.status === "failed" || generated.formats.length === 0) {
        // A failed generation has no file to download; do not fall
        // through to an HTML download that can only 404 (Gate 5).
        setError(
          generated.message || "The image report could not be generated.",
        );
        return;
      }
      const format = generated.formats.includes("pdf") ? "pdf" : "html";
      const file = await downloadSessionReport(
        token, sessionId, format, undefined, runId ?? undefined,
      );
      saveBlobAsDownload(file.blob, file.filename
        || generated.download_filenames[format]
        || `image-report.${format}`);
      setReportNotice(
        generated.status === "html_only"
          ? "HTML report generated and downloaded (PDF unavailable in this environment)."
          : "Report generated and downloaded.",
      );
    } catch (err) {
      setError(errorMessage(err, "The image report could not be generated."));
    } finally {
      setReportBusy(false);
    }
  }

  if (state === "loading") return <Skeleton />;
  if (state === "error") return <Alert tone="error" title="Image results">{error}</Alert>;
  if (state === "empty") {
    return (
      <EmptyState
        variant="model"
        title="No registered image model for this session yet"
        description="Complete an image training run from the dataset details; its evaluation, report, and notebook export will appear here."
      />
    );
  }
  return (
    <div className={styles.panel}>
      {candidates.length > 1 ? (
        <SelectField label="Image model version" value={selectedModelId} options={candidates.map((item)=>({label:item.label,value:item.id}))} onChange={(event)=>void selectModel(event.currentTarget.value)} />
      ) : <p className={styles.note}>{modelLabel}</p>}
      {evaluation ? (
        <ImageEvaluationPanel evaluation={evaluation} />
      ) : (
        <Alert tone="warning" title="No recorded evaluation">
          This model has no recorded evaluation metrics; nothing is invented.
        </Alert>
      )}
      {error && <Alert tone="error" title="Report">{error}</Alert>}
      {reportNotice && <Alert tone="success" title="Report">{reportNotice}</Alert>}
      <div className={styles.actions}>
        <Button type="button" variant="outline" loading={reportBusy}
          onClick={() => void generateAndDownloadReport()}>
          Generate &amp; download report
        </Button>
        <span className={styles.note}>
          {isDesktopRuntime()
            ? "Notebook download (saved to your Downloads folder), manual Colab upload, and Open in Kaggle are available in the notebook export section for the selected run. Direct Colab opening is not available in the desktop app."
            : "Notebook Download / Open in Colab / Open in Kaggle is available in the notebook export section for the selected run."}
        </span>
      </div>
    </div>
  );
}
