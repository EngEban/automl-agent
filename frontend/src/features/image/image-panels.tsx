"use client";

/**
 * Shared image-classification panels (Phase 11), mounted inside the
 * existing Datasets / Models / Playground / Results pages rather than a
 * parallel image section.  Carbon & Citrus tokens + shared UI controls.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { ImageIcon, Images, Play, Square, Table2, Upload } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Alert, EmptyState, Skeleton } from "@/components/ui/feedback";
import { CheckboxField, SelectField, TextInput } from "@/components/ui/form-controls";
import { Badge, Card } from "@/components/ui/surfaces";
import {
  cancelRun,
  downloadImagePreview,
  getImageSummary,
  getRunEvents,
  getRunStatus,
  listImagePlaygroundModels,
  listImageRegistryModels,
  predictImageBatch,
  predictImageSingle,
  startImageTraining,
} from "@/features/image/image-api";
import {
  classDistribution,
  confusionCells,
  curvePolyline,
  epochHistoryFromEvents,
  formatPercent,
  imageQualityNotes,
  isTerminalRunStatus,
  recommendedImageConfig,
  seriesPolyline,
  topConfusions,
  validateImageConfig,
  type EpochPoint,
  type ModalityFilter,
} from "@/features/image/image-state";
import { ApiError, isApiCancelled } from "@/lib/api/client";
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
} from "@/types/api";
import styles from "./image-panels.module.css";

function errorMessage(error: unknown, fallback: string): string {
  if (error instanceof ApiError) return error.message || fallback;
  return fallback;
}

export function ModalitySwitch({
  value,
  onChange,
  includeAll = true,
  label = "Dataset modality",
}: {
  value: ModalityFilter;
  onChange: (value: ModalityFilter) => void;
  includeAll?: boolean;
  label?: string;
}) {
  const options: Array<{ value: ModalityFilter; label: string; icon: typeof Table2 }> = [
    ...(includeAll ? [{ value: "all" as const, label: "All", icon: Images }] : []),
    { value: "tabular", label: "Tabular", icon: Table2 },
    { value: "image", label: "Image", icon: ImageIcon },
  ];
  return (
    <div className={styles.switch} role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
        >
          <option.icon size={14} aria-hidden="true" /> {option.label}
        </button>
      ))}
    </div>
  );
}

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

  useEffect(() => {
    const controller = new AbortController();
    getImageSummary(token, sessionId, controller.signal)
      .then((summary) => {
        setMeta(summary);
        onSummary?.(summary);
      })
      .catch((err: unknown) => {
        if (!isApiCancelled(err)) {
          setError(errorMessage(err, "Image dataset summary could not be loaded."));
        }
      });
    return () => controller.abort();
    // onSummary is a stable-enough callback from the parent detail view.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, sessionId]);

  useEffect(() => {
    if (!meta) return;
    let cancelled = false;
    const urls: string[] = [];
    Promise.all(
      meta.preview.slice(0, 12).map(async (item) => {
        try {
          const file = await downloadImagePreview(token, sessionId, item.relative_path);
          const url = URL.createObjectURL(file.blob);
          urls.push(url);
          return { url, className: item.class_name };
        } catch {
          return null;
        }
      }),
    ).then((items) => {
      if (!cancelled) {
        setPreviews(items.filter((item): item is { url: string; className: string } => item !== null));
      }
    });
    return () => {
      cancelled = true;
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [meta, token, sessionId]);

  if (error) return <Alert tone="error" title="Image dataset">{error}</Alert>;
  if (!meta) return <Skeleton />;
  const distribution = classDistribution(meta);
  const notes = imageQualityNotes(meta);
  return (
    <div className={styles.panel}>
      <div className={styles.grid}>
        <div className={styles.metric}><span>Images</span><strong>{meta.total_images.toLocaleString()}</strong></div>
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
              <span>{row.count.toLocaleString()} ({formatPercent(row.share)})</span>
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
      <p className={styles.note}>
        Formats: {Object.entries(meta.format_counts).map(([name, count]) => `${name} ${count}`).join(", ") || "—"}
        {" · "}Duplicates: {meta.duplicate_image_count}
        {" · "}Cross-class duplicates: {meta.cross_class_duplicate_count}
      </p>
    </div>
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
  const [config, setConfig] = useState<ImageTrainingConfig>(() => recommendedImageConfig(meta));
  const [run, setRun] = useState<AnalysisRunStatus | null>(null);
  const [epochs, setEpochs] = useState<EpochPoint[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const pollRef = useRef<number | null>(null);

  const errors = useMemo(() => validateImageConfig(config), [config]);

  async function poll(runId: string) {
    try {
      const [status, events] = await Promise.all([
        getRunStatus(token, runId),
        getRunEvents(token, runId),
      ]);
      setRun(status);
      setEpochs(epochHistoryFromEvents(events.items));
      if (!isTerminalRunStatus(status.status)) {
        pollRef.current = window.setTimeout(() => {
          void poll(runId);
        }, 3000);
      }
    } catch (err) {
      if (!isApiCancelled(err)) {
        setError(errorMessage(err, "Training status could not be refreshed."));
      }
    }
  }

  useEffect(() => () => {
    if (pollRef.current) window.clearTimeout(pollRef.current);
  }, []);

  function update(patch: Partial<ImageTrainingConfig>) {
    setConfig((current) => ({ ...current, ...patch }));
  }

  async function start() {
    setBusy(true);
    setError("");
    try {
      const accepted = await startImageTraining(token, sessionId, config);
      onRunStarted?.(accepted.run_id);
      await poll(accepted.run_id);
    } catch (err) {
      setError(errorMessage(err, "Image training could not be started."));
    } finally {
      setBusy(false);
    }
  }

  const running = run !== null && !isTerminalRunStatus(run.status);
  return (
    <Card className={styles.panel}>
      <h3>Train image classifier</h3>
      <p className={styles.note}>
        Recommended defaults for {meta.total_images.toLocaleString()} images across{" "}
        {meta.classes.length} classes. Pretrained weights stay off unless you
        explicitly name them (they download weights).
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
          onChange={(event) => update({ architecture: event.currentTarget.value as ImageTrainingConfig["architecture"] })}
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
        <TextInput label="Epochs" type="number" min={1} max={50} value={config.epochs}
          onChange={(event) => update({ epochs: Number(event.currentTarget.value) })} />
        <TextInput label="Batch size" type="number" min={1} max={64} value={config.batch_size}
          onChange={(event) => update({ batch_size: Number(event.currentTarget.value) })} />
        <TextInput label="Image size" type="number" min={32} max={384} step={32}
          value={config.preprocessing.image_size}
          onChange={(event) => update({ preprocessing: { image_size: Number(event.currentTarget.value) } })} />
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
            pretrained_weights: event.currentTarget.checked ? config.pretrained_weights : null,
          })}
        />
        {config.pretrained && (
          <TextInput
            label="Pretrained weights identifier"
            hint="Exact torchvision weights name, e.g. IMAGENET1K_V1"
            value={config.pretrained_weights ?? ""}
            onChange={(event) => update({ pretrained_weights: event.currentTarget.value })}
          />
        )}
      </div>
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
            Run <code>{run.id}</code> · {run.progress_percent}% ·{" "}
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
      </div>
      <section aria-label="Per-class metrics">
        <h4>Per-class metrics</h4>
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
            <tbody>
              {Object.entries(evaluation.per_class).map(([name, metrics]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td>{formatPercent(metrics.precision)}</td>
                  <td>{formatPercent(metrics.recall)}</td>
                  <td>{metrics.f1.toFixed(3)}</td>
                  <td>{metrics.support}</td>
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

  async function predict() {
    if (!modelId || files.length === 0) return;
    setBusy(true);
    setError("");
    try {
      const response = mode === "single"
        ? await predictImageSingle(token, modelId, files[0])
        : await predictImageBatch(token, modelId, files);
      setResult(response);
    } catch (err) {
      setError(errorMessage(err, "Prediction failed."));
    } finally {
      setBusy(false);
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
          onChange={(event) => setModelId(event.currentTarget.value)}
        />
        <SelectField
          label="Prediction mode"
          value={mode}
          options={[
            { label: "Single image", value: "single" },
            { label: "Batch (up to 32 images)", value: "batch" },
          ]}
          onChange={(event) => {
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
          onChange={(event) => setFiles(Array.from(event.currentTarget.files ?? []))}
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
  const [state, setState] = useState<"loading" | "ready" | "empty" | "error">("loading");
  const [error, setError] = useState("");
  const [reportBusy, setReportBusy] = useState(false);
  const [reportNotice, setReportNotice] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    (async () => {
      try {
        const page = await listImageRegistryModels(token, controller.signal);
        const candidates = page.items.filter(
          (item) => item.session_id === sessionId && (!runId || item.run_id === runId),
        );
        if (candidates.length === 0) {
          setState("empty");
          return;
        }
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

  async function generateAndDownloadReport() {
    setReportBusy(true);
    setError("");
    setReportNotice("");
    try {
      const generated = await generateSessionReport(token, sessionId, runId ?? undefined);
      const format = generated.formats.includes("pdf") ? "pdf" : "html";
      const file = await downloadSessionReport(
        token, sessionId, format, undefined, runId ?? undefined,
      );
      const url = URL.createObjectURL(file.blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = file.filename
        || generated.download_filenames[format]
        || `image-report.${format}`;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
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
      <p className={styles.note}>{modelLabel}</p>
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
          Notebook Download / Open in Colab / Open in Kaggle is available in
          the notebook export section for the selected run.
        </span>
      </div>
    </div>
  );
}
