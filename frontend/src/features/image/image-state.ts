/**
 * Pure image-classification view state (Phase 11).
 *
 * Kept free of React/fetch so it is unit-testable with node --test, like
 * the other feature *-state modules.  Types mirror backend contracts in
 * src/types/api.ts; this module never invents metrics.
 */
import type {
  ImageDatasetMeta,
  ImageEvaluationSummary,
  ImageTrainingConfig,
  RunEventRead,
  SessionListItem,
} from "@/types/api";

export type ModalityFilter = "all" | "tabular" | "image";

export function sessionModality(
  session: Pick<SessionListItem, "modality">,
): "tabular" | "image" {
  return session.modality === "image" ? "image" : "tabular";
}

export function filterSessionsByModality<T extends Pick<SessionListItem, "modality">>(
  sessions: T[],
  filter: ModalityFilter,
): T[] {
  if (filter === "all") return sessions;
  return sessions.filter((session) => sessionModality(session) === filter);
}

export interface ClassDistributionRow {
  name: string;
  count: number;
  share: number;
}

export function classDistribution(meta: ImageDatasetMeta): ClassDistributionRow[] {
  const total = meta.total_images || 1;
  return meta.classes.map((item) => ({
    name: item.name,
    count: item.count,
    share: item.count / total,
  }));
}

export function imageQualityNotes(meta: ImageDatasetMeta): string[] {
  const notes: string[] = [];
  if (meta.imbalance_ratio >= 3) {
    notes.push(
      `Classes are imbalanced (${meta.imbalance_ratio.toFixed(1)}:1). ` +
        "Balanced class weighting is recommended.",
    );
  }
  const smallest = Math.min(...meta.classes.map((item) => item.count));
  if (smallest < 10) {
    notes.push(
      `The smallest class has ${smallest} images; its per-class metrics ` +
        "will be unreliable.",
    );
  }
  if (meta.cross_class_duplicate_count > 0) {
    notes.push(
      `${meta.cross_class_duplicate_count} image(s) appear under more than ` +
        "one class (possible label noise). They stay in one split.",
    );
  } else if (meta.duplicate_image_count > 0) {
    notes.push(
      `${meta.duplicate_image_count} duplicate image(s) are grouped into ` +
        "one split to prevent leakage.",
    );
  }
  return notes;
}

/**
 * Sensible defaults mirroring the Agent recommendation heuristics.
 * On desktop pretrained weights default OFF: they are an explicit
 * network download, and the desktop app must work offline / on a
 * weak connection without silently fetching weights on first run.
 * The user can still switch them on (explicit download) in the
 * panel. Without pretrained weights there is no backbone to freeze,
 * so desktop also defaults to fine-tuning from scratch.
 */
export function recommendedImageConfig(
  meta: ImageDatasetMeta,
  options: { desktop?: boolean } = {},
): ImageTrainingConfig {
  const desktop = options.desktop ?? false;
  const total = meta.total_images;
  const architecture =
    total < 500
      ? "mobilenet_v3_small"
      : total < 5000
        ? "resnet18"
        : "efficientnet_b0";
  const imageSize =
    meta.dimensions.mean_width && meta.dimensions.mean_width < 80
      ? 96
      : total < 500
        ? 160
        : 224;
  return {
    architecture,
    // Transfer learning is recommended below 5,000 images: training
    // from scratch on small data usually underperforms. The user can
    // switch it off; weights download only when this config runs.
    // Desktop opts out of the default download (see above).
    pretrained: !desktop && total < 5000,
    pretrained_weights: !desktop && total < 5000 ? PRETRAINED_WEIGHTS[architecture] : null,
    epochs: total < 500 ? 15 : total < 5000 ? 12 : 10,
    batch_size: 32,
    learning_rate: 0.001,
    weight_decay: 0.0001,
    optimizer: "adamw",
    training_mode: desktop ? "fine_tuning" : "transfer",
    loss: "cross_entropy",
    label_smoothing: 0,
    class_weighting: meta.imbalance_ratio >= 2 ? "balanced" : "none",
    freeze_backbone_epochs: desktop ? 0 : total >= 500 ? 2 : 0,
    early_stopping_patience: 5,
    device: "auto",
    seed: 42,
    deterministic_algorithms: false,
    preprocessing: { image_size: imageSize },
    splits: { train_ratio: 0.7, val_ratio: 0.15, test_ratio: 0.15, seed: 42 },
  };
}

export const PRETRAINED_WEIGHTS: Record<ImageTrainingConfig["architecture"], string> = {
  resnet18: "ResNet18_Weights.IMAGENET1K_V1",
  mobilenet_v3_small: "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
  efficientnet_b0: "EfficientNet_B0_Weights.IMAGENET1K_V1",
};

export function validateImageConfig(config: ImageTrainingConfig): string[] {
  const errors: string[] = [];
  if (config.epochs < 1 || config.epochs > 200) {
    errors.push("Epochs must be between 1 and 200.");
  }
  if (config.batch_size < 1 || config.batch_size > 512) {
    errors.push("Batch size must be between 1 and 512.");
  }
  const size = config.preprocessing.image_size;
  if (size < 32 || size > 512) {
    errors.push("Image size must be between 32 and 512.");
  }
  if (!(config.learning_rate > 0) || config.learning_rate > 1) {
    errors.push("Learning rate must be greater than 0 and at most 1.");
  }
  if (config.freeze_backbone_epochs > config.epochs) {
    errors.push("Frozen-backbone epochs cannot exceed total epochs.");
  }
  if (config.pretrained && config.pretrained_weights !== PRETRAINED_WEIGHTS[config.architecture]) {
    errors.push(
      "Pretrained weights must match the selected architecture; " +
        "nothing is downloaded silently.",
    );
  }
  const splitTotal =
    config.splits.train_ratio + config.splits.val_ratio + config.splits.test_ratio;
  if (Math.abs(splitTotal - 1) > 1e-6) {
    errors.push("Split ratios must sum to 1.");
  }
  return errors;
}

export interface EpochPoint {
  epoch: number;
  trainLoss: number | null;
  trainAccuracy: number | null;
  valLoss: number | null;
  valAccuracy: number | null;
}

function numberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** Extract per-epoch history from recorded image.epoch run events. */
export function epochHistoryFromEvents(events: RunEventRead[]): EpochPoint[] {
  const points: EpochPoint[] = [];
  for (const event of events) {
    if (event.event_type !== "image.epoch") continue;
    const payload = event.payload ?? {};
    const history =
      typeof payload.history === "object" && payload.history !== null
        ? (payload.history as Record<string, unknown>)
        : payload;
    const epoch = numberOrNull(history.epoch);
    if (epoch === null) continue;
    points.push({
      epoch,
      trainLoss: numberOrNull(history.train_loss),
      trainAccuracy: numberOrNull(history.train_accuracy),
      valLoss: numberOrNull(history.val_loss),
      valAccuracy: numberOrNull(history.val_accuracy),
    });
  }
  return points.sort((a, b) => a.epoch - b.epoch);
}

export function isTerminalRunStatus(status: string): boolean {
  return [
    "succeeded", "completed", "failed", "cancelled", "partially_completed",
  ].includes(status);
}

/** SVG polyline points for a 0..1 curve in a width×height box. */
export function curvePolyline(
  points: Array<{ x: number; y: number }>,
  width = 260,
  height = 160,
): string {
  return points
    .map((point) => {
      const x = Math.min(1, Math.max(0, point.x)) * width;
      const y = height - Math.min(1, Math.max(0, point.y)) * height;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

/** Normalized series polyline (loss/accuracy over epochs). */
export function seriesPolyline(
  values: Array<number | null>,
  width = 260,
  height = 120,
): string {
  const present = values.filter((value): value is number => value !== null);
  if (present.length < 2) return "";
  const min = Math.min(...present);
  const max = Math.max(...present);
  const span = max - min || 1;
  return values
    .map((value, index) => {
      if (value === null) return null;
      const x = (index / (values.length - 1)) * width;
      const y = height - ((value - min) / span) * (height - 8) - 4;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .filter((point): point is string => point !== null)
    .join(" ");
}

export interface ConfusionCell {
  actual: string;
  predicted: string;
  count: number;
  intensity: number;
  diagonal: boolean;
}

export function confusionCells(
  evaluation: ImageEvaluationSummary,
): ConfusionCell[][] {
  const names = evaluation.class_names;
  const max = Math.max(1, ...evaluation.confusion_matrix.flat());
  return evaluation.confusion_matrix.map((row, i) =>
    row.map((count, j) => ({
      actual: names[i] ?? String(i),
      predicted: names[j] ?? String(j),
      count,
      intensity: count / max,
      diagonal: i === j,
    })),
  );
}

export function topConfusions(
  evaluation: ImageEvaluationSummary,
  limit = 5,
): Array<{ actual: string; predicted: string; count: number }> {
  return confusionCells(evaluation)
    .flat()
    .filter((cell) => !cell.diagonal && cell.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, limit)
    .map(({ actual, predicted, count }) => ({ actual, predicted, count }));
}

export { formatPercent } from "../../lib/shared.ts";

/** Model identity shown before any Grad-CAM / ONNX action. */
export interface ImageModelIdentity {
  id: string;
  model_name?: string | null;
  version?: number | null;
  image_architecture?: string | null;
  lifecycle_status?: string | null;
}

export function imageModelIdentityLabel(model: ImageModelIdentity): string {
  const name = model.model_name || model.image_architecture || "Image model";
  const version = model.version != null ? ` v${model.version}` : "";
  const architecture = model.image_architecture ? ` · ${model.image_architecture}` : "";
  const lifecycle = model.lifecycle_status ? ` · ${model.lifecycle_status}` : "";
  return `${name}${version}${architecture}${lifecycle} · ${model.id}`;
}

/**
 * Grad-CAM must explain the exact model that produced the recorded
 * errors, never whatever model happens to be newest in the registry.
 */
export function gradCamModelVersionId(
  errors: { model_version_id?: string | null } | null | undefined,
): string | null {
  const id = errors?.model_version_id?.trim();
  return id ? id : null;
}

/** Default ONNX target: newest non-archived model, else newest overall. */
export function defaultOnnxModelId(
  models: Array<Pick<ImageModelIdentity, "id" | "lifecycle_status">>,
): string {
  const active = models.find(
    (model) => (model.lifecycle_status ?? "").toLowerCase() !== "archived",
  );
  return (active ?? models[0])?.id ?? "";
}

export interface RunSelectionMetrics {
  selection_split?: string | null;
  selection_macro_f1?: number | null;
  selection_accuracy?: number | null;
  selection_sample_count?: number | null;
}

/** Validation selection_* summary for a compared run, or null if absent. */
export function runSelectionSummary(
  metrics: RunSelectionMetrics | null | undefined,
): string | null {
  if (!metrics) return null;
  const parts: string[] = [];
  if (metrics.selection_split) parts.push(`selection split ${metrics.selection_split}`);
  if (metrics.selection_macro_f1 != null) {
    parts.push(`selection macro F1 ${metrics.selection_macro_f1.toFixed(3)}`);
  }
  if (metrics.selection_accuracy != null) {
    parts.push(`selection accuracy ${metrics.selection_accuracy.toFixed(3)}`);
  }
  if (metrics.selection_sample_count != null) {
    parts.push(`selection samples ${metrics.selection_sample_count}`);
  }
  return parts.length > 0 ? parts.join(" · ") : null;
}
