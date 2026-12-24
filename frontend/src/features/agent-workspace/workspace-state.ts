import type {
  AnalysisTaskType,
  FeatureSelectionDraft,
  PreprocessingDraft,
} from "./analysis-studio-state";
import type { CvScoring, ModelSelection } from "@/types/api";

export interface WorkspaceStateSnapshot {
  sessionId: string;
  draft: string;
  targetColumn: string;
  taskType: AnalysisTaskType;
  featureSelectionEnabled: boolean;
  featureSelectionMethod: FeatureSelectionDraft["method"];
  featureSelectionTopK: string;
  featureSelectionMinimum: string;
  featureSelectionThreshold: string;
  featureSelectionTrees: string;
  featureSelectionAlpha: string;
  featureSelectionCValue: string;
  featureSelectionMaxIter: string;
  featureSelectionStep: string;
  featureSelectionDirection: FeatureSelectionDraft["direction"];
  modelSelection: ModelSelection[];
  cvFolds: string;
  cvScoring: CvScoring | "";
  tuningEnabled: boolean | null;
  tuningTrials: string;
  preprocessing: PreprocessingDraft;
}

const STORAGE_KEY_PREFIX = "automl-agent:workspace-state:v1:";

const featureMethods = new Set<FeatureSelectionDraft["method"]>([
  "variance_filter",
  "correlation_filter",
  "mutual_information",
  "univariate_test",
  "chi2",
  "extra_trees",
  "l1_model",
  "rfe",
  "sfs",
]);
const scorings = new Set<CvScoring>([
  "Accuracy",
  "F1_Weighted",
  "F1_Macro",
  "R2",
  "RMSE",
  "MAE",
]);
const numericImputations = new Set<PreprocessingDraft["numericImputation"]>([
  "automatic",
  "median",
  "mean",
  "most_frequent",
  "constant",
]);
const categoricalImputations = new Set<PreprocessingDraft["categoricalImputation"]>([
  "automatic",
  "most_frequent",
  "constant",
]);
const scalings = new Set<PreprocessingDraft["scaling"]>(["automatic", "standard", "none"]);
const unknownHandling = new Set<PreprocessingDraft["categoricalUnknownHandling"]>([
  "automatic",
  "infrequent_if_exist",
  "ignore",
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isString(value: unknown): value is string {
  return typeof value === "string";
}

function readSnapshot(value: unknown): WorkspaceStateSnapshot | null {
  if (!isRecord(value) || !isRecord(value.preprocessing)) return null;
  const preprocessing = value.preprocessing;
  if (
    !isString(value.sessionId)
    || !isString(value.draft)
    || !isString(value.targetColumn)
    || !(value.taskType === "" || value.taskType === "classification" || value.taskType === "regression")
    || typeof value.featureSelectionEnabled !== "boolean"
    || !isString(value.featureSelectionMethod)
    || !featureMethods.has(value.featureSelectionMethod as FeatureSelectionDraft["method"])
    || !isString(value.featureSelectionTopK)
    || !isString(value.featureSelectionMinimum)
    || !isString(value.featureSelectionThreshold)
    || !isString(value.featureSelectionTrees)
    || (value.featureSelectionAlpha !== undefined && !isString(value.featureSelectionAlpha))
    || (value.featureSelectionCValue !== undefined && !isString(value.featureSelectionCValue))
    || (value.featureSelectionMaxIter !== undefined && !isString(value.featureSelectionMaxIter))
    || (value.featureSelectionStep !== undefined && !isString(value.featureSelectionStep))
    || (value.featureSelectionDirection !== undefined
      && value.featureSelectionDirection !== "forward" && value.featureSelectionDirection !== "backward")
    || !Array.isArray(value.modelSelection)
    || !value.modelSelection.every((model) => isString(model) && model.length > 0 && model.length <= 100)
    || new Set(value.modelSelection).size !== value.modelSelection.length
    || !isString(value.cvFolds)
    || !(value.cvScoring === "" || (isString(value.cvScoring) && scorings.has(value.cvScoring as CvScoring)))
    || !(value.tuningEnabled === null || typeof value.tuningEnabled === "boolean")
    || !isString(value.tuningTrials)
    || !isString(preprocessing.numericImputation)
    || !numericImputations.has(preprocessing.numericImputation as PreprocessingDraft["numericImputation"])
    || !isString(preprocessing.numericFillValue)
    || typeof preprocessing.numericMissingIndicator !== "boolean"
    || !isString(preprocessing.categoricalImputation)
    || !categoricalImputations.has(preprocessing.categoricalImputation as PreprocessingDraft["categoricalImputation"])
    || !isString(preprocessing.categoricalFillValue)
    || typeof preprocessing.categoricalMissingIndicator !== "boolean"
    || !isString(preprocessing.scaling)
    || !scalings.has(preprocessing.scaling as PreprocessingDraft["scaling"])
    || !isString(preprocessing.categoricalUnknownHandling)
    || !unknownHandling.has(preprocessing.categoricalUnknownHandling as PreprocessingDraft["categoricalUnknownHandling"])
    || !isString(preprocessing.rareThreshold)
    || !isString(preprocessing.maxCategories)
  ) {
    return null;
  }

  return {
    sessionId: value.sessionId,
    draft: value.draft,
    targetColumn: value.targetColumn,
    taskType: value.taskType as AnalysisTaskType,
    featureSelectionEnabled: value.featureSelectionEnabled,
    featureSelectionMethod: value.featureSelectionMethod as FeatureSelectionDraft["method"],
    featureSelectionTopK: value.featureSelectionTopK,
    featureSelectionMinimum: value.featureSelectionMinimum,
    featureSelectionThreshold: value.featureSelectionThreshold,
    featureSelectionTrees: value.featureSelectionTrees,
    featureSelectionAlpha: isString(value.featureSelectionAlpha) ? value.featureSelectionAlpha : "",
    featureSelectionCValue: isString(value.featureSelectionCValue) ? value.featureSelectionCValue : "",
    featureSelectionMaxIter: isString(value.featureSelectionMaxIter) ? value.featureSelectionMaxIter : "",
    featureSelectionStep: isString(value.featureSelectionStep) ? value.featureSelectionStep : "",
    featureSelectionDirection: value.featureSelectionDirection === "backward" ? "backward" : "forward",
    modelSelection: value.modelSelection as ModelSelection[],
    cvFolds: value.cvFolds,
    cvScoring: value.cvScoring as CvScoring | "",
    tuningEnabled: value.tuningEnabled,
    tuningTrials: value.tuningTrials,
    preprocessing: {
      numericImputation: preprocessing.numericImputation as PreprocessingDraft["numericImputation"],
      numericFillValue: preprocessing.numericFillValue,
      numericMissingIndicator: preprocessing.numericMissingIndicator,
      categoricalImputation: preprocessing.categoricalImputation as PreprocessingDraft["categoricalImputation"],
      categoricalFillValue: preprocessing.categoricalFillValue,
      categoricalMissingIndicator: preprocessing.categoricalMissingIndicator,
      scaling: preprocessing.scaling as PreprocessingDraft["scaling"],
      categoricalUnknownHandling: preprocessing.categoricalUnknownHandling as PreprocessingDraft["categoricalUnknownHandling"],
      rareThreshold: preprocessing.rareThreshold,
      maxCategories: preprocessing.maxCategories,
    },
  };
}

export function workspaceStateStorageKey(ownerId: string): string {
  return `${STORAGE_KEY_PREFIX}${ownerId}`;
}

export function initialWorkspaceSessionId(
  requestedSessionId: string | null,
  requestedRunId: string | null,
  savedSessionId: string | null,
): string {
  if (requestedSessionId) return requestedSessionId;
  if (requestedRunId) return "";
  return savedSessionId ?? "";
}

export function shouldRestoreWorkspaceState(
  savedSessionId: string | null,
  selectedSessionId: string,
  requestedSessionId: string | null,
): boolean {
  return Boolean(
    savedSessionId
    && savedSessionId === selectedSessionId
    && (!requestedSessionId || requestedSessionId === savedSessionId),
  );
}

export function getWorkspaceSessionStorage(): Storage | null {
  if (typeof window === "undefined") return null;
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

export function readWorkspaceState(
  storage: Pick<Storage, "getItem"> | null,
  ownerId: string,
): WorkspaceStateSnapshot | null {
  if (!storage || !ownerId) return null;
  try {
    const raw = storage.getItem(workspaceStateStorageKey(ownerId));
    if (!raw) return null;
    const stored = JSON.parse(raw) as unknown;
    return isRecord(stored) && stored.version === 1 ? readSnapshot(stored.state) : null;
  } catch {
    return null;
  }
}

export function saveWorkspaceState(
  storage: Pick<Storage, "setItem"> | null,
  ownerId: string,
  state: WorkspaceStateSnapshot,
): boolean {
  if (!storage || !ownerId) return false;
  try {
    storage.setItem(
      workspaceStateStorageKey(ownerId),
      JSON.stringify({ version: 1, state }),
    );
    return true;
  } catch {
    return false;
  }
}

export function clearWorkspaceState(
  storage: Pick<Storage, "removeItem"> | null,
  ownerId: string,
): boolean {
  if (!storage || !ownerId) return false;
  try {
    storage.removeItem(workspaceStateStorageKey(ownerId));
    return true;
  } catch {
    return false;
  }
}
