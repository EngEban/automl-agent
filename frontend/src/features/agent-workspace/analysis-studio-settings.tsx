"use client";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import Link from "next/link";
import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronDown, Database, Gauge, Layers3, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { CheckboxField, SelectField, TextInput, Toggle } from "@/components/ui/form-controls";
import { elementDirection, nextRadioIndex } from "@/components/ui/radio-group";
import type { AnalysisOptions, ExecutionPlanResponse, FeatureSelectionRecommendation, ModelCatalogEntry, SessionDetails, TargetlessExecutionOptions, TargetlessCompositionOptions } from "@/types/api";
import { FeatureSelectionRecommendationPanel } from "./feature-selection-recommendation-panel";
import { ColumnPicker } from "./column-picker";
import { FeatureSelectionBenchmarkPanel } from "./feature-selection-benchmark-panel";
import { FeatureSelectionDraftFields } from "./feature-selection-draft-fields";
import {
  benchmarkTrainingContextSummary,
  benchmarkTrainingOptions,
} from "./feature-selection-benchmark-state";
import { getModelCatalog } from "./model-catalog-api";
import { availableModelOptions } from "./model-catalog-state";
import { buildClusteringExecutionOptions } from "./analysis-studio-clustering-state";
import { buildAnomalyExecutionOptions, parameterMaximum, type AnomalyLabelValueType } from "./analysis-studio-anomaly-state";
import { buildDimensionalityReductionExecutionOptions } from "./analysis-studio-dimensionality-reduction-state";
import { buildCompositionOptions } from "./analysis-studio-composition-state";
import {
  DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT,
  targetlessFeatureSelectionConfigFromDraft,
  targetlessFeatureSelectionSummary,
  type TargetlessFeatureSelectionDraft,
  type TargetlessFeatureSelectionMethod,
} from "./analysis-studio-targetless-feature-selection-state.ts";
import {
  analysisTaskLabel,
  buildAdvancedAnalysisOptions,
  featureSelectionConfigFromDraft,
  analysisTargetLabel,
  estimateSfsFitCost,
  SFS_ESTIMATOR_FIT_BUDGET,
  preprocessingSummaryLabel,
  preprocessingConfigFromDraft,
  resolvedTaskType,
  type AnalysisTaskType,
  type FeatureSelectionDraft,
  type PreprocessingDraft,
  type TrainingControlsDraft,
} from "./analysis-studio-state";
import type { ModelSelection } from "@/types/api";

const STUDIO_MODES = ["simple", "advanced"] as const;

interface AnalysisStudioSettingsProps {
  session: SessionDetails | null;
  accessToken: string | null;
  columns: string[];
  targetColumn: string;
  taskType: AnalysisTaskType;
  featureSelection: FeatureSelectionDraft;
  trainingControls: TrainingControlsDraft;
  preprocessing: PreprocessingDraft;
  preprocessingError?: string;
  isSubmitting: boolean;
  isPlanning: boolean;
  isRunActive?: boolean;
  planningRequest: string;
  planningError: string;
  executionPlan: ExecutionPlanResponse | null;
  onTargetChange: (value: string) => void;
  onTaskTypeChange: (value: AnalysisTaskType) => void;
  onFeatureSelectionChange: (value: Partial<FeatureSelectionDraft>) => void;
  onTrainingControlsChange: (value: Partial<TrainingControlsDraft>) => void;
  onPreprocessingChange: (value: Partial<PreprocessingDraft>) => void;
  onPlanningRequestChange: (value: string) => void;
  onGeneratePlan: () => void;
  onApprovePlan: () => void;
  onStart: () => void;
  onStartStandard: () => void;
  onStartTargetless: (configuration: TargetlessExecutionOptions | TargetlessCompositionOptions) => void;
  onRecommendationApproved: (
    recommendation: FeatureSelectionRecommendation | null,
    optionsKey: string,
    trainingOptions?: AnalysisOptions,
  ) => void;
}

interface ModelCatalogState {
  accessToken: string;
  reload: number;
  items: ModelCatalogEntry[];
  error: boolean;
}

type Workflow = "supervised" | "clustering" | "anomaly_detection" | "dimensionality_reduction" | "composition";

function CatalogStageFields({ model, values, disabled, onChange }: {
  model: ModelCatalogEntry; values: Record<string, string>; disabled: boolean; onChange: (name: string, value: string) => void;
}) {
  return <fieldset className="analysis-studio-fields"><legend>Catalog parameters</legend>
    {model.parameter_schemas.map((parameter) => {
      const value = values[parameter.name] ?? "";
      const label = parameter.name.replaceAll("_", " ");
      if (parameter.allowed_values.length || parameter.value_type === "boolean") {
        const choices = parameter.allowed_values.length ? parameter.allowed_values.map(String) : ["true", "false"];
        return <SelectField key={parameter.name} label={label} value={value} disabled={disabled}
          options={[...(parameter.allow_none ? [{ label: "Automatic", value: "" }] : []), ...choices.map((item) => ({ label: item, value: item }))]}
          onChange={(event) => onChange(parameter.name, event.currentTarget.value)} />;
      }
      return <TextInput key={parameter.name} label={label} type={parameter.value_type === "integer" || parameter.value_type === "number" ? "number" : "text"}
        min={parameter.minimum ?? undefined} max={parameter.maximum ?? undefined} step={parameter.value_type === "integer" ? 1 : "any"}
        value={value} disabled={disabled} onChange={(event) => onChange(parameter.name, event.currentTarget.value)} />;
    })}
  </fieldset>;
}

function TargetlessFeatureSelectionFields({ draft, disabled, onChange }: {
  draft: TargetlessFeatureSelectionDraft;
  disabled: boolean;
  onChange: (value: Partial<TargetlessFeatureSelectionDraft>) => void;
}) {
  const config = targetlessFeatureSelectionConfigFromDraft(draft);
  const invalid = draft.enabled && config === undefined;
  return (
    <fieldset className="analysis-studio-fields">
      <legend>Feature selection (optional)</legend>
      <Toggle
        label="Enable targetless feature selection"
        description="Label-free filtering of the prepared features. Supervised methods are not available for unsupervised tasks."
        checked={draft.enabled}
        disabled={disabled}
        onCheckedChange={(value) => onChange({ enabled: value })}
      />
      {draft.enabled && <>
        <SelectField
          label="Method"
          value={draft.method}
          disabled={disabled}
          options={[
            { label: "Variance filter", value: "variance_filter" },
            { label: "Correlation filter", value: "correlation_filter" },
          ]}
          onChange={(event) => {
            const method = event.currentTarget.value as TargetlessFeatureSelectionMethod;
            onChange({
              method,
              threshold: method === "correlation_filter" ? "0.95" : "0",
            });
          }}
        />
        <TextInput
          label="Threshold"
          hint={draft.method === "correlation_filter"
            ? "Absolute correlation in [0, 1]. Correlated features are ranked by prepared variance, which depends on scaling."
            : "Prepared variance must exceed this value. With scaling on, the threshold is in scaled units, not raw dataset units."}
          type="number"
          min={0}
          max={draft.method === "correlation_filter" ? 1 : undefined}
          step="any"
          value={draft.threshold}
          disabled={disabled}
          onChange={(event) => onChange({ threshold: event.currentTarget.value })}
        />
        <TextInput
          label="Top K (optional)"
          hint="Keep at most this many prepared features (1-300), ranked by variance."
          type="number"
          min={1}
          max={300}
          step={1}
          value={draft.topK}
          disabled={disabled}
          onChange={(event) => onChange({ topK: event.currentTarget.value })}
        />
        <TextInput
          label="Minimum features"
          hint="Selection must retain at least this many prepared features (1-300)."
          type="number"
          min={1}
          max={300}
          step={1}
          value={draft.minFeatures}
          disabled={disabled}
          onChange={(event) => onChange({ minFeatures: event.currentTarget.value })}
        />
        <p className="analysis-studio-note">
          Selection runs once on the prepared matrix, so one-hot categories can be
          dropped independently of their source column. If the selector cannot
          retain enough features, the run continues with the baseline prepared
          features and the fallback is recorded in the result, report, and notebook.
        </p>
        {invalid && <p className="analysis-studio-inline-error" role="alert">
          Enter a valid threshold, an optional top K between 1 and 300, and a
          minimum feature count that does not exceed top K.
        </p>}
      </>}
    </fieldset>
  );
}

function Section({ title, description, icon, children, open = false }: { title: string; description: string; icon: ReactNode; children: ReactNode; open?: boolean }) {
  return (
    <details className="analysis-studio-section" open={open}>
      <summary>
        <span className="analysis-studio-section-icon">{icon}</span>
        <span className="analysis-studio-section-copy"><strong>{title}</strong><small>{description}</small></span>
        <ChevronDown size={15} aria-hidden="true" />
      </summary>
      <div className="analysis-studio-section-body">{children}</div>
    </details>
  );
}

export function AnalysisStudioSettings({
  session,
  accessToken,
  columns,
  targetColumn,
  taskType,
  featureSelection,
  trainingControls,
  preprocessing,
  preprocessingError,
  isSubmitting,
  isPlanning,
  isRunActive = false,
  planningRequest,
  planningError,
  executionPlan,
  onTargetChange,
  onTaskTypeChange,
  onFeatureSelectionChange,
  onTrainingControlsChange,
  onPreprocessingChange,
  onPlanningRequestChange,
  onGeneratePlan,
  onApprovePlan,
  onStart,
  onStartStandard,
  onStartTargetless,
  onRecommendationApproved,
}: AnalysisStudioSettingsProps) {
  const [modelCatalogState, setModelCatalogState] = useState<ModelCatalogState | null>(null);
  const [modelCatalogReload, setModelCatalogReload] = useState(0);
  const [adoptedRecommendation, setAdoptedRecommendation] = useState<{
    sessionId: string;
    recommendation: FeatureSelectionRecommendation;
    trainingOptions: AnalysisOptions;
    contextSummary: string;
    nonce: number;
  } | null>(null);
  const [operation, setOperation] = useState<Workflow>("supervised");
  // PUX-14: Simple is the default — target, task, train. Everything
  // else (workflows, preprocessing, tuning, AI planning) is Advanced.
  const [mode, setMode] = useState<"simple" | "advanced">("simple");
  const effectiveOperation: Workflow = mode === "simple" ? "supervised" : operation;
  const [compositionFeatures, setCompositionFeatures] = useState<Record<string, string[]>>({});
  const [compositionMetricRows, setCompositionMetricRows] = useState("2000");
  const [clusterModelId, setClusterModelId] = useState("");
  const [clusterParameters, setClusterParameters] = useState<Record<string, Record<string, string>>>({});
  const [clusterFeatureSelection, setClusterFeatureSelection] = useState<string[]>([]);
  const [evaluationLabel, setEvaluationLabel] = useState("");
  const [anomalyModelId, setAnomalyModelId] = useState("");
  const [anomalyParameters, setAnomalyParameters] = useState<Record<string, Record<string, string>>>({});
  const [anomalyFeaturesBySession, setAnomalyFeaturesBySession] = useState<Record<string, string[]>>({});
  const [anomalyEvaluationLabel, setAnomalyEvaluationLabel] = useState("");
  const [anomalyValueType, setAnomalyValueType] = useState<AnomalyLabelValueType>("string");
  const [anomalyValue, setAnomalyValue] = useState("");
  const [reductionModelId, setReductionModelId] = useState("");
  const [reductionParameters, setReductionParameters] = useState<Record<string, Record<string, string>>>({});
  const [reductionFeaturesBySession, setReductionFeaturesBySession] = useState<Record<string, string[]>>({});
  const [nmfNonnegativeTransform, setNmfNonnegativeTransform] = useState<"" | "minmax">("");
  const [clusterSelectionDraft, setClusterSelectionDraft] = useState<TargetlessFeatureSelectionDraft>(DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT);
  const [anomalySelectionDraft, setAnomalySelectionDraft] = useState<TargetlessFeatureSelectionDraft>(DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT);
  const [reductionSelectionDraft, setReductionSelectionDraft] = useState<TargetlessFeatureSelectionDraft>(DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT);
  const [compositionSelectionDraft, setCompositionSelectionDraft] = useState<TargetlessFeatureSelectionDraft>(DEFAULT_TARGETLESS_FEATURE_SELECTION_DRAFT);
  const currentModelCatalogState = modelCatalogState?.accessToken === accessToken
    && modelCatalogState.reload === modelCatalogReload
    ? modelCatalogState
    : null;
  const modelCatalog = currentModelCatalogState?.items ?? [];
  const modelCatalogLoading = Boolean(accessToken) && currentModelCatalogState === null;
  const modelCatalogError = currentModelCatalogState?.error ?? false;

  useEffect(() => {
    if (!accessToken) return;
    const controller = new AbortController();
    getModelCatalog(accessToken, controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) {
          setModelCatalogState({ accessToken, reload: modelCatalogReload, items, error: false });
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setModelCatalogState({ accessToken, reload: modelCatalogReload, items: [], error: true });
        }
      });
    return () => controller.abort();
  }, [accessToken, modelCatalogReload]);

  const selectedTask = resolvedTaskType(taskType, session?.task_type);
  const candidates = availableModelOptions(modelCatalog, selectedTask);
  const clusteringModels = modelCatalog.filter((entry) => entry.task_type === "clustering");
  const anomalyModels = modelCatalog.filter((entry) => entry.task_type === "anomaly_detection");
  const reductionModels = modelCatalog.filter((entry) => entry.task_type === "dimensionality_reduction");
  const storedTargetColumn = session?.target_column ?? targetColumn ?? "";
  const eligibleColumns = columns.filter((column) => column !== storedTargetColumn);
  const clusterSelectionConfig = targetlessFeatureSelectionConfigFromDraft(clusterSelectionDraft);
  const anomalySelectionConfig = targetlessFeatureSelectionConfigFromDraft(anomalySelectionDraft);
  const reductionSelectionConfig = targetlessFeatureSelectionConfigFromDraft(reductionSelectionDraft);
  const compositionSelectionConfig = targetlessFeatureSelectionConfigFromDraft(compositionSelectionDraft);
  const reductionFeatures = session
    ? (reductionFeaturesBySession[session.id] ?? eligibleColumns).filter((column) => eligibleColumns.includes(column))
    : [];
  const clusterFeatures = (() => {
    const kept = clusterFeatureSelection.filter((column) => eligibleColumns.includes(column));
    if (!eligibleColumns.length || kept.length === clusterFeatureSelection.length) return kept;
    return kept.length ? kept : eligibleColumns.filter((column) => column !== evaluationLabel);
  })();
  const anomalyFeatures = session
    ? (anomalyFeaturesBySession[session.id] ?? eligibleColumns.filter((column) => column !== anomalyEvaluationLabel))
      .filter((column) => eligibleColumns.includes(column))
    : [];
  const selectedClusterModel = clusteringModels.find((entry) => entry.id === clusterModelId) ?? clusteringModels[0];
  const selectedClusterParameters = selectedClusterModel
    ? clusterParameters[selectedClusterModel.id] ?? Object.fromEntries(
      selectedClusterModel.parameter_schemas.map((parameter) => [
        parameter.name,
        selectedClusterModel.default_parameters[parameter.name] == null
          ? ""
          : String(selectedClusterModel.default_parameters[parameter.name]),
      ]),
    )
    : {};
  const clusterParameterError = selectedClusterModel?.parameter_schemas.some((parameter) => {
    const value = selectedClusterParameters[parameter.name] ?? "";
    if (!value) return !parameter.allow_none;
    if (parameter.value_type === "integer" || parameter.value_type === "number") {
      const parsed = Number(value);
      return !Number.isFinite(parsed)
        || (parameter.value_type === "integer" && !Number.isInteger(parsed))
        || (parameter.minimum != null && parsed < parameter.minimum)
        || (parameter.maximum != null && parsed > parameter.maximum);
    }
    return parameter.allowed_values.length > 0 && !parameter.allowed_values.some((allowed) => String(allowed) === value);
  }) ?? false;
  const selectedAnomalyModel = anomalyModels.find((entry) => entry.id === anomalyModelId) ?? anomalyModels[0];
  const selectedAnomalyParameters = selectedAnomalyModel
    ? anomalyParameters[selectedAnomalyModel.id] ?? Object.fromEntries(
      selectedAnomalyModel.parameter_schemas.map((parameter) => [
        parameter.name,
        selectedAnomalyModel.default_parameters[parameter.name] == null ? "" : String(selectedAnomalyModel.default_parameters[parameter.name]),
      ]),
    )
    : {};
  const anomalyRequest = anomalySelectionConfig === undefined
    ? null
    : buildAnomalyExecutionOptions(
      selectedAnomalyModel ?? null,
      anomalyFeatures,
      anomalyEvaluationLabel,
      { type: anomalyValueType, value: anomalyValue },
      selectedAnomalyParameters,
      anomalySelectionConfig,
    );
  const anomalyModeValue = selectedAnomalyModel?.capability_mode_parameter
    ? selectedAnomalyParameters[selectedAnomalyModel.capability_mode_parameter] ?? "false"
    : "";
  const anomalyModeCapabilities = selectedAnomalyModel?.capability_mode_parameter
    ? selectedAnomalyModel.mode_capabilities?.[anomalyModeValue]
    : undefined;
  const anomalyFittedOperations = anomalyModeCapabilities?.fitted_dataset_outputs ?? selectedAnomalyModel?.fitted_dataset_outputs ?? [];
  const anomalyNewRowOperations = anomalyModeCapabilities?.new_row_operations ?? selectedAnomalyModel?.new_row_operations ?? [];
  const anomalyParameterError = Boolean(selectedAnomalyModel && anomalyFeatures.length && !anomalyRequest);
  const selectedReductionModel = reductionModels.find((entry) => entry.id === reductionModelId) ?? reductionModels[0];
  const selectedReductionParameters = selectedReductionModel
    ? reductionParameters[selectedReductionModel.id] ?? Object.fromEntries(
      selectedReductionModel.parameter_schemas.map((parameter) => [
        parameter.name,
        selectedReductionModel.default_parameters[parameter.name] == null ? "" : String(selectedReductionModel.default_parameters[parameter.name]),
      ]),
    )
    : {};
  const reductionRequest = reductionSelectionConfig === undefined
    ? null
    : buildDimensionalityReductionExecutionOptions(
      selectedReductionModel ?? null,
      reductionFeatures,
      selectedReductionParameters,
      selectedReductionModel?.id === "dimensionality_reduction.nmf" ? nmfNonnegativeTransform : "",
      reductionSelectionConfig,
    );
  const reductionParameterError = Boolean(selectedReductionModel && reductionFeatures.length && !reductionRequest);
  const sharedFeatures = session ? (compositionFeatures[session.id] ?? eligibleColumns).filter((column) => eligibleColumns.includes(column)) : [];
  const compositionRequest = compositionSelectionConfig === undefined
    ? null
    : buildCompositionOptions(session?.id ?? "", sharedFeatures, selectedReductionModel ?? null,
      selectedReductionParameters, selectedClusterModel ?? null, selectedClusterParameters,
      selectedReductionModel?.id === "dimensionality_reduction.nmf" ? nmfNonnegativeTransform : "",
      preprocessingConfigFromDraft(preprocessing), Number(compositionMetricRows),
      compositionSelectionConfig);
  const compositionDRValid = Boolean(buildDimensionalityReductionExecutionOptions(selectedReductionModel ?? null,
    sharedFeatures, selectedReductionParameters, selectedReductionModel?.id === "dimensionality_reduction.nmf" ? nmfNonnegativeTransform : ""));
  const compositionClusterValid = Boolean(buildClusteringExecutionOptions(selectedClusterModel ?? null, sharedFeatures, "", selectedClusterParameters));
  const methodLabel = featureSelection.method.replaceAll("_", " ");
  const sfsFeatureCount = Math.max(0, columns.length - (targetColumn && columns.includes(targetColumn) ? 1 : 0));
  const sfsInnerFolds = Number(trainingControls.cvFolds) || 5;
  const sfsTopK = Number(featureSelection.topK);
  const adoptedNonce = adoptedRecommendation
    && adoptedRecommendation.sessionId === session?.id
    ? adoptedRecommendation.nonce
    : 0;
  const sfsCost = featureSelection.method === "sfs"
    ? estimateSfsFitCost(sfsFeatureCount, sfsTopK, featureSelection.direction, sfsInnerFolds)
    : null;

  function updateAnomalyFeatures(update: string[] | ((current: string[]) => string[])) {
    if (!session) return;
    setAnomalyFeaturesBySession((currentBySession) => {
      const current = currentBySession[session.id] ?? eligibleColumns.filter((column) => column !== anomalyEvaluationLabel);
      const next = typeof update === "function" ? update(current) : update;
      return { ...currentBySession, [session.id]: next.filter((column) => eligibleColumns.includes(column) && column !== anomalyEvaluationLabel) };
    });
  }

  function updateReductionFeatures(update: string[] | ((current: string[]) => string[])) {
    if (!session) return;
    setReductionFeaturesBySession((currentBySession) => {
      const current = currentBySession[session.id] ?? eligibleColumns;
      const next = typeof update === "function" ? update(current) : update;
      return { ...currentBySession, [session.id]: next.filter((column) => eligibleColumns.includes(column)) };
    });
  }

  function updateClusterParameter(name: string, value: string) {
    if (!selectedClusterModel) return;
    setClusterParameters((current) => ({
      ...current,
      [selectedClusterModel.id]: { ...selectedClusterParameters, [name]: value },
    }));
  }

  function updateAnomalyParameter(name: string, value: string) {
    if (!selectedAnomalyModel) return;
    setAnomalyParameters((current) => ({
      ...current,
      [selectedAnomalyModel.id]: { ...selectedAnomalyParameters, [name]: value },
    }));
  }

  function updateReductionParameter(name: string, value: string) {
    if (!selectedReductionModel) return;
    setReductionParameters((current) => ({
      ...current,
      [selectedReductionModel.id]: { ...selectedReductionParameters, [name]: value },
    }));
  }

  function submitClustering() {
    if (!selectedClusterModel || !clusterFeatures.length || clusterParameterError
      || clusterSelectionConfig === undefined) return;
    const request = buildClusteringExecutionOptions(
      selectedClusterModel,
      clusterFeatures,
      evaluationLabel,
      selectedClusterParameters,
      clusterSelectionConfig,
    );
    if (request) onStartTargetless(request);
  }

  function submitAnomalyDetection() {
    if (anomalyRequest) onStartTargetless(anomalyRequest);
  }

  function submitDimensionalityReduction() {
    if (reductionRequest) onStartTargetless(reductionRequest);
  }

  // FE-L3: same radio keyboard model as theme/language (FE-13):
  // roving tabindex, arrows move+select (RTL-aware), Home/End jump.
  const modeOptionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  function onModeKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const next = nextRadioIndex(
      event.key, index, STUDIO_MODES.length, elementDirection(event.currentTarget),
    );
    if (next < 0) return;
    event.preventDefault();
    setMode(STUDIO_MODES[next]);
    modeOptionRefs.current[next]?.focus();
  }

  return (
    <Card className="analysis-studio-settings">
      <div className="analysis-studio-heading">
        <div>
          <span className="section-overline">ANALYSIS STUDIO</span>
          <h2>{mode === "simple" ? "Train a model" : "Configure your analysis (Advanced)"}</h2>
          <p>{mode === "simple"
            ? "Pick what to predict, then train. Standard AutoML is free and needs no AI key; sensible defaults handle the rest."
            : "Choose the workflow and refine data preparation, model selection, and evaluation."}</p>
          <div className="studio-mode-toggle" role="radiogroup" aria-label="Analysis mode">
            {STUDIO_MODES.map((value, index) => (
              <button key={value} type="button" role="radio" aria-checked={mode === value}
                ref={(node) => { modeOptionRefs.current[index] = node; }}
                tabIndex={mode === value ? 0 : -1}
                onClick={() => setMode(value)}
                onKeyDown={(event) => onModeKeyDown(event, index)}>
                {value === "simple" ? "Simple" : "Advanced"}
              </button>
            ))}
          </div>
        </div>
      </div>

      {mode === "advanced" && (
      <SelectField
        label="Workflow"
        hint="Choose the operation explicitly. An empty target never switches to an unsupervised workflow automatically."
        value={operation}
        disabled={!session || isSubmitting}
        options={[{ label: "Supervised learning", value: "supervised" }, { label: "Unsupervised learning · Clustering", value: "clustering" }, { label: "Unsupervised learning · Anomaly Detection", value: "anomaly_detection" }, { label: "Unsupervised learning · Dimensionality Reduction", value: "dimensionality_reduction" }, { label: "Composite · DR + Clustering", value: "composition" }]}
        onChange={(event) => setOperation(event.currentTarget.value as Workflow)}
      />
      )}

      {effectiveOperation === "composition" ? (
        <div className="analysis-studio-clustering">
          <p className="analysis-studio-note">Dataset → Preprocessing → Dimensionality Reduction → Clustering</p>
          <Section title="Shared dataset and preprocessing" description="Both stages use the selected rows and one fitted preprocessing pipeline." icon={<Database size={15} aria-hidden="true" />} open>
            <p className="analysis-studio-note">Dataset: {session?.name ?? "Select a dataset"} · source rows follow the existing server loading limits.</p>
            <Button type="button" variant="outline" disabled={!session || isSubmitting} onClick={() => session && setCompositionFeatures((current) => ({ ...current, [session.id]: [...eligibleColumns] }))}>Select all eligible features</Button>
            <ColumnPicker legend={`Shared features · ${sharedFeatures.length} selected`} columns={columns} selected={sharedFeatures}
              disabled={!session || isSubmitting} isColumnDisabled={(column) => column === storedTargetColumn} labelFor={(column) => column === storedTargetColumn ? `${column} (stored target — excluded)` : column}
              onToggle={(column, checked) => { if (!session) return; setCompositionFeatures((current) => {
                const previous = current[session.id] ?? eligibleColumns;
                return { ...current, [session.id]: checked ? [...previous, column] : previous.filter((item) => item !== column) };
              }); }} />
            <SelectField label="Numeric scaling" value={preprocessing.scaling} disabled={isSubmitting}
              options={[{ label: "Automatic", value: "automatic" }, { label: "Standard", value: "standard" }, { label: "None", value: "none" }]}
              onChange={(event) => onPreprocessingChange({ scaling: event.currentTarget.value as PreprocessingDraft["scaling"] })} />
            <SelectField label="Numeric imputation" value={preprocessing.numericImputation} disabled={isSubmitting}
              options={["automatic", "median", "mean", "most_frequent", "constant"].map((value) => ({ label: value, value }))}
              onChange={(event) => onPreprocessingChange({ numericImputation: event.currentTarget.value as PreprocessingDraft["numericImputation"] })} />
            {preprocessing.numericImputation === "constant" && <TextInput label="Numeric fill value" type="number" step="any" value={preprocessing.numericFillValue} onChange={(event) => onPreprocessingChange({ numericFillValue: event.currentTarget.value })} />}
            <SelectField label="Categorical imputation" value={preprocessing.categoricalImputation} disabled={isSubmitting}
              options={["automatic", "most_frequent", "constant"].map((value) => ({ label: value, value }))}
              onChange={(event) => onPreprocessingChange({ categoricalImputation: event.currentTarget.value as PreprocessingDraft["categoricalImputation"] })} />
            {preprocessing.categoricalImputation === "constant" && <TextInput label="Categorical fill value" value={preprocessing.categoricalFillValue} onChange={(event) => onPreprocessingChange({ categoricalFillValue: event.currentTarget.value })} />}
            <Toggle label="Numeric missing indicators" checked={preprocessing.numericMissingIndicator} onCheckedChange={(value) => onPreprocessingChange({ numericMissingIndicator: value })} disabled={isSubmitting} />
            <Toggle label="Categorical missing indicators" checked={preprocessing.categoricalMissingIndicator} onCheckedChange={(value) => onPreprocessingChange({ categoricalMissingIndicator: value })} disabled={isSubmitting} />
            <SelectField label="Unknown categories" value={preprocessing.categoricalUnknownHandling} disabled={isSubmitting}
              options={["automatic", "infrequent_if_exist", "ignore"].map((value) => ({ label: value, value }))}
              onChange={(event) => onPreprocessingChange({ categoricalUnknownHandling: event.currentTarget.value as PreprocessingDraft["categoricalUnknownHandling"] })} />
            <TextInput label="Rare category threshold" type="number" min={0.0001} max={1} step="any" value={preprocessing.rareThreshold} onChange={(event) => onPreprocessingChange({ rareThreshold: event.currentTarget.value })} />
            <TextInput label="Maximum categories" type="number" min={2} max={500} value={preprocessing.maxCategories} onChange={(event) => onPreprocessingChange({ maxCategories: event.currentTarget.value })} />
            <p className="analysis-studio-note">{preprocessingSummaryLabel(preprocessing)}</p>
            {preprocessingError && <p role="alert" className="analysis-studio-inline-error">{preprocessingError}</p>}
            <TargetlessFeatureSelectionFields
              draft={compositionSelectionDraft}
              disabled={isSubmitting}
              onChange={(value) => setCompositionSelectionDraft((current) => ({ ...current, ...value }))}
            />
            <p className="analysis-studio-note">{targetlessFeatureSelectionSummary(compositionSelectionDraft)} · applied once to the shared prepared features before dimensionality reduction.</p>
          </Section>
          <Section title="1 · Dimensionality Reduction" description="Choose the fitted component projection." icon={<Layers3 size={15} aria-hidden="true" />} open>
            {selectedReductionModel && <><SelectField label="DR algorithm" value={selectedReductionModel.id} disabled={isSubmitting}
              options={reductionModels.map((entry) => ({ label: entry.display_name, value: entry.id }))} onChange={(event) => setReductionModelId(event.currentTarget.value)} />
              <CatalogStageFields model={selectedReductionModel} values={selectedReductionParameters} disabled={isSubmitting} onChange={updateReductionParameter} />
              {selectedReductionModel.id === "dimensionality_reduction.nmf" && <SelectField label="NMF nonnegative preprocessing" value={nmfNonnegativeTransform} disabled={isSubmitting}
                options={[{ label: "Choose explicitly", value: "" }, { label: "MinMax", value: "minmax" }]}
                onChange={(event) => setNmfNonnegativeTransform(event.currentTarget.value as "" | "minmax")} />}
            </>}
            {!reductionModels.length && <p role="status">{modelCatalogLoading ? "Loading catalog…" : "No DR models available."}</p>}
          </Section>
          <Section title="2 · Clustering" description="Clusters are fitted on DR component coordinates." icon={<Gauge size={15} aria-hidden="true" />} open>
            {selectedClusterModel && <><SelectField label="Clustering algorithm" value={selectedClusterModel.id} disabled={isSubmitting}
              options={clusteringModels.map((entry) => ({ label: entry.display_name, value: entry.id }))} onChange={(event) => setClusterModelId(event.currentTarget.value)} />
              <CatalogStageFields model={selectedClusterModel} values={selectedClusterParameters} disabled={isSubmitting} onChange={updateClusterParameter} />
              <TextInput label="Maximum metric sample rows" type="number" min={2} max={2000} step={1} value={compositionMetricRows}
                disabled={isSubmitting} onChange={(event) => setCompositionMetricRows(event.currentTarget.value)} />
            </>}
            {!clusteringModels.length && <p role="status">{modelCatalogLoading ? "Loading catalog…" : "No clustering models available."}</p>}
          </Section>
          {!compositionDRValid && <p role="alert" className="analysis-studio-inline-error">DR: check component count, catalog parameters and explicit NMF preprocessing.</p>}
          {!compositionClusterValid && <p role="alert" className="analysis-studio-inline-error">Clustering: check the selected algorithm and its parameters.</p>}
          {(!Number.isInteger(Number(compositionMetricRows)) || Number(compositionMetricRows) < 2 || Number(compositionMetricRows) > 2000) && <p role="alert">Clustering: metric sample must be between 2 and 2,000 rows.</p>}
          {!compositionRequest && <p className="analysis-studio-note">Complete both stages and shared features before starting.</p>}
          {modelCatalogError && <p role="alert">Model catalog unavailable. <Button type="button" variant="outline" onClick={() => setModelCatalogReload((value) => value + 1)}>Retry</Button></p>}
          <p className="analysis-studio-note">The server validates parameters and cumulative resource estimates before fitting.</p>
          <Button type="button" disabled={!compositionRequest || Boolean(preprocessingError) || isSubmitting || isRunActive || modelCatalogLoading || modelCatalogError}
            onClick={() => compositionRequest && onStartTargetless(compositionRequest)}>Start composite workflow</Button>
        </div>
      ) : effectiveOperation === "clustering" ? (
        <div className="analysis-studio-clustering">
          <Section title="Dataset and features" description="Clustering has no prediction target. Choose the columns used to group the fitted rows." icon={<Database size={15} aria-hidden="true" />} open>
            <p className="analysis-studio-note">Dataset: {session?.name ?? "Select a dataset first"} · {columns.length.toLocaleString(intlLocale(currentLocale()))} available columns. The selected feature order is preserved in the run configuration.</p>
            <div className="analysis-studio-fields">
              <Button type="button" variant="outline" disabled={!columns.length || isSubmitting} onClick={() => setClusterFeatureSelection(eligibleColumns.filter((column) => column !== evaluationLabel))}>Select all eligible features</Button>
              <SelectField label="Optional evaluation label" hint="Used only to calculate external clustering metrics; never enters preprocessing or fitting." value={evaluationLabel} disabled={!session || isSubmitting} options={[{ label: "No evaluation label", value: "" }, ...columns.map((column) => ({ label: column, value: column }))]} onChange={(event) => { const label = event.currentTarget.value; setEvaluationLabel(label); setClusterFeatureSelection((current) => current.filter((column) => column !== label)); }} />
            </div>
            <ColumnPicker legend={`Feature columns · ${clusterFeatures.length} selected`} columns={columns} selected={clusterFeatures}
              disabled={!session || isSubmitting} isColumnDisabled={(column) => column === evaluationLabel || column === storedTargetColumn} labelFor={(column) => column === storedTargetColumn ? `${column} (stored target — excluded)` : column}
              onToggle={(column, checked) => setClusterFeatureSelection(checked ? [...clusterFeatures, column] : clusterFeatures.filter((item) => item !== column))} />
          </Section>

          <Section title="Clustering algorithm" description="Only implemented clustering estimators from the backend catalog are available." icon={<Gauge size={15} aria-hidden="true" />} open>
            {modelCatalogLoading && <p className="analysis-studio-note">Loading supported clustering models…</p>}
            {modelCatalogError && <p className="analysis-studio-note" role="alert">The supported model catalog could not be loaded. <Button type="button" variant="outline" onClick={() => setModelCatalogReload((value) => value + 1)}>Retry</Button></p>}
            {!modelCatalogLoading && !modelCatalogError && selectedClusterModel && <>
              <SelectField label="Algorithm" value={selectedClusterModel.id} disabled={isSubmitting} options={clusteringModels.map((entry) => ({ label: entry.display_name, value: entry.id }))} onChange={(event) => setClusterModelId(event.currentTarget.value)} />
              <p className="analysis-studio-note">{selectedClusterModel.description}</p>
              <p className="analysis-studio-note">{selectedClusterModel.resource_class} resource · compute cost {selectedClusterModel.resource_units} · {selectedClusterModel.max_training_rows == null ? "server row limit" : `up to ${selectedClusterModel.max_training_rows.toLocaleString(intlLocale(currentLocale()))} rows`} · {selectedClusterModel.new_row_operations.includes("predict") ? "new-record cluster assignment supported" : "fitted-dataset results only"}</p>
              <fieldset className="analysis-studio-fields">
                <legend>Supported parameters</legend>
                {selectedClusterModel.parameter_schemas.map((parameter) => {
                  const value = selectedClusterParameters[parameter.name] ?? "";
                  if (parameter.allowed_values.length) return <SelectField key={parameter.name} label={parameter.name.replaceAll("_", " ")} value={value} disabled={isSubmitting} options={parameter.allowed_values.map((item) => ({ label: String(item), value: String(item) }))} onChange={(event) => updateClusterParameter(parameter.name, event.currentTarget.value)} />;
                  return <TextInput key={parameter.name} label={`${parameter.name.replaceAll("_", " ")}${parameter.allow_none ? " (optional)" : ""}`} type={parameter.value_type === "integer" || parameter.value_type === "number" ? "number" : "text"} min={parameter.minimum ?? undefined} max={parameter.maximum ?? undefined} step={parameter.value_type === "integer" ? 1 : "any"} value={value} disabled={isSubmitting} onChange={(event) => updateClusterParameter(parameter.name, event.currentTarget.value)} />;
                })}
              </fieldset>
            </>}
            {!modelCatalogLoading && !modelCatalogError && !clusteringModels.length && <p className="analysis-studio-note">No clustering estimator is currently available in the backend catalog.</p>}
          </Section>
          <TargetlessFeatureSelectionFields
            draft={clusterSelectionDraft}
            disabled={isSubmitting}
            onChange={(value) => setClusterSelectionDraft((current) => ({ ...current, ...value }))}
          />
          <div className="analysis-studio-summary" aria-live="polite"><span>Effective workflow</span><strong>{selectedClusterModel?.display_name ?? "Clustering"} · {clusterFeatures.length} features · no target · {targetlessFeatureSelectionSummary(clusterSelectionDraft)} · {session?.dataset_meta?.loading_metadata && typeof session.dataset_meta.loading_metadata === "object" ? "loaded dataset scope" : "saved dataset"}</strong></div>
          <p className="analysis-studio-note">Preprocessing warnings and effective resource limits are revalidated by the backend before fitting. DBSCAN and Agglomerative results apply to fitted rows only.</p>
          {clusterParameterError && <p className="analysis-studio-inline-error" role="alert">Enter valid values for all required parameters within the ranges shown.</p>}
          <div className="analysis-studio-actions"><Button type="button" disabled={!session || !clusterFeatures.length || !selectedClusterModel || clusterParameterError || clusterSelectionConfig === undefined || isSubmitting || isRunActive || modelCatalogLoading || modelCatalogError} onClick={submitClustering}>{isSubmitting ? "Starting clustering…" : "Start Clustering"}</Button></div>
        </div>
      ) : effectiveOperation === "anomaly_detection" ? (
        <div className="analysis-studio-clustering">
          <Section title="Dataset and features" description="Anomaly Detection fits selected feature columns only; no target column is required." icon={<Database size={15} aria-hidden="true" />} open>
            <p className="analysis-studio-note">Dataset: {session?.name ?? "Select a dataset first"} · {columns.length.toLocaleString(intlLocale(currentLocale()))} available columns. Feature order is preserved; the optional evaluation label is always excluded from fitting.</p>
            <Button type="button" variant="outline" disabled={!columns.length || isSubmitting} onClick={() => updateAnomalyFeatures(eligibleColumns.filter((column) => column !== anomalyEvaluationLabel))}>Select all eligible features</Button>
            <ColumnPicker legend={`Feature columns · ${anomalyFeatures.length} selected`} columns={columns} selected={anomalyFeatures}
              disabled={!session || isSubmitting} isColumnDisabled={(column) => column === anomalyEvaluationLabel || column === storedTargetColumn} labelFor={(column) => column === storedTargetColumn ? `${column} (stored target — excluded)` : column}
              onToggle={(column, checked) => updateAnomalyFeatures((current) => checked ? [...current, column] : current.filter((item) => item !== column))} />
            <p className="analysis-studio-note">Feature eligibility and preprocessing are validated by the backend catalog and canonical targetless configuration. {selectedAnomalyModel?.requires_scaling ? "This estimator requires scaled feature inputs." : "This estimator does not require feature scaling."}</p>
          </Section>

          <Section title="Optional post-fit evaluation" description="Ground-truth labels are compared only after the estimator has fitted and scored the selected feature rows." icon={<SlidersHorizontal size={15} aria-hidden="true" />}>
            <div className="analysis-studio-fields">
              <SelectField label="Evaluation-label column" hint="This column is excluded from preprocessing and fitting." value={anomalyEvaluationLabel} disabled={!session || isSubmitting} options={[{ label: "No evaluation labels", value: "" }, ...columns.map((column) => ({ label: column, value: column }))]} onChange={(event) => { const label = event.currentTarget.value; setAnomalyEvaluationLabel(label); setAnomalyValue(""); updateAnomalyFeatures((current) => current.filter((item) => item !== label)); }} />
              {anomalyEvaluationLabel && <SelectField label="Anomaly value type" value={anomalyValueType} disabled={isSubmitting} options={[{ label: "Text", value: "string" }, { label: "Number", value: "number" }, { label: "Boolean", value: "boolean" }]} onChange={(event) => setAnomalyValueType(event.currentTarget.value as AnomalyLabelValueType)} />}
              {anomalyEvaluationLabel && <TextInput label="Value that means anomalous" value={anomalyValue} disabled={isSubmitting} placeholder={anomalyValueType === "boolean" ? "true or false" : anomalyValueType === "number" ? "For example: 1" : "For example: anomaly"} onChange={(event) => setAnomalyValue(event.currentTarget.value)} />}
            </div>
            <p className="analysis-studio-note">Mapping must be explicit. The chosen value is interpreted as anomalous; every other valid label is treated as normal. These are in-sample post-fit metrics, not independent test-set performance.</p>
          </Section>

          <Section title="Anomaly detection model" description="The authenticated backend catalog supplies supported algorithms, parameters, capabilities, and resource limits." icon={<Gauge size={15} aria-hidden="true" />} open>
            {modelCatalogLoading && <p className="analysis-studio-note">Loading supported anomaly estimators…</p>}
            {modelCatalogError && <p className="analysis-studio-note" role="alert">The supported model catalog could not be loaded. <Button type="button" variant="outline" onClick={() => setModelCatalogReload((value) => value + 1)}>Retry</Button></p>}
            {!modelCatalogLoading && !modelCatalogError && selectedAnomalyModel && <>
              <SelectField label="Algorithm" value={selectedAnomalyModel.id} disabled={isSubmitting} options={anomalyModels.map((entry) => ({ label: entry.display_name, value: entry.id }))} onChange={(event) => setAnomalyModelId(event.currentTarget.value)} />
              <p className="analysis-studio-note">{selectedAnomalyModel.description}</p>
              <p className="analysis-studio-note">{selectedAnomalyModel.requires_scaling ? "Scaling required" : "Scaling not required"} · {selectedAnomalyModel.resource_class} resource ({selectedAnomalyModel.resource_units} units) · {selectedAnomalyModel.max_training_rows == null ? "server row limit" : `up to ${selectedAnomalyModel.max_training_rows.toLocaleString(intlLocale(currentLocale()))} rows`}</p>
              <p className="analysis-studio-note">Raw score methods: {selectedAnomalyModel.raw_score_methods.join(", ") || "catalog does not list one"}. Fitted-row outputs: {anomalyFittedOperations.join(", ") || "none"}. {anomalyNewRowOperations.length ? `New-row operations: ${anomalyNewRowOperations.join(", ")}.` : "New-row scoring is unavailable for this mode."}</p>
              {selectedAnomalyModel.capability_mode_parameter === "novelty" && <div className="analysis-studio-fields"><SelectField label="LOF novelty mode" value={selectedAnomalyParameters.novelty ?? "false"} disabled={isSubmitting} options={[{ label: "Off · fitted-row detection only", value: "false" }, { label: "On · fit for unseen-row scoring", value: "true" }]} onChange={(event) => updateAnomalyParameter("novelty", event.currentTarget.value)} /><p className="analysis-studio-note">With novelty off, LOF can label fitted rows but cannot score new records. With novelty on, fitted-row labels are not produced; only unseen records can be scored.</p></div>}
              {selectedAnomalyModel.id === "anomaly_detection.one_class_svm" && <p className="analysis-studio-note">One-Class SVM `nu` controls the boundary and bounds the training error fraction; it is not the same parameter as contamination.</p>}
              <fieldset className="analysis-studio-fields"><legend>Catalog parameters</legend>
                {selectedAnomalyModel.parameter_schemas.map((parameter) => {
                  if (parameter.name === selectedAnomalyModel.capability_mode_parameter) return null;
                  const value = selectedAnomalyParameters[parameter.name] ?? "";
                  const maximum = parameterMaximum(parameter, selectedAnomalyModel);
                  const unionValue = ["number_or_auto", "number_or_mode", "integer_or_fraction", "integer_fraction_or_auto"].includes(parameter.value_type);
                  if (parameter.allowed_values.length && !unionValue) return <SelectField key={parameter.name} label={parameter.name.replaceAll("_", " ")} value={value} disabled={isSubmitting} options={parameter.allowed_values.map((item) => ({ label: String(item), value: String(item) }))} onChange={(event) => updateAnomalyParameter(parameter.name, event.currentTarget.value)} />;
                  if (parameter.value_type === "boolean") return <SelectField key={parameter.name} label={parameter.name.replaceAll("_", " ")} value={value} disabled={isSubmitting} options={[{ label: "True", value: "true" }, { label: "False", value: "false" }]} onChange={(event) => updateAnomalyParameter(parameter.name, event.currentTarget.value)} />;
                  const numeric = parameter.value_type === "integer" || parameter.value_type === "number" || parameter.value_type === "integer_or_fraction" || parameter.value_type === "integer_fraction_or_auto" || parameter.value_type === "number_or_auto" || parameter.value_type === "number_or_mode";
                  const freeformUnion = ["number_or_auto", "number_or_mode", "integer_fraction_or_auto"].includes(parameter.value_type);
                  return <TextInput key={parameter.name} label={`${parameter.name.replaceAll("_", " ")}${parameter.allow_none ? " (optional)" : ""}${freeformUnion ? " · value, or supported mode" : ""}`} type={numeric && !freeformUnion ? "number" : "text"} min={parameter.minimum ?? undefined} max={maximum} step={parameter.value_type === "integer" ? 1 : "any"} value={value} disabled={isSubmitting} onChange={(event) => updateAnomalyParameter(parameter.name, event.currentTarget.value)} />;
                })}
              </fieldset>
            </>}
            {!modelCatalogLoading && !modelCatalogError && !anomalyModels.length && <p className="analysis-studio-note">No anomaly estimator is currently available in the backend catalog.</p>}
          </Section>
          <TargetlessFeatureSelectionFields
            draft={anomalySelectionDraft}
            disabled={isSubmitting}
            onChange={(value) => setAnomalySelectionDraft((current) => ({ ...current, ...value }))}
          />
          <div className="analysis-studio-summary" aria-live="polite"><span>Execution summary</span><strong>{session?.name ?? "No dataset"} · {selectedAnomalyModel?.display_name ?? "Anomaly Detection"} · {anomalyFeatures.length} features · no target · {targetlessFeatureSelectionSummary(anomalySelectionDraft)}{selectedAnomalyModel?.capability_mode_parameter === "novelty" ? ` · LOF novelty ${selectedAnomalyParameters.novelty ?? "false"}` : ""} · fitted {anomalyFittedOperations.join(", ") || "none"} · new rows {anomalyNewRowOperations.join(", ") || "none"}</strong></div>
          <p className="analysis-studio-note">Higher normalized anomaly scores mean more anomalous. Scores are not probabilities. The worker revalidates estimator parameters, selected features, resource limits, and optional label mapping.</p>
          {anomalyEvaluationLabel && !anomalyValue.trim() && <p className="analysis-studio-inline-error" role="status">Evaluation is disabled until the anomalous label value and its type are supplied.</p>}
          {anomalyParameterError && anomalyFeatures.length > 0 && <p className="analysis-studio-inline-error" role="alert">Enter valid catalog parameters and an explicit anomaly-label mapping, or remove the optional evaluation label.</p>}
          <div className="analysis-studio-actions"><Button type="button" disabled={!session || !anomalyFeatures.length || !selectedAnomalyModel || !anomalyRequest || isSubmitting || isRunActive || modelCatalogLoading || modelCatalogError} onClick={submitAnomalyDetection}>{isSubmitting ? "Starting anomaly detection…" : "Start Anomaly Detection"}</Button></div>
        </div>
      ) : effectiveOperation === "dimensionality_reduction" ? (
        <div className="analysis-studio-clustering">
          <Section title="Dataset and features" description="Dimensionality Reduction uses selected features only and never requires or infers a target." icon={<Database size={15} aria-hidden="true" />} open>
            <p className="analysis-studio-note">Dataset: {session?.name ?? "Select a dataset first"} · {columns.length.toLocaleString(intlLocale(currentLocale()))} available columns. Feature order and source-row order are preserved.</p>
            <Button type="button" variant="outline" disabled={!columns.length || isSubmitting} onClick={() => updateReductionFeatures(eligibleColumns)}>Select all eligible features</Button>
            <ColumnPicker legend={`Feature columns · ${reductionFeatures.length} selected`} columns={columns} selected={reductionFeatures}
              disabled={!session || isSubmitting} isColumnDisabled={(column) => column === storedTargetColumn} labelFor={(column) => column === storedTargetColumn ? `${column} (stored target — excluded)` : column}
              onToggle={(column, checked) => updateReductionFeatures((current) => checked ? [...current, column] : current.filter((item) => item !== column))} />
          </Section>
          <Section title="Dimensionality Reduction estimator" description="Select an implemented estimator and configure only its catalog-supported parameters." icon={<Gauge size={15} aria-hidden="true" />} open>
            {modelCatalogLoading && <p className="analysis-studio-note">Loading supported dimensionality reduction estimators…</p>}
            {modelCatalogError && <p className="analysis-studio-note" role="alert">The supported model catalog could not be loaded. <Button type="button" variant="outline" onClick={() => setModelCatalogReload((value) => value + 1)}>Retry</Button></p>}
            {!modelCatalogLoading && !modelCatalogError && selectedReductionModel && <>
              <SelectField label="Algorithm" value={selectedReductionModel.id} disabled={isSubmitting} options={reductionModels.map((entry) => ({ label: entry.display_name, value: entry.id }))} onChange={(event) => setReductionModelId(event.currentTarget.value)} />
              <p className="analysis-studio-note">{selectedReductionModel.description}</p>
              <p className="analysis-studio-note">{selectedReductionModel.resource_class} resource · {selectedReductionModel.max_training_rows == null ? "server row limit" : `up to ${selectedReductionModel.max_training_rows.toLocaleString(intlLocale(currentLocale()))} rows`} · prepared dimensions and component limits are checked before fitting.</p>
              <p className="analysis-studio-note">Sparse input: {selectedReductionModel.supports_sparse_input ? "supported subject to estimator and parameter restrictions" : "requires a bounded dense conversion"} · explained variance: {selectedReductionModel.dimensionality_reduction?.supports_explained_variance ? "available" : "not applicable"}.</p>
              {selectedReductionModel.id === "dimensionality_reduction.nmf" && <SelectField label="NMF nonnegative preprocessing" hint="MinMax scaling changes numeric feature values and must be explicitly selected for NMF." value={nmfNonnegativeTransform} disabled={isSubmitting} options={[{ label: "Choose explicitly…", value: "" }, { label: "MinMax scaling to nonnegative values", value: "minmax" }]} onChange={(event) => setNmfNonnegativeTransform(event.currentTarget.value as "" | "minmax")} />}
              <fieldset className="analysis-studio-fields"><legend>Catalog parameters</legend>
                {selectedReductionModel.parameter_schemas.map((parameter) => {
                  const value = selectedReductionParameters[parameter.name] ?? "";
                  if (parameter.allowed_values.length) return <SelectField key={parameter.name} label={`${parameter.name.replaceAll("_", " ")}${parameter.allow_none ? " (optional)" : ""}`} value={value} disabled={isSubmitting} options={[...(parameter.allow_none ? [{ label: "Use estimator default", value: "" }] : []), ...parameter.allowed_values.map((item) => ({ label: String(item), value: String(item) }))]} onChange={(event) => updateReductionParameter(parameter.name, event.currentTarget.value)} />;
                  if (parameter.value_type === "boolean") return <SelectField key={parameter.name} label={parameter.name.replaceAll("_", " ")} value={value} disabled={isSubmitting} options={[{ label: "True", value: "true" }, { label: "False", value: "false" }]} onChange={(event) => updateReductionParameter(parameter.name, event.currentTarget.value)} />;
                  return <TextInput key={parameter.name} label={`${parameter.name.replaceAll("_", " ")}${parameter.allow_none ? " (optional)" : ""}`} type={parameter.value_type === "integer" || parameter.value_type === "number" ? "number" : "text"} min={parameter.minimum ?? undefined} max={parameter.maximum ?? undefined} step={parameter.value_type === "integer" ? 1 : "any"} value={value} disabled={isSubmitting} onChange={(event) => updateReductionParameter(parameter.name, event.currentTarget.value)} />;
                })}
              </fieldset>
            </>}
            {!modelCatalogLoading && !modelCatalogError && !reductionModels.length && <p className="analysis-studio-note">No dimensionality reduction estimator is currently available in the backend catalog.</p>}
          </Section>
          <TargetlessFeatureSelectionFields
            draft={reductionSelectionDraft}
            disabled={isSubmitting}
            onChange={(value) => setReductionSelectionDraft((current) => ({ ...current, ...value }))}
          />
          <div className="analysis-studio-summary" aria-live="polite"><span>Execution summary</span><strong>{session?.name ?? "No dataset"} · {selectedReductionModel?.display_name ?? "Dimensionality Reduction"} · {reductionFeatures.length} selected features · no target · {targetlessFeatureSelectionSummary(reductionSelectionDraft)} · fitted-row projection</strong></div>
          <p className="analysis-studio-note">The worker validates prepared dimensions and resource estimates before fitting. This phase computes the projection and run summary; the matrix is not yet retained for download or visualization.</p>
          {reductionParameterError && reductionFeatures.length > 0 && <p className="analysis-studio-inline-error" role="alert">Enter valid catalog parameters, select explicit MinMax preprocessing for NMF, and use a compatible parameter combination.</p>}
          <div className="analysis-studio-actions"><Button type="button" disabled={!session || !reductionFeatures.length || !selectedReductionModel || !reductionRequest || isSubmitting || isRunActive || modelCatalogLoading || modelCatalogError} onClick={submitDimensionalityReduction}>{isSubmitting ? "Starting dimensionality reduction…" : "Start Dimensionality Reduction"}</Button></div>
        </div>
      ) : (
      <>

      <Section title="Target and task" description="Choose the dataset column the models should predict and whether the outcome is a category or a number." icon={<Database size={15} aria-hidden="true" />} open>
        <div className="analysis-studio-fields">
          <SelectField
            label="Target column"
            hint={session ? "Choose a column or leave automatic when the dataset has a clear target." : "Select a dataset first."}
            value={targetColumn}
            disabled={!session || columns.length === 0 || isSubmitting}
            options={[
              { label: "Automatic selection", value: "" },
              ...columns.map((column) => ({ label: column, value: column })),
            ]}
            onChange={(event) => onTargetChange(event.currentTarget.value)}
          />
          <SelectField
            label="Task type"
            hint="Explicit choices are preserved; automatic uses the validated Task 07 workflow."
            value={taskType}
            disabled={!session || isSubmitting}
            options={[
              { label: "Automatic inference", value: "" },
              { label: "Classification", value: "classification" },
              { label: "Regression", value: "regression" },
            ]}
            onChange={(event) => onTaskTypeChange(event.currentTarget.value as AnalysisTaskType)}
          />
        </div>
        <div className="analysis-studio-summary" aria-live="polite">
          <span>Current plan</span>
          <strong>{analysisTargetLabel(targetColumn)} · {analysisTaskLabel(taskType)} · {preprocessingSummaryLabel(preprocessing)}</strong>
        </div>
        <div className="analysis-studio-actions">
          <Button type="button" disabled={!session || isSubmitting || isRunActive} onClick={onStartStandard}>
            Train without an AI key
          </Button>
          <Button type="button" variant="outline" disabled={!session || isSubmitting || isRunActive} onClick={onStart}>
            Start with Agent (needs AI provider)
          </Button>
        </div>
        {mode === "advanced" && (<section className="execution-planning" aria-label="AI-assisted execution planning">
          <div>
            <h3>Plan with AI (optional)</h3>
            <p className="analysis-studio-note">The assigned Pipeline Agent receives your request and dataset column names and types. Planning does not start training.</p>
          </div>
          <div className="field">
            <label className="field-label" htmlFor="execution-planning-request">Describe the analysis or training goal</label>
            <textarea
              id="execution-planning-request"
              className="input execution-planning-input"
              rows={3}
              maxLength={2000}
              value={planningRequest}
              disabled={!session || isPlanning || isSubmitting || isRunActive}
              onChange={(event) => onPlanningRequestChange(event.currentTarget.value)}
              placeholder="For example: predict customer churn and compare a few interpretable classification models."
            />
            <span className="field-hint">Up to 2,000 characters. Review the backend-validated plan before approving it.</span>
          </div>
          <div className="analysis-studio-actions">
            <Button
              type="button"
              variant="outline"
              disabled={!session || !planningRequest.trim() || isPlanning || isSubmitting || isRunActive}
              onClick={onGeneratePlan}
            >
              {isPlanning ? "Generating plan…" : "Generate AI plan"}
            </Button>
          </div>
          {planningError && <p className="execution-planning-error" role="alert">{planningError}</p>}
          {executionPlan && (
            <div className="execution-plan-review" aria-live="polite">
              <div className="execution-plan-suggestion">
                <Badge tone="info">AI suggestion</Badge>
                <p>{executionPlan.summary}</p>
                <small>
                  Suggested target: {executionPlan.suggested_options.target_column ?? "automatic"}
                  {" · "}suggested task: {executionPlan.suggested_options.task_type ?? "automatic"}
                </small>
                {executionPlan.setting_explanations.length > 0 && (
                  <ul className="execution-plan-explanations">
                    {executionPlan.setting_explanations.map((item, index) => (
                      <li key={`${item.setting}-${index}`}>
                        <strong>{item.setting.replaceAll("_", " ")}:</strong> {item.explanation}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
              <div>
                <h4>Backend-validated settings</h4>
                <dl className="execution-plan-settings">
                  <div><dt>Target</dt><dd>{executionPlan.validated_configuration.target_column}</dd></div>
                  <div><dt>Task</dt><dd>{executionPlan.validated_configuration.task_type} ({executionPlan.validated_configuration.task_type_source})</dd></div>
                  <div><dt>Preprocessing</dt><dd>{executionPlan.validated_configuration.preprocessing ? JSON.stringify(executionPlan.validated_configuration.preprocessing) : "Automatic defaults"}</dd></div>
                  <div><dt>Feature selection</dt><dd>{executionPlan.validated_configuration.feature_selection ? JSON.stringify(executionPlan.validated_configuration.feature_selection) : "Disabled"}</dd></div>
                  <div><dt>Candidate models</dt><dd>{executionPlan.validated_configuration.effective_training.model_candidates.join(", ")}</dd></div>
                  <div><dt>Evaluation</dt><dd>{executionPlan.validated_configuration.effective_training.cv_folds} folds · {executionPlan.validated_configuration.effective_training.cv_scoring} · {Math.round(executionPlan.validated_configuration.effective_training.test_size * 100)}% held-out test set</dd></div>
                  <div><dt>Hyperparameter tuning</dt><dd>{executionPlan.validated_configuration.effective_training.tuning_enabled ? `Enabled · ${executionPlan.validated_configuration.effective_training.tuning_trials} trials` : "Disabled"}</dd></div>
                  <div><dt>Report</dt><dd>Standard report</dd></div>
                </dl>
              </div>
              <Button
                type="button"
                disabled={!session || isPlanning || isSubmitting || isRunActive}
                onClick={onApprovePlan}
              >
                Approve plan and start Standard AutoML
              </Button>
            </div>
          )}
        </section>)}
      </Section>

      {mode === "advanced" && (<>
          <Section title="Data preprocessing" description="Adjust missing-value handling and feature preparation when the automatic choices do not fit your data." icon={<Layers3 size={15} aria-hidden="true" />}>
            <div className="analysis-studio-preprocessing-section">
              <div className="analysis-studio-subheading">Missing values</div>
              <div className="analysis-studio-fields">
                <SelectField
                  label="Numeric imputation"
                  hint="Automatic uses the existing median default."
                  value={preprocessing.numericImputation}
                  disabled={!session || isSubmitting}
                  options={[
                    { label: "Automatic", value: "automatic" },
                    { label: "Median", value: "median" },
                    { label: "Mean", value: "mean" },
                    { label: "Most frequent", value: "most_frequent" },
                    { label: "Constant", value: "constant" },
                  ]}
                  onChange={(event) => onPreprocessingChange({ numericImputation: event.currentTarget.value as PreprocessingDraft["numericImputation"] })}
                />
                {preprocessing.numericImputation === "constant" && <TextInput label="Numeric fill value" type="number" step="any" value={preprocessing.numericFillValue} error={preprocessingError && !Number.isFinite(Number(preprocessing.numericFillValue)) ? preprocessingError : undefined} disabled={!session || isSubmitting} onChange={(event) => onPreprocessingChange({ numericFillValue: event.currentTarget.value })} />}
                <SelectField
                  label="Categorical imputation"
                  hint="Automatic uses the existing most-frequent default."
                  value={preprocessing.categoricalImputation}
                  disabled={!session || isSubmitting}
                  options={[{ label: "Automatic", value: "automatic" }, { label: "Most frequent", value: "most_frequent" }, { label: "Constant", value: "constant" }]}
                  onChange={(event) => onPreprocessingChange({ categoricalImputation: event.currentTarget.value as PreprocessingDraft["categoricalImputation"] })}
                />
                {preprocessing.categoricalImputation === "constant" && <TextInput label="Categorical fill value" value={preprocessing.categoricalFillValue} error={preprocessingError && !preprocessing.categoricalFillValue ? preprocessingError : undefined} disabled={!session || isSubmitting} onChange={(event) => onPreprocessingChange({ categoricalFillValue: event.currentTarget.value })} />}
              </div>
              <div className="analysis-studio-fields">
                <Toggle label="Add numeric missing indicators" description="Adds a learned indicator column for numeric missingness." checked={preprocessing.numericMissingIndicator} onCheckedChange={(checked) => onPreprocessingChange({ numericMissingIndicator: checked })} disabled={!session || isSubmitting} />
                <Toggle label="Add categorical missing indicators" description="Adds a learned indicator column before sparse One-Hot encoding." checked={preprocessing.categoricalMissingIndicator} onCheckedChange={(checked) => onPreprocessingChange({ categoricalMissingIndicator: checked })} disabled={!session || isSubmitting} />
              </div>

              <div className="analysis-studio-subheading">Numerical features</div>
              <SelectField
                label="Scaling"
                hint="Automatic uses StandardScaler only for scale-sensitive models; tree models remain unscaled."
                value={preprocessing.scaling}
                disabled={!session || isSubmitting}
                options={[{ label: "Automatic (model-aware)", value: "automatic" }, { label: "StandardScaler", value: "standard" }, { label: "No scaling", value: "none" }]}
                onChange={(event) => onPreprocessingChange({ scaling: event.currentTarget.value as PreprocessingDraft["scaling"] })}
              />

              <div className="analysis-studio-subheading">Categorical features</div>
              <SelectField
                label="Unknown-category handling"
                hint="Encoding remains sparse One-Hot; choose how categories unseen during fitting are handled."
                value={preprocessing.categoricalUnknownHandling}
                disabled={!session || isSubmitting}
                options={[{ label: "Automatic (group infrequent)", value: "automatic" }, { label: "Group infrequent categories", value: "infrequent_if_exist" }, { label: "Ignore unknown categories", value: "ignore" }]}
                onChange={(event) => onPreprocessingChange({ categoricalUnknownHandling: event.currentTarget.value as PreprocessingDraft["categoricalUnknownHandling"] })}
              />
              <div className="analysis-studio-fields">
                <TextInput label="Rare-category threshold" hint="Automatic uses the existing 0.05 threshold." type="number" min={0.0001} max={1} step="any" value={preprocessing.rareThreshold} disabled={!session || isSubmitting} onChange={(event) => onPreprocessingChange({ rareThreshold: event.currentTarget.value })} />
                <TextInput label="Maximum categories" hint="Automatic uses the existing cap of 50." type="number" min={2} max={500} step={1} value={preprocessing.maxCategories} disabled={!session || isSubmitting} onChange={(event) => onPreprocessingChange({ maxCategories: event.currentTarget.value })} />
              </div>

              <div className="analysis-studio-subheading">Additional supported transformations</div>
              <p className="analysis-studio-note">Date parts, constant and duplicate feature removal, and memory-safe sparse output remain automatic. Target encoding is unchanged and is learned only from training labels.</p>
              {preprocessingError && <p className="analysis-studio-inline-error" role="alert">{preprocessingError}</p>}
            </div>
          </Section>

          <Section title="Feature selection" description="Optionally keep useful input columns; selection is fitted only on training folds." icon={<SlidersHorizontal size={15} aria-hidden="true" />}>
            <Toggle
              label="Use feature selection"
              description="The selector is fitted again inside each training fold and never on final held-out test rows."
              checked={featureSelection.enabled}
              onCheckedChange={(checked) => onFeatureSelectionChange({ enabled: checked })}
              disabled={!session || isSubmitting}
            />
            {featureSelection.enabled && (
              <FeatureSelectionDraftFields
                draft={featureSelection}
                selectedTask={selectedTask}
                disabled={!session || isSubmitting}
                onChange={onFeatureSelectionChange}
                includeMethodSelect
                sfsNote={sfsCost ? (
                  <p className={sfsCost.overBudget ? "analysis-studio-inline-error" : "analysis-studio-note"} role={sfsCost.nearBudget ? "alert" : undefined}>
                    Estimated SFS work: {sfsCost.candidateFeatureSets.toLocaleString(intlLocale(currentLocale()))} candidate sets × {sfsCost.innerFolds} inner folds × {sfsCost.selectorRuns} training partitions; up to {sfsCost.maxEstimatorFitsWithRetries.toLocaleString(intlLocale(currentLocale()))} model trainings with one convergence retry. Budget: {SFS_ESTIMATOR_FIT_BUDGET.toLocaleString(intlLocale(currentLocale()))} trainings.
                    {sfsCost.overBudget ? " This exceeds the budget and cannot be submitted." : sfsCost.nearBudget ? " This is close to the fit budget." : ""}
                  </p>
                ) : (
                  <p className="analysis-studio-inline-error" role="alert">Choose a valid feature count and top_k from 1 through the available source features to estimate SFS cost.</p>
                )}
              />
            )}
            {featureSelection.enabled && featureSelection.method === "l1_model" && selectedTask === "" && (
              <p className="analysis-studio-note">The task type is not resolved yet, so the L1 regularization parameter stays on its automatic default (alpha for regression, C for classification). Choose the task type above to tune it.</p>
            )}
            {featureSelection.enabled && featureSelection.method === "chi2" && selectedTask === "regression" && (
              <p className="analysis-studio-inline-error" role="alert">Chi-Square selection supports classification tasks only. Choose another selection method before starting this regression task.</p>
            )}
            {!featureSelection.enabled && (
              <Toggle
                label="Turn off automatic feature selection"
                description="In Simple mode Melyron may automatically apply a selector when the dataset is wide. Turn this on to keep every feature; you can also ask in chat to train without feature selection."
                checked={featureSelection.autoOptOut === true}
                onCheckedChange={(checked) => onFeatureSelectionChange({ autoOptOut: checked })}
                disabled={!session || isSubmitting}
              />
            )}
            <p className="analysis-studio-note">{featureSelection.enabled ? `Configured selector: ${methodLabel}. Training records fold-specific fits and keeps the held-out test set isolated.` : featureSelection.autoOptOut ? "Automatic feature selection is off: no selector will be added, and the run records that you opted out." : "No manual selector is configured. In Simple mode Melyron may still apply an automatic selector and will record the method, reason, and fallback; in Advanced or Standard runs no selector is added unless you configure one above."} <Link href="/workspace/datasets">Review dataset exploration</Link>.</p>
            <FeatureSelectionBenchmarkPanel
              key={`benchmark-${session?.id ?? "no-session"}`}
              sessionId={session?.id ?? null}
              accessToken={accessToken}
              options={buildAdvancedAnalysisOptions({
                targetColumn,
                taskType,
                featureSelection,
                sourceFeatureCount: sfsFeatureCount,
                sfsInnerFolds,
                trainingControls,
                preprocessing,
              })}
              taskType={selectedTask}
              sourceFeatureCount={sfsFeatureCount}
              cvFolds={sfsInnerFolds}
              manualDraft={featureSelection}
              disabled={!session || isSubmitting || Boolean(session?.archived_at)}
              onAdopted={(recommendation, benchmark) => {
                if (!session) return;
                setAdoptedRecommendation({
                  sessionId: session.id,
                  recommendation,
                  trainingOptions: benchmarkTrainingOptions(benchmark),
                  contextSummary: benchmarkTrainingContextSummary(benchmark),
                  nonce: Date.now(),
                });
              }}
            />
            <FeatureSelectionRecommendationPanel
              key={`${session?.id ?? "no-session"}-${adoptedNonce}`}
              sessionId={session?.id ?? null}
              accessToken={accessToken}
              options={buildAdvancedAnalysisOptions({
                targetColumn,
                taskType,
                featureSelection,
                sourceFeatureCount: sfsFeatureCount,
                sfsInnerFolds,
                trainingControls,
                preprocessing,
              })}
              manualConfig={featureSelection.enabled
                ? featureSelectionConfigFromDraft(featureSelection, taskType, sfsFeatureCount, sfsInnerFolds) ?? null
                : null}
              disabled={!session || isSubmitting || Boolean(session?.archived_at)}
              externalRecommendation={adoptedRecommendation
                && adoptedRecommendation.sessionId === session?.id
                ? adoptedRecommendation
                : null}
              onApprovedChange={onRecommendationApproved}
            />
          </Section>

          <Section title="Model selection" description="Choose candidate algorithms to compare, or let Melyron select compatible models automatically." icon={<Gauge size={15} aria-hidden="true" />}>
            <fieldset className="analysis-studio-model-options">
              <legend>Candidate models</legend>
              {modelCatalogLoading && <p className="analysis-studio-note">Loading supported models…</p>}
              {modelCatalogError && (
                <p className="analysis-studio-note" role="alert">
                  Supported model options could not be loaded. <Button type="button" variant="outline" onClick={() => setModelCatalogReload((value) => value + 1)}>Retry</Button>
                </p>
              )}
              {!modelCatalogLoading && !modelCatalogError && candidates.map((candidate) => {
                const model: ModelSelection = candidate.id;
                const checked = trainingControls.modelSelection.includes(candidate.id)
                  || trainingControls.modelSelection.includes(candidate.legacy_name);
                const limits: string[] = [];
                if (candidate.max_training_rows != null) limits.push(`up to ${candidate.max_training_rows.toLocaleString(intlLocale(currentLocale()))} training rows`);
                if (candidate.max_training_iterations != null) limits.push(`up to ${candidate.max_training_iterations.toLocaleString(intlLocale(currentLocale()))} iterations`);
                if (candidate.max_dense_features != null) limits.push(`up to ${candidate.max_dense_features.toLocaleString(intlLocale(currentLocale()))} dense features`);
                return (
                  <CheckboxField
                    key={candidate.id}
                    label={`${candidate.display_name} · ${candidate.resource_class} resource · ${candidate.resource_units} units · ${candidate.supports_probability ? "probability estimates" : "no probability estimates"}${limits.length ? ` · ${limits.join(" · ")}` : ""}`}
                    checked={checked}
                    disabled={!session || isSubmitting}
                    onChange={(event) => {
                      const next = event.currentTarget.checked
                        ? [...trainingControls.modelSelection, model]
                        : trainingControls.modelSelection.filter((value) => value !== candidate.id && value !== candidate.legacy_name);
                      onTrainingControlsChange({ modelSelection: next });
                    }}
                  />
                );
              })}
            </fieldset>
            <p className="analysis-studio-note">{trainingControls.modelSelection.length > 0 ? "Only the checked registered candidates will be compared." : "Automatic selection compares a bounded shortlist of compatible candidates (default up to 5), not every catalog model."} Costly candidates are marked. The backend checks the selected combination against training-size, dense-memory, and cross-validation resource limits before training.</p>
          </Section>

          <Section title="Validation and evaluation" description="Choose how candidate models are compared using training data; the final held-out test set stays separate." icon={<Gauge size={15} aria-hidden="true" />}>
            <div className="analysis-studio-fields">
              <SelectField
                label="Cross-validation folds"
                hint="Automatic chooses a defensible fold count from the training partition."
                value={trainingControls.cvFolds}
                disabled={!session || isSubmitting}
                options={[{ label: "Automatic", value: "" }, ...[2, 3, 4, 5].map((value) => ({ label: `${value} folds`, value: String(value) }))]}
                onChange={(event) => onTrainingControlsChange({ cvFolds: event.currentTarget.value })}
              />
              <SelectField
                label="Selection metric"
                hint="The metric is computed only inside training folds."
                value={trainingControls.cvScoring}
                disabled={!session || isSubmitting}
                options={[
                  { label: "Automatic for task", value: "" },
                  ...(selectedTask === "regression"
                    ? [{ label: "R² (maximize)", value: "R2" }, { label: "RMSE (minimize)", value: "RMSE" }, { label: "MAE (minimize)", value: "MAE" }]
                    : selectedTask === "classification"
                      ? [{ label: "Accuracy (maximize)", value: "Accuracy" }, { label: "F1 weighted (maximize)", value: "F1_Weighted" }, { label: "F1 macro (maximize)", value: "F1_Macro" }, { label: "Balanced accuracy (maximize)", value: "Balanced_Accuracy" }]
                      : [{ label: "Accuracy", value: "Accuracy" }, { label: "F1 weighted", value: "F1_Weighted" }, { label: "F1 macro", value: "F1_Macro" }, { label: "Balanced accuracy", value: "Balanced_Accuracy" }, { label: "R²", value: "R2" }, { label: "RMSE", value: "RMSE" }, { label: "MAE", value: "MAE" }]),
                ]}
                onChange={(event) => onTrainingControlsChange({ cvScoring: event.currentTarget.value as TrainingControlsDraft["cvScoring"] })}
              />
            </div>
            <div className="analysis-studio-fields">
              <SelectField
                label="Holdout split strategy"
                hint="Group keeps each entity on one side; time keeps the holdout strictly in the future. Requires an explicit task type."
                value={trainingControls.splitStrategy ?? ""}
                disabled={!session || isSubmitting}
                options={[
                  { label: "Random / stratified (default)", value: "" },
                  { label: "Group (entity-safe)", value: "group" },
                  { label: "Time (future holdout)", value: "time" },
                ]}
                onChange={(event) => onTrainingControlsChange({ splitStrategy: event.currentTarget.value as TrainingControlsDraft["splitStrategy"], splitColumn: "" })}
              />
              {trainingControls.splitStrategy && (
                <SelectField
                  label={trainingControls.splitStrategy === "group" ? "Group (entity) column" : "Time column"}
                  hint="This column drives the split and is excluded from training features."
                  value={trainingControls.splitColumn ?? ""}
                  disabled={!session || isSubmitting}
                  options={[{ label: "Choose a column", value: "" }, ...columns.filter((column) => column !== targetColumn).map((column) => ({ label: column, value: column }))]}
                  onChange={(event) => onTrainingControlsChange({ splitColumn: event.currentTarget.value })}
                />
              )}
            </div>
            {trainingControls.splitStrategy
              ? <p className="analysis-studio-note">Leakage-safe split: cross-validation follows the same strategy, and SFS is refused with group/time splitting.</p>
              : <p className="analysis-studio-note">If the same entity repeats across rows or the data is time-ordered, a random split can leak and overstate performance — consider group or time splitting.</p>}
            <p className="analysis-studio-note">The independent held-out test set is reserved before candidate comparison and is excluded from cross-validation and parameter search.</p>
          </Section>
          <Section title="Hyperparameter tuning" description="Optuna tunes only the winning candidate after comparison, using training-partition cross-validation; the holdout test set never steers trials." icon={<Gauge size={15} aria-hidden="true" />}>
            <SelectField
              label="Tuning behavior"
              hint="Automatic follows Melyron's existing dataset-size policy."
              value={trainingControls.tuningEnabled === null ? "automatic" : trainingControls.tuningEnabled ? "enabled" : "disabled"}
              disabled={!session || isSubmitting}
              options={[
                { label: "Automatic (recommended)", value: "automatic" },
                { label: "Always tune", value: "enabled" },
                { label: "Do not tune", value: "disabled" },
              ]}
              onChange={(event) => {
                const value = event.currentTarget.value;
                onTrainingControlsChange({ tuningEnabled: value === "automatic" ? null : value === "enabled" });
              }}
            />
            {trainingControls.tuningEnabled === true && <TextInput label="Tuning trials" hint="More trials can improve parameter search but take longer. Limit: 1–10." type="number" min={1} max={10} step={1} value={trainingControls.tuningTrials} disabled={!session || isSubmitting} onChange={(event) => onTrainingControlsChange({ tuningTrials: event.currentTarget.value })} />}
          </Section>
      </>)}
      </>
      )}
    </Card>
  );
}
