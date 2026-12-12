"use client";

import Link from "next/link";
import type { ReactNode } from "react";
import { ChevronDown, Database, Gauge, Layers3, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { CheckboxField, SelectField, TextInput, Toggle } from "@/components/ui/form-controls";
import type { ExecutionPlanResponse, SessionDetails } from "@/types/api";
import {
  analysisTaskLabel,
  analysisTargetLabel,
  preprocessingSummaryLabel,
  type AnalysisTaskType,
  type FeatureSelectionDraft,
  type PreprocessingDraft,
  type TrainingControlsDraft,
} from "./analysis-studio-state";
import type { ModelSelection } from "@/types/api";

interface AnalysisStudioSettingsProps {
  session: SessionDetails | null;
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
}

const modelCandidates = {
  classification: ["LogisticRegression", "DecisionTree", "RandomForest", "HistGradientBoosting", "GradientBoosting"],
  regression: ["LinearRegression", "Ridge", "DecisionTree", "RandomForest", "HistGradientBoosting", "GradientBoosting"],
};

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
}: AnalysisStudioSettingsProps) {
  const selectedTask = taskType || (session?.task_type === "classification" || session?.task_type === "regression" ? session.task_type : "");
  const candidates = selectedTask ? modelCandidates[selectedTask] : [...new Set([...modelCandidates.classification, ...modelCandidates.regression])];
  const methodLabel = featureSelection.method.replaceAll("_", " ");

  return (
    <Card className="analysis-studio-settings">
      <div className="analysis-studio-heading">
        <div>
          <span className="section-overline">ANALYSIS STUDIO</span>
          <h2>Configure your analysis</h2>
          <p>Choose the dataset and prediction task. Optional settings below let you refine data preparation, model selection, and evaluation.</p>
        </div>
      </div>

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
            Start Standard AutoML
          </Button>
          <Button type="button" variant="outline" disabled={!session || isSubmitting || isRunActive} onClick={onStart}>
            Start with Agent
          </Button>
        </div>
        <section className="execution-planning" aria-label="AI-assisted execution planning">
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
                  <div><dt>Evaluation</dt><dd>{executionPlan.validated_configuration.effective_training.cv_folds} folds · {executionPlan.validated_configuration.effective_training.cv_scoring} · {Math.round(executionPlan.validated_configuration.effective_training.test_size * 100)}% holdout</dd></div>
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
        </section>
      </Section>

      <>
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
              description="The selector is fitted again inside each training fold and never on final holdout rows."
              checked={featureSelection.enabled}
              onCheckedChange={(checked) => onFeatureSelectionChange({ enabled: checked })}
              disabled={!session || isSubmitting}
            />
            {featureSelection.enabled && (
              <div className="analysis-studio-fields analysis-studio-feature-fields">
                <SelectField
                  label="Selection method"
                  hint="Applied after the backend preprocessing pipeline."
                  value={featureSelection.method}
                  disabled={!session || isSubmitting}
                  options={[
                    { label: "Mutual information", value: "mutual_information" },
                    { label: "ANOVA / F-regression", value: "univariate_test" },
                    { label: "Correlation filter", value: "correlation_filter" },
                    { label: "Variance filter", value: "variance_filter" },
                    { label: "Extra Trees importance", value: "extra_trees" },
                  ]}
                  onChange={(event) => {
                    const method = event.currentTarget.value as FeatureSelectionDraft["method"];
                    onFeatureSelectionChange({ method, ...(method === "variance_filter" ? { threshold: "0" } : method === "correlation_filter" ? { threshold: "0.95" } : {}) });
                  }}
                />
                {(featureSelection.method === "mutual_information" || featureSelection.method === "univariate_test" || featureSelection.method === "extra_trees" || featureSelection.method === "correlation_filter") && (
                  <TextInput label="Maximum retained features" type="number" min={1} max={300} step={1} value={featureSelection.topK} disabled={!session || isSubmitting} onChange={(event) => onFeatureSelectionChange({ topK: event.currentTarget.value })} />
                )}
                <TextInput label="Minimum retained features" type="number" min={1} max={300} step={1} value={featureSelection.minimum} disabled={!session || isSubmitting} onChange={(event) => onFeatureSelectionChange({ minimum: event.currentTarget.value })} />
                {(featureSelection.method === "variance_filter" || featureSelection.method === "correlation_filter") && (
                  <TextInput label={featureSelection.method === "variance_filter" ? "Variance threshold" : "Absolute correlation threshold"} type="number" min={0} max={featureSelection.method === "variance_filter" ? 1000000000000 : 1} step="any" value={featureSelection.threshold} disabled={!session || isSubmitting} onChange={(event) => onFeatureSelectionChange({ threshold: event.currentTarget.value })} />
                )}
                {featureSelection.method === "extra_trees" && <TextInput label="Extra Trees count" type="number" min={10} max={200} step={1} value={featureSelection.trees} disabled={!session || isSubmitting} onChange={(event) => onFeatureSelectionChange({ trees: event.currentTarget.value })} />}
              </div>
            )}
            <p className="analysis-studio-note">{featureSelection.enabled ? `Configured selector: ${methodLabel}. Training records fold-specific fits and keeps the holdout isolated.` : "No selector will be added to the training pipeline."} <Link href="/workspace/datasets">Review dataset exploration</Link>.</p>
          </Section>

          <Section title="Model selection" description="Choose candidate algorithms to compare, or let Melyron select compatible models automatically." icon={<Gauge size={15} aria-hidden="true" />}>
            <fieldset className="analysis-studio-model-options">
              <legend>Candidate models (up to five)</legend>
              {candidates.map((candidate) => {
                const model = candidate as ModelSelection;
                return (
                  <CheckboxField
                    key={candidate}
                    label={candidate}
                    checked={trainingControls.modelSelection.includes(model)}
                    disabled={!session || isSubmitting}
                    onChange={(event) => {
                      const next = event.currentTarget.checked
                        ? [...trainingControls.modelSelection, model]
                        : trainingControls.modelSelection.filter((value) => value !== model);
                      onTrainingControlsChange({ modelSelection: next });
                    }}
                  />
                );
              })}
            </fieldset>
            <p className="analysis-studio-note">{trainingControls.modelSelection.length > 0 ? "Only the checked registered candidates will be compared." : "Automatic selection compares the backend's compatible candidates within its safety limits."} Explicit task selection is recommended when choosing a task-specific model.</p>
          </Section>

          <Section title="Validation and evaluation" description="Choose how candidate models are compared using training data; the final holdout stays separate." icon={<Gauge size={15} aria-hidden="true" />}>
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
                      ? [{ label: "Accuracy (maximize)", value: "Accuracy" }, { label: "F1 weighted (maximize)", value: "F1_Weighted" }, { label: "F1 macro (maximize)", value: "F1_Macro" }]
                      : [{ label: "Accuracy", value: "Accuracy" }, { label: "F1 weighted", value: "F1_Weighted" }, { label: "F1 macro", value: "F1_Macro" }, { label: "R²", value: "R2" }, { label: "RMSE", value: "RMSE" }, { label: "MAE", value: "MAE" }]),
                ]}
                onChange={(event) => onTrainingControlsChange({ cvScoring: event.currentTarget.value as TrainingControlsDraft["cvScoring"] })}
              />
            </div>
            <p className="analysis-studio-note">The independent holdout is reserved before candidate comparison and is excluded from cross-validation and parameter search.</p>
          </Section>
          <Section title="Hyperparameter tuning" description="Search a bounded set of model settings when default parameters may not perform well." icon={<Gauge size={15} aria-hidden="true" />}>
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
      </>
    </Card>
  );
}
