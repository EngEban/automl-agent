"use client";

import type { ReactNode } from "react";
import { SelectField, TextInput } from "@/components/ui/form-controls";
import type {
  AnalysisTaskType,
  FeatureSelectionDraft,
} from "./analysis-studio-state";

interface FeatureSelectionDraftFieldsProps {
  draft: FeatureSelectionDraft;
  selectedTask: AnalysisTaskType;
  disabled: boolean;
  onChange: (value: Partial<FeatureSelectionDraft>) => void;
  /** Manual Advanced selection shows the method picker; benchmark
   * candidates fix the method with their checkbox instead. */
  includeMethodSelect?: boolean;
  /** Caller-specific SFS budget note (training vs benchmark accounting). */
  sfsNote?: ReactNode;
}

/** Per-method settings shared by manual selection and benchmark candidates. */
export function FeatureSelectionDraftFields({
  draft,
  selectedTask,
  disabled,
  onChange,
  includeMethodSelect = false,
  sfsNote,
}: FeatureSelectionDraftFieldsProps) {
  return (
    <div className="analysis-studio-fields analysis-studio-feature-fields">
      {includeMethodSelect && (
        <SelectField
          label="Selection method"
          hint={draft.method === "sfs"
            ? "SFS evaluates source columns with fold-local preprocessing inside every inner CV split."
            : "Applied after the backend preprocessing pipeline."}
          value={draft.method}
          disabled={disabled}
          options={[
            { label: "Mutual information", value: "mutual_information" },
            { label: "ANOVA / F-regression", value: "univariate_test" },
            { label: "Chi-Square (classification only)", value: "chi2", disabled: selectedTask === "regression" },
            { label: "Correlation filter", value: "correlation_filter" },
            { label: "Variance filter", value: "variance_filter" },
            { label: "Extra Trees importance", value: "extra_trees" },
            { label: "L1 model coefficients", value: "l1_model" },
            { label: "Recursive Feature Elimination (RFE)", value: "rfe" },
            { label: "Sequential Feature Selection (SFS)", value: "sfs" },
          ]}
          onChange={(event) => {
            const method = event.currentTarget.value as FeatureSelectionDraft["method"];
            onChange({ method, ...(method === "variance_filter" ? { threshold: "0" } : method === "correlation_filter" ? { threshold: "0.95" } : {}) });
          }}
        />
      )}
      {(draft.method === "mutual_information" || draft.method === "univariate_test" || draft.method === "chi2" || draft.method === "extra_trees" || draft.method === "l1_model" || draft.method === "rfe" || draft.method === "correlation_filter" || draft.method === "sfs") && (
        <TextInput label={draft.method === "sfs" ? "Number of selected features (top_k)" : "Maximum retained features"} type="number" min={1} max={300} step={1} value={draft.topK} disabled={disabled} onChange={(event) => onChange({ topK: event.currentTarget.value })} />
      )}
      {draft.method !== "sfs" && <TextInput label="Minimum retained features" type="number" min={1} max={300} step={1} value={draft.minimum} disabled={disabled} onChange={(event) => onChange({ minimum: event.currentTarget.value })} />}
      {draft.method === "sfs" && (
        <SelectField
          label="Selection direction"
          hint={draft.direction === "forward"
            ? "Forward starts with no features and adds the best candidate at each step."
            : "Backward starts with all source features and removes the least harmful candidate at each step."}
          value={draft.direction}
          disabled={disabled}
          options={[{ label: "Forward selection", value: "forward" }, { label: "Backward selection", value: "backward" }]}
          onChange={(event) => onChange({ direction: event.currentTarget.value as FeatureSelectionDraft["direction"] })}
        />
      )}
      {(draft.method === "variance_filter" || draft.method === "correlation_filter") && (
        <TextInput label={draft.method === "variance_filter" ? "Variance threshold" : "Absolute correlation threshold"} type="number" min={0} max={draft.method === "variance_filter" ? 1000000000000 : 1} step="any" value={draft.threshold} disabled={disabled} onChange={(event) => onChange({ threshold: event.currentTarget.value })} />
      )}
      {draft.method === "extra_trees" && <TextInput label="Extra Trees count" type="number" min={10} max={200} step={1} value={draft.trees} disabled={disabled} onChange={(event) => onChange({ trees: event.currentTarget.value })} />}
      {draft.method === "l1_model" && selectedTask === "regression" && (
        <TextInput label="Lasso alpha (regularization)" hint="Higher values shrink more coefficients to zero. Blank uses the automatic default of 0.01." type="number" min={0.000001} max={1000} step="any" value={draft.alpha} disabled={disabled} onChange={(event) => onChange({ alpha: event.currentTarget.value })} />
      )}
      {draft.method === "l1_model" && selectedTask === "classification" && (
        <TextInput label="Logistic C (inverse regularization)" hint="Lower values shrink more coefficients to zero. Blank uses the automatic default of 1." type="number" min={0.000001} max={1000} step="any" value={draft.cValue} disabled={disabled} onChange={(event) => onChange({ cValue: event.currentTarget.value })} />
      )}
      {draft.method === "l1_model" && (
        <TextInput label="Maximum L1 iterations" hint="Blank uses 1000 for classification and 5000 for regression." type="number" min={100} max={20000} step={1} value={draft.maxIter} disabled={disabled} onChange={(event) => onChange({ maxIter: event.currentTarget.value })} />
      )}
      {draft.method === "rfe" && (
        <TextInput label="RFE elimination step" hint="Features removed per elimination cycle: a whole number from 1 to 100, or a fraction below 1 (0.1 removes 10% per cycle). Blank uses the automatic default of 0.1." type="number" min={0.01} max={100} step="any" value={draft.step} disabled={disabled} onChange={(event) => onChange({ step: event.currentTarget.value })} />
      )}
      {draft.method === "sfs" && sfsNote}
    </div>
  );
}
