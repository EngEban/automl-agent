"use client";

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { ApiError } from "@/lib/api/errors";
import type {
  AnalysisOptions,
  FeatureSelectionConfig,
  FeatureSelectionRecommendation,
} from "@/types/api";
import {
  approveFeatureSelectionRecommendation,
  createFeatureSelectionRecommendation,
  getFeatureSelectionRecommendation,
  rejectFeatureSelectionRecommendation,
} from "./feature-selection-recommendation-api";
import {
  buildRecommendationRequest,
  canApproveRecommendation,
  canRejectRecommendation,
  featureSelectionConfigSummary,
  isRecommendationUsable,
  plannedAttemptsSummary,
  recommendationExpiryLabel,
  recommendationLifecycleLabel,
  recommendationMatchesOptions,
  recommendationOptionsKey,
  shortFingerprint,
} from "./feature-selection-recommendation-state";

interface RecommendationPanelProps {
  sessionId: string | null;
  accessToken: string | null;
  /** Current Advanced training options the recommendation binds to. */
  options: AnalysisOptions;
  /** Valid manual selector draft, when one is configured. */
  manualConfig: FeatureSelectionConfig | null;
  disabled: boolean;
  /**
   * Pending recommendation adopted from a benchmark candidate, with the
   * exact benchmark training context it is bound to. Approval still
   * happens here; training then uses that bound context.
   */
  externalRecommendation?: {
    recommendation: FeatureSelectionRecommendation;
    trainingOptions: AnalysisOptions;
    contextSummary: string;
    nonce: number;
  } | null;
  /** Notify the page when an approval becomes usable (or stops being so). */
  onApprovedChange: (
    recommendation: FeatureSelectionRecommendation | null,
    optionsKey: string,
    trainingOptions?: AnalysisOptions,
  ) => void;
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    const body = error.body as { detail?: unknown } | null;
    const detail = body?.detail;
    if (typeof detail === "string" && detail) return detail;
    if (
      detail
      && typeof detail === "object"
      && typeof (detail as { message?: unknown }).message === "string"
    ) {
      return (detail as { message: string }).message;
    }
    if (error.status === 429) return "Too many recommendation requests. Wait a minute and try again.";
  }
  return "The recommendation request could not be completed. Try again.";
}

/**
 * Advanced recommendation lifecycle inside the existing Feature selection
 * section: request a proposal, review method/settings/reason/policy and the
 * exact fallback plan, then explicitly approve or reject it. An approved
 * recommendation is reserved for the next Advanced training run and only
 * consumed after that training succeeds.
 */
export function FeatureSelectionRecommendationPanel({
  sessionId,
  accessToken,
  options,
  manualConfig,
  disabled,
  externalRecommendation,
  onApprovedChange,
}: RecommendationPanelProps) {
  // Settings remounts this panel (keyed by adoption nonce) when a benchmark
  // candidate is adopted, so the pending recommendation seeds initial state.
  const [recommendation, setRecommendation] =
    useState<FeatureSelectionRecommendation | null>(
      externalRecommendation?.recommendation ?? null,
    );
  const [snapshotKey, setSnapshotKey] = useState(
    externalRecommendation
      ? recommendationOptionsKey(externalRecommendation.trainingOptions)
      : "",
  );
  const [busy, setBusy] = useState(false);
  const [detached, setDetached] = useState(false);
  const [error, setError] = useState("");
  const [boundContext, setBoundContext] = useState<{
    trainingOptions: AnalysisOptions;
    contextSummary: string;
  } | null>(externalRecommendation
    ? {
      trainingOptions: externalRecommendation.trainingOptions,
      contextSummary: externalRecommendation.contextSummary,
    }
    : null);

  // The panel is keyed by sessionId (and adoption nonce) in settings, so
  // local state resets on dataset change; sync the page-level approval
  // with the initial state, which may be an already-approved adopted
  // recommendation.
  useEffect(() => {
    if (recommendation && isRecommendationUsable(recommendation)) {
      onApprovedChange(recommendation, snapshotKey, boundContext?.trainingOptions);
    } else {
      onApprovedChange(null, "");
    }
    // Deliberately session-scoped (see above): depending on the read
    // values would re-notify the parent on every local state change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  // A benchmark-adopted recommendation trains with its bound benchmark
  // context, so later Advanced edits do not stale it; the bound context is
  // disclosed below and detaching remains available.
  const optionsChanged = Boolean(
    !boundContext
    && recommendation && snapshotKey && !recommendationMatchesOptions(snapshotKey, options),
  );
  const usable = isRecommendationUsable(recommendation) && !optionsChanged && !detached;

  function apply(
    next: FeatureSelectionRecommendation,
    key: string,
    bound: { trainingOptions: AnalysisOptions; contextSummary: string } | null = boundContext,
  ) {
    setDetached(false);
    setRecommendation(next);
    setSnapshotKey(key);
    setBoundContext(bound);
    onApprovedChange(
      isRecommendationUsable(next) ? next : null,
      key,
      bound?.trainingOptions,
    );
  }

  async function run(
    action: () => Promise<FeatureSelectionRecommendation>,
    key: string,
    bound: { trainingOptions: AnalysisOptions; contextSummary: string } | null = boundContext,
  ) {
    if (!accessToken || busy) return;
    setBusy(true);
    setError("");
    try {
      apply(await action(), key, bound);
    } catch (caught) {
      setError(errorMessage(caught));
      // A stale/expired approval is settled server-side; refresh its state.
      if (recommendation) {
        try {
          apply(
            await getFeatureSelectionRecommendation(
              accessToken,
              recommendation.recommendation_id,
            ),
            snapshotKey,
            bound,
          );
        } catch {
          // Keep the last known state alongside the error.
        }
      }
    } finally {
      setBusy(false);
    }
  }

  function request(selectionRequest: { mode: "auto" } | { mode: "manual"; config: FeatureSelectionConfig }) {
    if (!sessionId || !accessToken) return;
    const key = recommendationOptionsKey(options);
    void run(
      () => createFeatureSelectionRecommendation(
        accessToken,
        buildRecommendationRequest(sessionId, options, selectionRequest),
      ),
      key,
      null,
    );
  }

  const expiry = recommendation ? recommendationExpiryLabel(recommendation) : null;

  return (
    <div className="analysis-studio-recommendation">
      <p className="analysis-studio-subheading">Advanced recommendation</p>
      <p className="analysis-studio-note">
        Ask Melyron to propose a selector for these exact Advanced settings.
        Nothing runs until you approve the proposal; approval is reserved for
        the training run and only consumed after training succeeds — a failed
        or cancelled run releases it for reuse. Direct manual selection above
        stays available without this lifecycle.
      </p>
      <div className="analysis-studio-recommendation-actions">
        <Button
          type="button"
          variant="outline"
          disabled={disabled || busy || !sessionId || !accessToken}
          onClick={() => request({ mode: "auto" })}
        >
          {busy ? "Working…" : "Get auto recommendation"}
        </Button>
        {manualConfig && (
          <Button
            type="button"
            variant="outline"
            disabled={disabled || busy || !sessionId || !accessToken}
            onClick={() => request({ mode: "manual", config: manualConfig })}
          >
            Propose manual config for approval
          </Button>
        )}
        {recommendation && (
          <Button
            type="button"
            variant="outline"
            disabled={busy || !accessToken}
            onClick={() => {
              if (accessToken) {
                void run(
                  () => getFeatureSelectionRecommendation(
                    accessToken,
                    recommendation.recommendation_id,
                  ),
                  snapshotKey,
                );
              }
            }}
          >
            Refresh status
          </Button>
        )}
      </div>
      {error && <p className="analysis-studio-inline-error" role="alert">{error}</p>}
      {recommendation && (
        <>
          <dl className="execution-plan-settings">
            <div>
              <dt>Status</dt>
              <dd>{recommendationLifecycleLabel(recommendation)}</dd>
            </div>
            <div>
              <dt>Proposed method</dt>
              <dd>{featureSelectionConfigSummary(recommendation.proposed_configuration)}</dd>
            </div>
            <div>
              <dt>Reason</dt>
              <dd>{recommendation.decision_reason}</dd>
            </div>
            <div>
              <dt>Applicability</dt>
              <dd>{recommendation.applicability_reason}</dd>
            </div>
            {recommendation.policy_rule_id && (
              <div>
                <dt>Policy rule</dt>
                <dd>
                  {recommendation.policy_rule_id}
                  {recommendation.policy_version
                    ? ` · policy version ${recommendation.policy_version}`
                    : ""}
                </dd>
              </div>
            )}
            {recommendation.estimated_transformed_width != null && (
              <div>
                <dt>Estimated width</dt>
                <dd>{recommendation.estimated_transformed_width} transformed features</dd>
              </div>
            )}
            <div>
              <dt>Dataset fingerprint</dt>
              <dd>
                {shortFingerprint(recommendation)}
                {` · ${recommendation.dataset_fingerprint.row_count} rows × ${recommendation.dataset_fingerprint.column_count} columns`}
              </dd>
            </div>
            {expiry && (
              <div>
                <dt>Expiry</dt>
                <dd>{expiry}</dd>
              </div>
            )}
            {recommendation.reservation_count > 0 && (
              <div>
                <dt>Reservations</dt>
                <dd>
                  {recommendation.reservation_count}
                  {recommendation.release_reason
                    ? ` · last release: ${recommendation.release_reason.replaceAll("_", " ")}`
                    : ""}
                </dd>
              </div>
            )}
          </dl>
          <p className="analysis-studio-note">
            Approved execution plan — training may use only these attempts, in
            order, and every fallback is recorded:
          </p>
          <div className="analysis-studio-candidate-list">
            {plannedAttemptsSummary(recommendation).map((attempt) => (
              <span key={attempt}>{attempt}</span>
            ))}
          </div>
          {optionsChanged && (
            <p className="analysis-studio-inline-error" role="alert">
              Advanced settings changed since this recommendation was requested.
              Request a new recommendation so the approval matches the training
              context.
            </p>
          )}
          {boundContext && (
            <p className="analysis-studio-note" role="status">
              Adopted from a benchmark candidate. {boundContext.contextSummary}
            </p>
          )}
          <div className="analysis-studio-recommendation-actions">
            {canApproveRecommendation(recommendation) && (
              <Button
                type="button"
                disabled={disabled || busy || optionsChanged || !accessToken}
                onClick={() => {
                  if (accessToken) {
                    void run(
                      () => approveFeatureSelectionRecommendation(
                        accessToken,
                        recommendation.recommendation_id,
                      ),
                      snapshotKey,
                    );
                  }
                }}
              >
                Approve recommendation
              </Button>
            )}
            {canRejectRecommendation(recommendation) && (
              <Button
                type="button"
                variant="outline"
                disabled={disabled || busy || !accessToken}
                onClick={() => {
                  if (accessToken) {
                    void run(
                      () => rejectFeatureSelectionRecommendation(
                        accessToken,
                        recommendation.recommendation_id,
                      ),
                      snapshotKey,
                    );
                  }
                }}
              >
                Reject
              </Button>
            )}
            {usable && (
              <Button
                type="button"
                variant="outline"
                disabled={disabled || busy}
                onClick={() => {
                  setDetached(true);
                  onApprovedChange(null, snapshotKey);
                }}
              >
                Do not use in next run
              </Button>
            )}
          </div>
          {usable && (
            <p className="analysis-studio-note">
              This approval will be reserved when you start the next Advanced
              training run (Start analysis). Standard AutoML does not use
              approved recommendations.
            </p>
          )}
        </>
      )}
    </div>
  );
}
