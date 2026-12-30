"use client";
import { desktopAwareSessionMessage } from "@/lib/runtime";
import { currentLocale, intlLocale } from "@/features/i18n/locale";

import { MelyronRobotVideo } from "@/components/shared/melyron-robot-video";
import dynamic from "next/dynamic";
import { isRecord, UUID_PATTERN, dateLabel as sharedDateLabel } from "../../lib/shared.ts";

import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  Bot,
  CheckCircle2,
  Database,
  Plus,
  RotateCw,
  Send,
  Sparkles,
} from "lucide-react";
import { AppShell } from "@/components/layout/app-shell";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { Badge, Card } from "@/components/ui/surfaces";
import { useAuth } from "@/features/auth/auth-provider";
import styles from "./agent-workspace-page.module.css";
const UploadDatasetDialog = dynamic(() => import("@/features/dashboard/upload-dataset-dialog").then((m) => m.UploadDatasetDialog));
const DatasetImportDialog = dynamic(() => import("@/features/datasets/dataset-import-dialog").then((m) => m.DatasetImportDialog));
import {
  getAgentRun,
  getAgentSession,
  listAgentMessages,
  replyToRunInput,
  listAgentSessions,
  requestStandardExecutionPlan,
  sendAgentMessage,
  startStandardRun,
  startTargetlessRun,
} from "@/features/agent-workspace/agent-api";
import { AgentMessageList } from "@/features/agent-workspace/agent-message-list";
import {
  hasOlderAgentMessages,
  mergeAgentMessages,
} from "@/features/agent-workspace/agent-message-state";
import { AnalysisStudioSettings } from "@/features/agent-workspace/analysis-studio-settings";
import {
  approveAIExecutionPlan,
  executionPlanErrorMessage,
  requestAIExecutionPlan,
} from "@/features/agent-workspace/execution-planning-workflow";
import {
  standardRunErrorMessage,
  submitStandardAutoML,
} from "@/features/agent-workspace/standard-run-workflow";
import {
  analysisModeForOptions,
  buildAdvancedAnalysisOptions,
  buildSimpleAnalysisPrompt,
  featureSelectionMethodForTask,
  resolvedTaskType,
  validatePreprocessingDraft,
  validateFeatureSelectionDraft,
  validateTrainingControlsDraft,
  type AnalysisTaskType,
  type FeatureSelectionDraft,
  type PreprocessingDraft,
  type TrainingControlsDraft,
} from "@/features/agent-workspace/analysis-studio-state";
import { RunMonitorPanel } from "@/features/agent-workspace/run-monitor-panel";
import {
  optionsWithApprovedRecommendation,
  recommendationMatchesOptions,
} from "@/features/agent-workspace/feature-selection-recommendation-state";
import { useRunMonitor } from "@/features/agent-workspace/use-run-monitor";
import {
  clearWorkspaceState,
  getWorkspaceSessionStorage,
  initialWorkspaceSessionId,
  readWorkspaceState,
  saveWorkspaceState,
  shouldRestoreWorkspaceState,
} from "@/features/agent-workspace/workspace-state";
import type { WorkspaceStateSnapshot } from "@/features/agent-workspace/workspace-state";
import { GENERATE_REPORT_PROMPT } from "@/features/reports/report-state";
import { DatasetPicker } from "@/features/datasets/dataset-picker";
import { listProviderAssignments } from "@/features/settings/ai-providers/api";
import type { ProviderAssignment } from "@/features/settings/ai-providers/types";
import { ApiError, ApiNetworkError, ApiTimeoutError, isApiCancelled } from "@/lib/api/client";
import { messageHistoryFailure } from "@/lib/api/cancellation-state";
import type {
  AgentMessageRead,
  AnalysisOptions,
  ExecutionPlanResponse,
  ModelSelection,
  SessionDetails,
  SessionListItem,
  TargetlessExecutionOptions,
  TargetlessCompositionOptions,
} from "@/types/api";

type LoadState = "loading" | "ready" | "error";
const SESSION_PAGE_SIZE = 50;
const DEFAULT_PREPROCESSING: PreprocessingDraft = {
  numericImputation: "automatic",
  numericFillValue: "0",
  numericMissingIndicator: false,
  categoricalImputation: "automatic",
  categoricalFillValue: "__MISSING__",
  categoricalMissingIndicator: false,
  scaling: "automatic",
  categoricalUnknownHandling: "automatic",
  rareThreshold: "",
  maxCategories: "",
};

const IMAGE_SUGGESTED_PROMPTS = [
  "Inspect this image dataset and summarize class balance and quality.",
  "Recommend an image classification training configuration.",
  "Prepare an image training plan for my approval.",
  "Compare the completed image runs for this dataset.",
  "اشرح نتائج نموذج الصور وأضعف الفئات.",
];
const SUGGESTED_PROMPTS = [
  "Analyze my dataset and summarize its main characteristics.",
  "Identify a suitable target column for a prediction task.",
  "Check the dataset quality and highlight missing values.",
  "Prepare an ML training plan for this dataset.",
  "Explain the dataset's main characteristics in plain language.",
];


function safeErrorMessage(error: unknown, area: "sessions" | "messages" | "chat" | "standard" | "planning" | "run"): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiTimeoutError) {
    return area === "chat" || area === "standard"
      ? "We could not confirm whether the run was accepted. Check run activity before trying again."
      : "The request took too long. Check your connection and try again.";
  }
  if (error instanceof ApiError) {
    if (error.status === 404) return area === "run"
      ? "This run is no longer available. Refresh the conversation to review saved messages."
      : "This dataset session is unavailable. Choose another session or import a dataset.";
    if (error.status === 422) {
      if (area === "chat") return "The message or selected analysis options were not accepted. Review them and try again.";
      if (area === "planning" && isRecord(error.body)) {
        return executionPlanErrorMessage(error.body.detail)
          ?? "The AI proposal was not accepted. Revise the request and try again.";
      }
      if (area === "standard" && isRecord(error.body)) {
        return standardRunErrorMessage(error.body.detail)
          ?? "The execution settings were not accepted. Review them and try again.";
      }
      return "The request was not accepted. Please try again.";
    }
    if (area === "standard" && isRecord(error.body)) {
      const detail = standardRunErrorMessage(error.body.detail);
      if (detail) return detail;
    }
    if (area === "planning" && isRecord(error.body)) {
      const detail = executionPlanErrorMessage(error.body.detail);
      if (detail) return detail;
    }
    if (error.status >= 500) return "The service is temporarily unavailable. Please try again shortly.";
  }
  if (error instanceof ApiNetworkError) return error.message;
  if (area === "messages") return "Conversation history could not be loaded.";
  if (area === "run") return "Run status could not be refreshed.";
  if (area === "chat") return "Your request could not be sent. Please try again.";
  if (area === "standard") return "The Standard AutoML request could not be completed. Please try again.";
  if (area === "planning") return "An AI execution plan could not be generated. Manual Standard AutoML is still available.";
  return "Your dataset sessions could not be loaded. Please try again.";
}

function metadataColumns(session: SessionDetails | null): string[] {
  const value = session?.dataset_meta.columns;
  if (!Array.isArray(value)) return [];
  return value.flatMap((column) => {
    if (typeof column === "string") return [column];
    if (isRecord(column) && typeof column.name === "string") return [column.name];
    return [];
  });
}

function metadataNumber(session: SessionDetails, key: string): string {
  const value = session.dataset_meta[key];
  return typeof value === "number" && Number.isFinite(value) ? value.toLocaleString(intlLocale(currentLocale())) : "—";
}

function dateLabel(value: string): string {
  return sharedDateLabel(value, "Date unavailable");
}

function conflictRunId(error: unknown): string | null {
  if (!(error instanceof ApiError) || error.status !== 409 || !isRecord(error.body)) return null;
  const detail = error.body.detail;
  return isRecord(detail) && typeof detail.run_id === "string" ? detail.run_id : null;
}

function optimisticUserMessage(content: string): AgentMessageRead {
  return {
    id: `pending-${globalThis.crypto.randomUUID()}`,
    role: "user",
    content,
    created_at: new Date().toISOString(),
  };
}

function AgentWorkspacePageContent() {
  const { accessToken, user, logout } = useAuth();
  const router = useRouter();
  const [sessions, setSessions] = useState<SessionListItem[]>([]);
  const [sessionsState, setSessionsState] = useState<LoadState>("loading");
  const [sessionsReload, setSessionsReload] = useState(0);
  const [sessionsError, setSessionsError] = useState("");
  const [sessionsMoreError, setSessionsMoreError] = useState("");
  const [sessionsOffset, setSessionsOffset] = useState(0);
  const [sessionsHasMore, setSessionsHasMore] = useState(false);
  const [sessionsLoadingMore, setSessionsLoadingMore] = useState(false);
  const [selectedSessionId, setSelectedSessionId] = useState("");
  const [session, setSession] = useState<SessionDetails | null>(null);
  const [sessionLoading, setSessionLoading] = useState(false);
  const [sessionError, setSessionError] = useState("");
  const [messages, setMessages] = useState<AgentMessageRead[]>([]);
  const [messagesState, setMessagesState] = useState<LoadState>("ready");
  const [messagesError, setMessagesError] = useState("");
  const [messagesHasOlder, setMessagesHasOlder] = useState(false);
  const [messagesLoadingOlder, setMessagesLoadingOlder] = useState(false);
  const [targetColumn, setTargetColumn] = useState("");
  const [taskType, setTaskType] = useState<AnalysisTaskType>("");
  const [featureSelectionEnabled, setFeatureSelectionEnabled] = useState(false);
  const [featureSelectionAutoOptOut, setFeatureSelectionAutoOptOut] = useState(false);
  const [featureSelectionMethod, setFeatureSelectionMethod] = useState<FeatureSelectionDraft["method"]>("mutual_information");
  const [featureSelectionTopK, setFeatureSelectionTopK] = useState("20");
  const [featureSelectionMinimum, setFeatureSelectionMinimum] = useState("1");
  const [featureSelectionThreshold, setFeatureSelectionThreshold] = useState("0.95");
  const [featureSelectionTrees, setFeatureSelectionTrees] = useState("50");
  const [featureSelectionAlpha, setFeatureSelectionAlpha] = useState("");
  const [featureSelectionCValue, setFeatureSelectionCValue] = useState("");
  const [featureSelectionMaxIter, setFeatureSelectionMaxIter] = useState("");
  const [featureSelectionStep, setFeatureSelectionStep] = useState("");
  const [featureSelectionDirection, setFeatureSelectionDirection] = useState<FeatureSelectionDraft["direction"]>("forward");
  const [approvedRecommendation, setApprovedRecommendation] = useState<{
    id: string;
    sessionId: string;
    optionsKey: string;
    /** Benchmark-adopted approvals train with the bound benchmark context. */
    trainingOptions?: AnalysisOptions;
  } | null>(null);
  const [modelSelection, setModelSelection] = useState<ModelSelection[]>([]);
  const [cvFolds, setCvFolds] = useState("");
  const [cvScoring, setCvScoring] = useState<TrainingControlsDraft["cvScoring"]>("");
  const [tuningEnabled, setTuningEnabled] = useState<boolean | null>(null);
  const [tuningTrials, setTuningTrials] = useState("10");
  const [preprocessing, setPreprocessing] = useState<PreprocessingDraft>(DEFAULT_PREPROCESSING);
  const [planningRequest, setPlanningRequest] = useState("");
  const [planningError, setPlanningError] = useState("");
  const [executionPlan, setExecutionPlan] = useState<ExecutionPlanResponse | null>(null);
  const [draft, setDraft] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isPlanning, setIsPlanning] = useState(false);
  const [requestError, setRequestError] = useState("");
  const [preprocessingError, setPreprocessingError] = useState("");
  const [requestNotice, setRequestNotice] = useState("");
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [workspaceStateReady, setWorkspaceStateReady] = useState(false);
  const [workspaceStateOwner, setWorkspaceStateOwner] = useState("");
  const [workspacePersistenceError, setWorkspacePersistenceError] = useState("");
  const [pipelineAssignment, setPipelineAssignment] = useState<ProviderAssignment | null>(null);
  const [pipelineAssignmentState, setPipelineAssignmentState] = useState<LoadState>("loading");
  const messageEndRef = useRef<HTMLDivElement>(null);
  const selectedSessionRef = useRef("");
  const workspaceOwnerRef = useRef("");
  const selectionRevision = useRef(0);
  const sendLock = useRef(false);
  const refreshedRunState = useRef("");
  const sessionsPageLock = useRef(false);
  const sessionsPageControllerRef = useRef<AbortController | null>(null);
  const runMonitor = useRunMonitor({
    token: accessToken,
    ownerId: user?.id,
    sessionId: session?.id,
    onUnauthorized: logout,
  });
  const startRun = runMonitor.startRun;

  useEffect(() => {
    const controller = new AbortController();
    if (!accessToken) return () => controller.abort();
    listProviderAssignments(accessToken, controller.signal)
      .then((assignments) => {
        setPipelineAssignment(assignments.find((item) => item.agent_role === "pipeline_agent") ?? null);
        setPipelineAssignmentState("ready");
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted || isApiCancelled(error)) return;
        setPipelineAssignment(null);
        setPipelineAssignmentState("error");
        if (error instanceof ApiError && (error.status === 401)) logout();
      });
    return () => controller.abort();
  }, [accessToken, logout]);

  const refreshMessages = useCallback(async (sessionId: string) => {
    if (!accessToken) return;
    try {
      const result = await listAgentMessages(accessToken, sessionId);
      if (selectedSessionRef.current === sessionId) {
        setMessages((current) => mergeAgentMessages(current, result));
        setMessagesHasOlder((current) => current || hasOlderAgentMessages(result));
        setMessagesState("ready");
        setMessagesError("");
      }
    } catch (error) {
      if (isApiCancelled(error)) {
        if (selectedSessionRef.current === sessionId) {
          setMessagesState("ready");
          setMessagesError("");
        }
        return;
      }
      if (error instanceof ApiError && (error.status === 401)) logout();
      if (selectedSessionRef.current === sessionId) {
        setMessagesState("error");
        setMessagesError(safeErrorMessage(error, "messages"));
      }
    }
  }, [accessToken, logout]);

  const loadOlderMessages = useCallback(async () => {
    if (!accessToken || !session || messagesLoadingOlder) return;
    const oldest = messages[0];
    if (!oldest) return;
    setMessagesLoadingOlder(true);
    try {
      const older = await listAgentMessages(accessToken, session.id, oldest.id);
      if (selectedSessionRef.current !== session.id) return;
      setMessages((current) => mergeAgentMessages(current, older));
      setMessagesHasOlder(hasOlderAgentMessages(older));
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) logout();
      setMessagesError(safeErrorMessage(error, "messages"));
    } finally {
      setMessagesLoadingOlder(false);
    }
  }, [accessToken, logout, messages, messagesLoadingOlder, session]);

  const selectSession = useCallback(async (
    sessionId: string,
    knownSession?: SessionDetails,
    restoreState?: WorkspaceStateSnapshot,
  ) => {
    const id = sessionId.trim();
    const revision = ++selectionRevision.current;
    selectedSessionRef.current = id;
    setSelectedSessionId(id);
    setSession(null);
    setMessages([]);
    setMessagesHasOlder(false);
    setSessionError("");
    setMessagesError("");
    setRequestError("");
    setRequestNotice("");
    setDraft("");
    setTargetColumn("");
    setTaskType("");
    setPlanningRequest("");
    setPlanningError("");
    setExecutionPlan(null);
    setFeatureSelectionEnabled(false);
    setFeatureSelectionMethod("mutual_information");
    setFeatureSelectionTopK("20");
    setFeatureSelectionMinimum("1");
    setFeatureSelectionThreshold("0.95");
    setFeatureSelectionTrees("50");
    setFeatureSelectionAlpha("");
    setFeatureSelectionCValue("");
    setFeatureSelectionMaxIter("");
    setFeatureSelectionStep("");
    setFeatureSelectionDirection("forward");
    setModelSelection([]);
    setCvFolds("");
    setCvScoring("");
    setTuningEnabled(null);
    setTuningTrials("10");
    setPreprocessing({ ...DEFAULT_PREPROCESSING });
    setPreprocessingError("");
    setSessionLoading(Boolean(id));
    setMessagesState(id ? "loading" : "ready");
    router.replace("/workspace/agent", { scroll: false });
    if (!id) return;
    if (!accessToken) {
      setSessionLoading(false);
      setSessionError(desktopAwareSessionMessage("Your sign-in session is unavailable. Sign in again to open this dataset."));
      return;
    }

    try {
      const details = knownSession ?? await getAgentSession(accessToken, id);
      if (revision !== selectionRevision.current) return;
      setSession(details);
      setTargetColumn(details.target_column ?? "");
      setTaskType(details.task_type === "classification" || details.task_type === "regression" ? details.task_type : "");
      if (restoreState?.sessionId === id) {
        setDraft(restoreState.draft);
        setTargetColumn(restoreState.targetColumn);
        setTaskType(restoreState.taskType);
        setFeatureSelectionEnabled(restoreState.featureSelectionEnabled);
        setFeatureSelectionMethod(featureSelectionMethodForTask(
          restoreState.featureSelectionMethod,
          resolvedTaskType(restoreState.taskType, details.task_type),
        ));
        setFeatureSelectionTopK(restoreState.featureSelectionTopK);
        setFeatureSelectionMinimum(restoreState.featureSelectionMinimum);
        setFeatureSelectionThreshold(restoreState.featureSelectionThreshold);
        setFeatureSelectionTrees(restoreState.featureSelectionTrees);
        setFeatureSelectionAlpha(restoreState.featureSelectionAlpha);
        setFeatureSelectionCValue(restoreState.featureSelectionCValue);
        setFeatureSelectionMaxIter(restoreState.featureSelectionMaxIter);
        setFeatureSelectionStep(restoreState.featureSelectionStep);
        setFeatureSelectionDirection(restoreState.featureSelectionDirection);
        setModelSelection(restoreState.modelSelection);
        setCvFolds(restoreState.cvFolds);
        setCvScoring(restoreState.cvScoring);
        setTuningEnabled(restoreState.tuningEnabled);
        setTuningTrials(restoreState.tuningTrials);
        setPreprocessing(restoreState.preprocessing);
      }
      setSessions((current) => [details, ...current.filter((item) => item.id !== details.id)]);
      setSessionLoading(false);
      try {
        const history = await listAgentMessages(accessToken, id);
        if (revision !== selectionRevision.current) return;
        setMessages(history);
        setMessagesHasOlder(hasOlderAgentMessages(history));
        setMessagesState("ready");
      } catch (error) {
        if (revision !== selectionRevision.current) return;
        if (isApiCancelled(error)) {
          setMessagesState("ready");
          setMessagesError("");
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) logout();
        setMessagesState("error");
        setMessagesError(safeErrorMessage(error, "messages"));
      }
    } catch (error) {
      if (revision !== selectionRevision.current) return;
      if (isApiCancelled(error)) {
        setSessionError("");
        setMessagesState("ready");
        setMessagesError("");
        setSessionLoading(false);
        return;
      }
      if (error instanceof ApiError && (error.status === 401)) logout();
      setSessionError(safeErrorMessage(error, "sessions"));
      setMessagesState("error");
      setMessagesError("");
      setSessionLoading(false);
    }
  }, [accessToken, logout, router]);

  useEffect(() => {
    if (!accessToken) return;
    const params = new URLSearchParams(window.location.search);
    const requestedId = params.get("session_id");
    const requestedRunId = params.get("run_id");
    const requestedIntent = params.get("intent");
    const ownerId = user?.id ?? "";
    if (workspaceOwnerRef.current && workspaceOwnerRef.current !== ownerId) {
      void selectSession("");
    }
    workspaceOwnerRef.current = ownerId;
    let active = true;
    const controller = new AbortController();
    listAgentSessions(accessToken, SESSION_PAGE_SIZE, 0, controller.signal)
      .then(async (result) => {
        if (!active || controller.signal.aborted) return;
        setSessions(result);
        setSessionsOffset(result.length);
        setSessionsHasMore(result.length === SESSION_PAGE_SIZE);
        setSessionsState("ready");
        setSessionsError("");
        setSessionsMoreError("");
        const savedWorkspace = readWorkspaceState(
          getWorkspaceSessionStorage(),
          ownerId,
        );
        let initialId = initialWorkspaceSessionId(
          requestedId,
          requestedRunId,
          savedWorkspace?.sessionId ?? null,
        );

        if (requestedRunId) {
          if (!UUID_PATTERN.test(requestedRunId)) {
            setRequestError("The run link contains an invalid identifier. Select a session or return to Results.");
          } else {
            try {
              const run = await getAgentRun(accessToken, requestedRunId, controller.signal);
              if (!active || controller.signal.aborted) return;
              if (requestedId && run.session_id !== requestedId) {
                setRequestError("The selected run does not belong to the selected dataset session.");
                if (requestedId) {
                  void selectSession(requestedId).then(() => {
                    if (active) {
                      setWorkspaceStateOwner(user?.id ?? "");
                      setWorkspaceStateReady(true);
                    }
                  });
                }
                return;
              }
              initialId = run.session_id;
              startRun(run.id, run.session_id);
            } catch (error) {
              if (!active || controller.signal.aborted) return;
              if (isApiCancelled(error)) {
                setRequestError("");
                return;
              }
              if (error instanceof ApiError && (error.status === 401)) {
                logout();
                return;
              }
              setRequestError(safeErrorMessage(error, "run"));
            }
          }
        }
        const markWorkspaceReady = () => {
          setWorkspaceStateOwner(ownerId);
          setWorkspaceStateReady(true);
          if (requestedIntent === "generate_report") {
            setDraft((current) => current || GENERATE_REPORT_PROMPT);
            setRequestNotice("A report request is drafted for this dataset session. Review it and press Send to start generation.");
          }
        };
        if (initialId && selectedSessionRef.current !== initialId) {
          const shouldRestoreSavedState = shouldRestoreWorkspaceState(
            savedWorkspace?.sessionId ?? null,
            initialId,
            requestedId,
          );
          void selectSession(
            initialId,
            undefined,
            shouldRestoreSavedState ? savedWorkspace ?? undefined : undefined,
          ).then(() => {
            if (!active) return;
            markWorkspaceReady();
          });
        } else if (initialId) {
          markWorkspaceReady();
        } else {
          setWorkspaceStateOwner(ownerId);
          setWorkspaceStateReady(true);
        }
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) return;
        if (isApiCancelled(error)) {
          setSessionsState("ready");
          setSessionsError("");
          return;
        }
        if (error instanceof ApiError && (error.status === 401)) {
          logout();
          return;
        }
        setSessionsState("error");
        setSessionsError(safeErrorMessage(error, "sessions"));
      });
    return () => {
      active = false;
      controller.abort();
      sessionsPageControllerRef.current?.abort();
      sessionsPageControllerRef.current = null;
      sessionsPageLock.current = false;
    };
  }, [accessToken, logout, selectSession, sessionsReload, startRun, user?.id]);

  useEffect(() => {
    if (!workspaceStateReady || !user?.id || workspaceStateOwner !== user.id) return;
    const storage = getWorkspaceSessionStorage();
    if (!selectedSessionId) {
      clearWorkspaceState(storage, user.id);
      return;
    }

    // CR4-16: debounce persistence; typing must not serialize the
    // whole workspace to sessionStorage on every keystroke.
    const timer = window.setTimeout(() => {
    const saved = saveWorkspaceState(storage, user.id, {
      sessionId: selectedSessionId,
      draft,
      targetColumn,
      taskType,
      featureSelectionEnabled,
      featureSelectionMethod,
      featureSelectionTopK,
      featureSelectionMinimum,
      featureSelectionThreshold,
      featureSelectionTrees,
      featureSelectionAlpha,
      featureSelectionCValue,
      featureSelectionMaxIter,
      featureSelectionStep,
      featureSelectionDirection,
      modelSelection,
      cvFolds,
      cvScoring,
      tuningEnabled,
      tuningTrials,
      preprocessing,
    });
    const persistenceMessage = saved
      ? ""
      : "This browser tab could not save the unsent workspace draft. It will remain available until you leave the page.";
    if (persistenceMessage !== workspacePersistenceError) {
      queueMicrotask(() => setWorkspacePersistenceError(persistenceMessage));
    }
    }, 500);
    return () => window.clearTimeout(timer);
  }, [
    workspaceStateReady,
    workspaceStateOwner,
    user?.id,
    selectedSessionId,
    draft,
    targetColumn,
    taskType,
    featureSelectionEnabled,
    featureSelectionMethod,
    featureSelectionTopK,
    featureSelectionMinimum,
    featureSelectionThreshold,
    featureSelectionTrees,
    featureSelectionAlpha,
    featureSelectionCValue,
    featureSelectionMaxIter,
    featureSelectionStep,
    featureSelectionDirection,
    modelSelection,
    cvFolds,
    cvScoring,
    tuningEnabled,
    tuningTrials,
    preprocessing,
    workspacePersistenceError,
  ]);

  const loadMoreSessions = useCallback(async () => {
    if (!accessToken || !sessionsHasMore || sessionsPageLock.current) return;
    const offset = sessionsOffset;
    const controller = new AbortController();
    sessionsPageControllerRef.current = controller;
    sessionsPageLock.current = true;
    setSessionsLoadingMore(true);
    setSessionsMoreError("");
    try {
      const page = await listAgentSessions(accessToken, SESSION_PAGE_SIZE, offset, controller.signal);
      if (controller.signal.aborted) return;
      setSessions((current) => {
        const knownIds = new Set(current.map((item) => item.id));
        return [...current, ...page.filter((item) => !knownIds.has(item.id))];
      });
      setSessionsOffset(offset + page.length);
      setSessionsHasMore(page.length === SESSION_PAGE_SIZE);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (isApiCancelled(error)) return;
      if (error instanceof ApiError && (error.status === 401)) {
        logout();
        return;
      }
      setSessionsMoreError(safeErrorMessage(error, "sessions"));
    } finally {
      if (!controller.signal.aborted) {
        sessionsPageLock.current = false;
        sessionsPageControllerRef.current = null;
        setSessionsLoadingMore(false);
      }
    }
  }, [accessToken, logout, sessionsHasMore, sessionsOffset]);

  const retrySessions = useCallback(() => {
    sessionsPageControllerRef.current?.abort();
    sessionsPageControllerRef.current = null;
    sessionsPageLock.current = false;
    setSessionsLoadingMore(false);
    setSessionsMoreError("");
    setSessionsState("loading");
    setSessionsError("");
    setSessionsReload((current) => current + 1);
  }, []);

  const conversationNearBottomRef = useRef(true);
  useEffect(() => {
    // CR4-16: do not yank the reading position on every update;
    // follow only when the user is already near the bottom.
    if (conversationNearBottomRef.current) {
      messageEndRef.current?.scrollIntoView({ block: "end" });
    }
  }, [messages, runMonitor.run?.status, messagesState]);

  const completedRunId = runMonitor.run?.id;
  const completedRunSessionId = runMonitor.run?.session_id;
  const completedRunStatus = runMonitor.run?.status;

  useEffect(() => {
    const activeSessionId = session?.id;
    if (!accessToken || !activeSessionId || !completedRunId || completedRunSessionId !== activeSessionId || !completedRunStatus) return;
    const responseAvailable = ["succeeded", "partially_completed", "failed", "cancelled", "awaiting_input", "awaiting_approval"].includes(completedRunStatus);
    const refreshKey = `${completedRunId}:${completedRunStatus}`;
    if (refreshedRunState.current === refreshKey) return;
    refreshedRunState.current = refreshKey;
    if (!responseAvailable) return;
    let active = true;
    listAgentMessages(accessToken, activeSessionId)
      .then((result) => {
        if (!active || selectedSessionRef.current !== activeSessionId) return;
        setMessages((current) => mergeAgentMessages(current, result));
        setMessagesHasOlder((current) => current || hasOlderAgentMessages(result));
        setMessagesState("ready");
        setMessagesError("");
      })
      .catch((error: unknown) => {
        if (!active || selectedSessionRef.current !== activeSessionId) return;
        if (error instanceof ApiError && (error.status === 401)) logout();
        const failure = messageHistoryFailure(
          error,
          isApiCancelled,
          (requestError) => safeErrorMessage(requestError, "messages"),
        );
        setMessagesState(failure.state);
        setMessagesError(failure.message);
      });
    return () => { active = false; };
  }, [accessToken, logout, completedRunId, completedRunSessionId, completedRunStatus, session?.id]);

  async function submitAnalysis(content: string) {
    const message = content.trim();
    // CR2-03: a run waiting for input resumes with this reply instead
    // of starting a new (blocked) analysis.
    const awaitingRun = runMonitor.run;
    if (
      message && session && accessToken && !session.archived_at
      && awaitingRun?.status === "awaiting_input"
      && awaitingRun.session_id === session.id
      && !isSubmitting && !sendLock.current
    ) {
      sendLock.current = true;
      setIsSubmitting(true);
      setRequestError("");
      setRequestNotice("");
      try {
        const response = await replyToRunInput(accessToken, awaitingRun.id, message);
        if (selectedSessionRef.current === session.id) {
          setMessages((current) => [...current, optimisticUserMessage(message)]);
          setDraft("");
        }
        runMonitor.startRun(response.run_id, session.id);
      } catch (error) {
        if (error instanceof ApiError && error.status === 401) logout();
        setRequestError(safeErrorMessage(error, "chat"));
      } finally {
        sendLock.current = false;
        setIsSubmitting(false);
      }
      return;
    }
    if (session?.archived_at) {
      setRequestError("This dataset is archived. Restore it from Datasets before starting a new analysis.");
      return;
    }
    if (!message || !session || !accessToken || messagesState !== "ready" || isSubmitting || sendLock.current || runMonitor.blocksSubmission) return;
    if (session.modality === "image") {
      sendLock.current = true;
      setIsSubmitting(true);
      setRequestError("");
      setRequestNotice("");
      try {
        const response = await sendAgentMessage(accessToken, session.id, { message, mode: "simple" });
        if (selectedSessionRef.current === session.id) {
          setMessages((current) => [...current, optimisticUserMessage(message)]);
          setDraft("");
        }
        runMonitor.startRun(response.run_id, session.id);
      } catch (error) {
        const existingRunId = conflictRunId(error);
        if (existingRunId) {
          runMonitor.startRun(existingRunId, session.id);
          setRequestNotice("A run is already active for this dataset. Its persisted status and events are shown below.");
          void refreshMessages(session.id);
        } else {
          if (error instanceof ApiError && error.status === 401) logout();
          setRequestError(safeErrorMessage(error, "chat"));
        }
      } finally {
        sendLock.current = false;
        setIsSubmitting(false);
      }
      return;
    }

    const featureSelection: FeatureSelectionDraft = {
      enabled: featureSelectionEnabled,
      autoOptOut: featureSelectionAutoOptOut,
      method: featureSelectionMethod,
      topK: featureSelectionTopK,
      minimum: featureSelectionMinimum,
      threshold: featureSelectionThreshold,
      trees: featureSelectionTrees,
      alpha: featureSelectionAlpha,
      cValue: featureSelectionCValue,
      maxIter: featureSelectionMaxIter,
      step: featureSelectionStep,
      direction: featureSelectionDirection,
    };
    const availableColumns = metadataColumns(session);
    const sourceFeatureCount = Math.max(0, availableColumns.length - (availableColumns.includes(targetColumn) ? 1 : 0));
    const sfsInnerFolds = Number(cvFolds) || 5;
    const featureSelectionError = approvedRecommendation?.sessionId === session.id
      ? ""
      : validateFeatureSelectionDraft(
        featureSelection,
        resolvedTaskType(taskType, session.task_type),
        sourceFeatureCount,
        sfsInnerFolds,
      );
    if (featureSelectionError) {
      setRequestError(`Review the feature-selection values: ${featureSelectionError}`);
      return;
    }
    const trainingControls: TrainingControlsDraft = {
      modelSelection,
      cvFolds,
      cvScoring,
      tuningEnabled,
      tuningTrials,
    };
    const nextPreprocessingError = validatePreprocessingDraft(preprocessing);
    if (nextPreprocessingError) {
      setPreprocessingError(nextPreprocessingError);
      setRequestError(`Review the preprocessing settings: ${nextPreprocessingError}`);
      return;
    }
    setPreprocessingError("");
    const trainingControlsError = validateTrainingControlsDraft(trainingControls);
    if (trainingControlsError) {
      setRequestError(`Review the training controls: ${trainingControlsError}`);
      return;
    }
    const draftState = { targetColumn, taskType, featureSelection, sourceFeatureCount, sfsInnerFolds, trainingControls, preprocessing };
    const draftOptions = buildAdvancedAnalysisOptions(draftState);
    const approvedForSession = approvedRecommendation?.sessionId === session.id
      ? approvedRecommendation
      : null;
    if (
      approvedForSession
      && !approvedForSession.trainingOptions
      && !recommendationMatchesOptions(approvedForSession.optionsKey, draftOptions)
    ) {
      setRequestError(
        "Advanced settings changed since the feature-selection recommendation was approved. Request and approve a new recommendation, or remove it from the next run.",
      );
      return;
    }
    const selectedOptions = approvedForSession
      ? optionsWithApprovedRecommendation(
        approvedForSession.trainingOptions ?? draftOptions,
        approvedForSession.id,
      )
      : draftOptions;
    const hasAnalysisOptions = Object.keys(selectedOptions).length > 0;
    const analysisMode = approvedForSession
      ? "advanced"
      : analysisModeForOptions(selectedOptions);
    sendLock.current = true;
    setIsSubmitting(true);
    setRequestError("");
    setRequestNotice("");
    try {
      const response = await sendAgentMessage(accessToken, session.id, {
        message,
        mode: analysisMode,
        ...(hasAnalysisOptions
          ? { analysis_options: selectedOptions }
          : {}),
      });
      if (selectedSessionRef.current === session.id) {
        setMessages((current) => [...current, optimisticUserMessage(message)]);
        setDraft("");
      }
      if (approvedForSession) setApprovedRecommendation(null);
      runMonitor.startRun(response.run_id, session.id);
    } catch (error) {
      if (isApiCancelled(error)) {
        setRequestError("");
        return;
      }
      const existingRunId = conflictRunId(error);
      if (existingRunId) {
        runMonitor.startRun(existingRunId, session.id);
        setRequestNotice("A run is already active for this dataset. Its persisted status and events are shown below.");
        void refreshMessages(session.id);
      } else {
        if (error instanceof ApiError && (error.status === 401)) logout();
        setRequestError(safeErrorMessage(error, "chat"));
      }
    } finally {
      sendLock.current = false;
      setIsSubmitting(false);
    }
  }

  async function submitStandard() {
    if (approvedRecommendation && session && approvedRecommendation.sessionId === session.id) {
      setRequestError(
        "An approved feature-selection recommendation is attached to the next Advanced run. Standard AutoML does not use it; start the Advanced analysis instead, or remove the recommendation from the next run.",
      );
      return;
    }
    if (session?.archived_at) {
      setRequestError("This dataset is archived. Restore it from Datasets before starting a new analysis.");
      return;
    }
    if (!session || !accessToken || isSubmitting || sendLock.current || runMonitor.blocksSubmission) return;

    const featureSelection: FeatureSelectionDraft = {
      enabled: featureSelectionEnabled,
      autoOptOut: featureSelectionAutoOptOut,
      method: featureSelectionMethod,
      topK: featureSelectionTopK,
      minimum: featureSelectionMinimum,
      threshold: featureSelectionThreshold,
      trees: featureSelectionTrees,
      alpha: featureSelectionAlpha,
      cValue: featureSelectionCValue,
      maxIter: featureSelectionMaxIter,
      step: featureSelectionStep,
      direction: featureSelectionDirection,
    };
    const availableColumns = metadataColumns(session);
    const sourceFeatureCount = Math.max(0, availableColumns.length - (availableColumns.includes(targetColumn) ? 1 : 0));
    const sfsInnerFolds = Number(cvFolds) || 5;
    const featureSelectionError = validateFeatureSelectionDraft(
      featureSelection,
      resolvedTaskType(taskType, session.task_type),
      sourceFeatureCount,
      sfsInnerFolds,
    );
    if (featureSelectionError) {
      setRequestError(`Review the feature-selection values: ${featureSelectionError}`);
      return;
    }
    const trainingControls: TrainingControlsDraft = {
      modelSelection,
      cvFolds,
      cvScoring,
      tuningEnabled,
      tuningTrials,
    };
    const nextPreprocessingError = validatePreprocessingDraft(preprocessing);
    if (nextPreprocessingError) {
      setPreprocessingError(nextPreprocessingError);
      setRequestError(`Review the preprocessing settings: ${nextPreprocessingError}`);
      return;
    }
    setPreprocessingError("");
    const trainingControlsError = validateTrainingControlsDraft(trainingControls);
    if (trainingControlsError) {
      setRequestError(`Review the training controls: ${trainingControlsError}`);
      return;
    }

    const selectedOptions = buildAdvancedAnalysisOptions({
      targetColumn,
      taskType,
      featureSelection,
      sourceFeatureCount,
      sfsInnerFolds,
      trainingControls,
      preprocessing,
    });
    sendLock.current = true;
    setIsSubmitting(true);
    setRequestError("");
    setRequestNotice("");
    try {
      await submitStandardAutoML(
        session.id,
        selectedOptions,
        (request) => startStandardRun(accessToken, request),
        runMonitor.startRun,
      );
    } catch (error) {
      if (isApiCancelled(error)) {
        setRequestError("");
        return;
      }
      const existingRunId = conflictRunId(error);
      if (existingRunId) {
        runMonitor.startRun(existingRunId, session.id);
        setRequestNotice("A run is already active for this dataset. Its persisted status and events are shown below.");
      } else {
        if (error instanceof ApiError && (error.status === 401)) logout();
        setRequestError(safeErrorMessage(error, "standard"));
      }
    } finally {
      sendLock.current = false;
      setIsSubmitting(false);
    }
  }

  async function submitTargetless(configuration: TargetlessExecutionOptions | TargetlessCompositionOptions) {
    if (session?.archived_at) {
      setRequestError("This dataset is archived. Restore it from Datasets before starting an unsupervised run.");
      return;
    }
    if (!session || !accessToken || isSubmitting || sendLock.current || runMonitor.blocksSubmission) return;
    sendLock.current = true;
    setIsSubmitting(true);
    setRequestError("");
    setRequestNotice("");
    try {
      const response = await startTargetlessRun(accessToken, {
        session_id: session.id,
        execution_configuration: configuration,
      });
      runMonitor.startRun(response.run_id, session.id);
      const label = configuration.operation_kind === "targetless_composition" ? "DR + Clustering"
        : configuration.task_type === "anomaly_detection" ? "Anomaly Detection"
          : configuration.task_type === "dimensionality_reduction" ? "Dimensionality Reduction" : "Clustering";
      setRequestNotice(`${label} was queued. Progress and cancellation are available in this run.`);
    } catch (error) {
      if (isApiCancelled(error)) {
        setRequestError("");
        return;
      }
      const existingRunId = conflictRunId(error);
      if (existingRunId) {
        runMonitor.startRun(existingRunId, session.id);
        setRequestNotice("A run is already active for this dataset. Its persisted status and events are shown below.");
      } else {
        if (error instanceof ApiError && (error.status === 401)) logout();
        setRequestError(safeErrorMessage(error, "standard"));
      }
    } finally {
      sendLock.current = false;
      setIsSubmitting(false);
    }
  }

  async function generateExecutionPlan() {
    if (session?.archived_at) {
      setPlanningError("This dataset is archived. Restore it from Datasets before requesting a plan.");
      return;
    }
    const requestText = planningRequest.trim();
    if (!session || !accessToken || !requestText || isPlanning || isSubmitting || sendLock.current || runMonitor.blocksSubmission) return;

    sendLock.current = true;
    setIsPlanning(true);
    setPlanningError("");
    setExecutionPlan(null);
    try {
      const plan = await requestAIExecutionPlan(
        session.id,
        requestText,
        (request) => requestStandardExecutionPlan(accessToken, request),
      );
      if (selectedSessionRef.current === session.id) setExecutionPlan(plan);
    } catch (error) {
      if (isApiCancelled(error)) {
        setPlanningError("");
        return;
      }
      if (error instanceof ApiError && (error.status === 401)) logout();
      setPlanningError(safeErrorMessage(error, "planning"));
    } finally {
      sendLock.current = false;
      setIsPlanning(false);
    }
  }

  async function approveExecutionPlan() {
    if (session?.archived_at) {
      setRequestError("This dataset is archived. Restore it from Datasets before starting a new analysis.");
      return;
    }
    const plan = executionPlan;
    if (
      !session
      || !accessToken
      || !plan
      || plan.validated_configuration.session_id !== session.id
      || isPlanning
      || isSubmitting
      || sendLock.current
      || runMonitor.blocksSubmission
    ) return;

    sendLock.current = true;
    setIsSubmitting(true);
    setRequestError("");
    setRequestNotice("");
    try {
      await approveAIExecutionPlan(
        session.id,
        plan,
        (request) => startStandardRun(accessToken, request),
        runMonitor.startRun,
      );
      setRequestNotice("The approved AI plan was submitted through Standard AutoML.");
    } catch (error) {
      if (isApiCancelled(error)) {
        setRequestError("");
        return;
      }
      const existingRunId = conflictRunId(error);
      if (existingRunId) {
        runMonitor.startRun(existingRunId, session.id);
        setRequestNotice("A run is already active for this dataset. Its persisted status and events are shown below.");
      } else {
        if (error instanceof ApiError && (error.status === 401)) logout();
        setRequestError(safeErrorMessage(error, "standard"));
      }
    } finally {
      sendLock.current = false;
      setIsSubmitting(false);
    }
  }

  async function handleSend(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    await submitAnalysis(draft);
  }

  async function handleCreated(created: SessionDetails) {
    setSessionsState("ready");
    setSessionsError("");
    await selectSession(created.id, created);
  }

  function startNewWorkspace() {
    const cleared = clearWorkspaceState(getWorkspaceSessionStorage(), user?.id ?? "");
    setWorkspacePersistenceError(cleared
      ? ""
      : "This browser tab could not clear its saved workspace draft.");
    setWorkspaceStateReady(false);
    void selectSession("").then(() => {
      setWorkspaceStateOwner(user?.id ?? "");
      setWorkspaceStateReady(true);
    });
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  const columns = metadataColumns(session);
  const isAwaitingInput = runMonitor.run?.status === "awaiting_input"
    && runMonitor.run?.session_id === session?.id;
  const isRunActive = runMonitor.blocksSubmission && !isAwaitingInput;

  return (
    <>
      <AppShell
        title="Agent Workspace"
        eyebrow="PIPELINE AGENT"
        description="Explore your dataset and guide an analysis through a conversation with the Agent."
        breadcrumbs={[{ label: "Workspace", href: "/workspace" }, { label: "Agent Workspace" }]}
        activeItem="Agent Workspace"
        homeHref="/workspace"
      >
        <div className={`agent-workspace ${styles.page}`}>
          {sessionsError && <Alert tone="error" title="Sessions unavailable">{sessionsError}</Alert>}
          {sessionsMoreError && <Alert tone="warning" title="Older sessions unavailable">{sessionsMoreError} You can retry loading them below.</Alert>}
          {workspacePersistenceError && <Alert tone="warning" title="Workspace draft not saved">{workspacePersistenceError}</Alert>}
          <div className="agent-session-toolbar">
            <div className="agent-session-picker">
              <DatasetPicker
                accessToken={accessToken ?? ""}
                value={selectedSessionId}
                selectedSession={session}
                disabled={!accessToken || isSubmitting}
                onChange={(selected) => { void selectSession(selected.id); }}
                hint="Recent suggestions are based on explicit dataset use. Conversation and saved history belong to the selected session."
              />
            </div>
            <div className="agent-session-actions">
              <Button type="button" variant="outline" leadingIcon={<Plus size={14} />} onClick={startNewWorkspace}>New Workspace</Button>
              {sessionsState === "error" && <Button type="button" variant="outline" leadingIcon={<RotateCw size={14} />} onClick={retrySessions}>Retry sessions</Button>}
              {sessionsHasMore && <Button type="button" variant="ghost" loading={sessionsLoadingMore} disabled={sessionsLoadingMore} onClick={() => { void loadMoreSessions(); }}>{sessionsMoreError ? "Retry older sessions" : "Load older sessions"}</Button>}
              {selectedSessionId && <Link className="button button-outline" href={`/workspace/results?session_id=${encodeURIComponent(selectedSessionId)}${runMonitor.run?.session_id === selectedSessionId ? `&run_id=${encodeURIComponent(runMonitor.run.id)}` : ""}`}>View Results</Link>}
              <Button type="button" variant="outline" disabled={isSubmitting} leadingIcon={<Database size={14} />} onClick={() => setImportDialogOpen(true)}>Import dataset</Button>
            </div>
          </div>

          {requestNotice && <Alert tone="info" title="Existing run">{requestNotice}</Alert>}
          {requestError && <Alert tone="error" title="Run request not accepted">{requestError}</Alert>}
          {session?.archived_at && (
            <Alert tone="warning" title="Archived dataset">
              Historical messages and results remain available. Restore this dataset from Datasets before starting another analysis.
            </Alert>
          )}

          <div className="agent-workspace-grid">
            <aside className="agent-context-column" aria-label="Dataset context">
              <Card className="agent-context-card">
                <div className="agent-context-heading">
                  <span className="agent-context-icon"><Database size={16} aria-hidden="true" /></span>
                  <div><span className="section-overline">CURRENT DATASET</span><h2>{session?.name ?? "Dataset context"}</h2></div>
                </div>
                {sessionLoading ? (
                  <div className="agent-context-skeleton" aria-label="Loading dataset metadata"><span /><span /><span /></div>
                ) : session ? (
                  <>
                    <div className="agent-context-stats">
                      {session.modality === "image" ? (<>
                        <div><strong>{metadataNumber(session, "total_images")}</strong><span>Images</span></div>
                        <div><strong>{Array.isArray(session.dataset_meta.classes) ? session.dataset_meta.classes.length : "—"}</strong><span>Classes</span></div>
                      </>) : (<>
                        <div><strong>{metadataNumber(session, "n_rows")}</strong><span>Rows</span></div>
                        <div><strong>{metadataNumber(session, "n_columns")}</strong><span>Columns</span></div>
                      </>)}
                    </div>
                    <div className="agent-context-details">
                      <div><span>Session status</span><Badge tone="blue">{session.status.replaceAll("_", " ")}</Badge></div>
                      <div><span>Added</span><strong>{dateLabel(session.created_at)}</strong></div>
                      {session.modality === "image" && <div><span>Modality</span><Badge tone="blue">Image classification</Badge></div>}
                      {session.target_column && <div><span>Saved target</span><strong className="agent-context-value">{session.target_column}</strong></div>}
                    </div>
                    {session.modality !== "image" && columns.length > 0 && (
                      <div className="agent-column-preview">
                        <span className="agent-subheading">Available columns</span>
                        <div>{columns.slice(0, 8).map((column) => <span key={column}>{column}</span>)}</div>
                        {columns.length > 8 && <small>And {columns.length - 8} more</small>}
                      </div>
                    )}
                  </>
                ) : sessionError ? (
                  <div className="agent-context-empty"><p>{sessionError}</p><Button type="button" variant="outline" onClick={() => selectedSessionId && void selectSession(selectedSessionId)}>Retry session</Button></div>
                ) : (
                  <div className="agent-context-empty">
                    <p>Select a dataset session to see its metadata and start a conversation.</p>
                    {sessions.length === 0 && sessionsState === "ready" && <Button type="button" leadingIcon={<Plus size={14} />} onClick={() => setImportDialogOpen(true)}>Import a dataset</Button>}
                  </div>
                )}
              </Card>

              {runMonitor.runId && session && (
                <RunMonitorPanel
                  accessToken={accessToken}
                  run={runMonitor.run}
                  runId={runMonitor.runId}
                  sessionName={session.name}
                  events={runMonitor.events}
                  streamState={runMonitor.streamState}
                  isLoading={runMonitor.isLoading}
                  error={runMonitor.error}
                  historyWarning={runMonitor.historyWarning}
                  cancelNotice={runMonitor.cancelNotice}
                  isCancelling={runMonitor.isCancelling}
                  canCancel={runMonitor.canCancel}
                  onReconnect={runMonitor.retry}
                  onCancel={() => { void runMonitor.cancelRun(); }}
                />
              )}

              {session?.modality === "image" ? (
                <Card className="agent-context-card">
                  <span className="section-overline">IMAGE CLASSIFICATION</span>
                  <h2>Train and compare image models</h2>
                  <p>Ask the Agent to inspect quality, recommend AutoML candidates, or prepare a training plan. Training starts only after you approve the exact plan in the run monitor.</p>
                  <Link className="button button-outline" href="/workspace/datasets">Open dataset controls</Link>
                </Card>
              ) : <AnalysisStudioSettings
                session={session}
                accessToken={accessToken}
                columns={columns}
                targetColumn={targetColumn}
                taskType={taskType}
                featureSelection={{
                  enabled: featureSelectionEnabled,
                  autoOptOut: featureSelectionAutoOptOut,
                  method: featureSelectionMethod,
                  topK: featureSelectionTopK,
                  minimum: featureSelectionMinimum,
                  threshold: featureSelectionThreshold,
                  trees: featureSelectionTrees,
                  alpha: featureSelectionAlpha,
                  cValue: featureSelectionCValue,
                  maxIter: featureSelectionMaxIter,
                  step: featureSelectionStep,
                  direction: featureSelectionDirection,
                }}
                trainingControls={{ modelSelection, cvFolds, cvScoring, tuningEnabled, tuningTrials }}
                preprocessing={preprocessing}
                preprocessingError={preprocessingError}
                isSubmitting={isSubmitting}
                isPlanning={isPlanning}
                isRunActive={isRunActive}
                planningRequest={planningRequest}
                planningError={planningError}
                executionPlan={executionPlan}
                onTargetChange={setTargetColumn}
                onTaskTypeChange={(value) => {
                  setTaskType(value);
                  setFeatureSelectionMethod((current) => featureSelectionMethodForTask(current, value));
                }}
                onFeatureSelectionChange={(change) => {
                  if (change.enabled !== undefined) setFeatureSelectionEnabled(change.enabled);
                  if (change.autoOptOut !== undefined) setFeatureSelectionAutoOptOut(change.autoOptOut);
                  if (change.method !== undefined) setFeatureSelectionMethod(change.method);
                  if (change.topK !== undefined) setFeatureSelectionTopK(change.topK);
                  if (change.minimum !== undefined) setFeatureSelectionMinimum(change.minimum);
                  if (change.threshold !== undefined) setFeatureSelectionThreshold(change.threshold);
                  if (change.trees !== undefined) setFeatureSelectionTrees(change.trees);
                  if (change.alpha !== undefined) setFeatureSelectionAlpha(change.alpha);
                  if (change.cValue !== undefined) setFeatureSelectionCValue(change.cValue);
                  if (change.maxIter !== undefined) setFeatureSelectionMaxIter(change.maxIter);
                  if (change.step !== undefined) setFeatureSelectionStep(change.step);
                  if (change.direction !== undefined) setFeatureSelectionDirection(change.direction);
                }}
                onTrainingControlsChange={(change) => {
                  if (change.modelSelection !== undefined) setModelSelection(change.modelSelection);
                  if (change.cvFolds !== undefined) setCvFolds(change.cvFolds);
                  if (change.cvScoring !== undefined) setCvScoring(change.cvScoring);
                  if (change.tuningEnabled !== undefined) setTuningEnabled(change.tuningEnabled);
                  if (change.tuningTrials !== undefined) setTuningTrials(change.tuningTrials);
                }}
                onPreprocessingChange={(change) => {
                  setPreprocessing((current) => ({ ...current, ...change }));
                  setPreprocessingError("");
                }}
                onPlanningRequestChange={(value) => {
                  setPlanningRequest(value);
                  setPlanningError("");
                  setExecutionPlan(null);
                }}
                onGeneratePlan={() => { void generateExecutionPlan(); }}
                onApprovePlan={() => { void approveExecutionPlan(); }}
                onStart={() => { void submitAnalysis(buildSimpleAnalysisPrompt({ targetColumn, taskType })); }}
                onStartStandard={() => { void submitStandard(); }}
                onStartTargetless={(configuration) => { void submitTargetless(configuration); }}
                onRecommendationApproved={(recommendation, optionsKey, trainingOptions) => {
                  setApprovedRecommendation(
                    recommendation && session
                      ? {
                        id: recommendation.recommendation_id,
                        sessionId: session.id,
                        optionsKey,
                        trainingOptions,
                      }
                      : null,
                  );
                }}
              />}

              <div className="agent-context-note"><CheckCircle2 size={14} aria-hidden="true" /><span>Requests are sent securely through your authenticated workspace.</span></div>
            </aside>

            <section className="agent-conversation card" aria-label="Agent conversation">
              <header className="agent-conversation-header">
                <span className="agent-avatar"><Bot size={18} aria-hidden="true" /></span>
                <div>
                  <strong>Pipeline Agent</strong><span>Dataset assistant</span>
                  {pipelineAssignmentState === "loading" ? (
                    <span>Loading assigned provider…</span>
                  ) : pipelineAssignmentState === "error" ? (
                    <span>Provider assignment could not be loaded</span>
                  ) : pipelineAssignment ? (
                    <span>
                      Assigned provider · {pipelineAssignment.profile.display_name} · {pipelineAssignment.profile.model_identifier}
                      {pipelineAssignment.profile.connection_status === "connected" ? " · Ready" : " · Test required"}
                    </span>
                  ) : (
                    <span>No provider assigned</span>
                  )}
                </div>
                <Link href="/workspace/settings/ai-providers">AI provider settings</Link>
              </header>

              {sessionError && <div className="agent-inline-alert"><Alert tone="warning" title="Session unavailable">Choose another dataset session to continue.</Alert></div>}
              <div className="agent-conversation-scroll" aria-busy={sessionLoading || messagesState === "loading" || undefined} onScroll={(event) => {
                const el = event.currentTarget;
                conversationNearBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 160;
              }}>
                {sessionsState === "loading" && !selectedSessionId ? (
                  <div className="agent-welcome agent-welcome-loading"><span /><span /><span /></div>
                ) : sessionLoading || messagesState === "loading" ? (
                  <div className="agent-message-skeleton" aria-label="Loading conversation"><span /><span /><span /></div>
                ) : !session ? (
                  <div className="agent-welcome">
                    <span className="agent-welcome-icon"><Sparkles size={21} aria-hidden="true" /></span>
                    <span className="section-overline">YOUR DATA, WITH CONTEXT</span>
                    <h2>Choose a dataset to begin</h2>
                    <p>Select one of your sessions above, or import a dataset to start a new conversation.</p>
                    {sessions.length === 0 && sessionsState === "ready" && <Button type="button" leadingIcon={<Database size={14} />} onClick={() => setImportDialogOpen(true)}>Import dataset</Button>}
                  </div>
                ) : messagesState === "error" ? (
                  <div className="agent-welcome"><span className="section-overline">CONVERSATION</span><h2>History could not be loaded</h2><p>{messagesError || "Retry loading the saved messages before continuing this session."}</p><Button type="button" variant="outline" onClick={() => void refreshMessages(session.id)}>Retry history</Button></div>
                ) : messages.length > 0 ? (
                  <>
                    {messagesHasOlder && (
                      <Button
                        type="button"
                        variant="outline"
                        loading={messagesLoadingOlder}
                        onClick={() => void loadOlderMessages()}
                      >
                        Load older messages
                      </Button>
                    )}
                    <AgentMessageList messages={messages} />
                  </>
                ) : (
                  <div className="agent-welcome">
                    <div className="agent-welcome-illustration">
                      <MelyronRobotVideo variant="workspace" />
                    </div>
                    <span className="agent-welcome-icon"><Sparkles size={21} aria-hidden="true" /></span>
                    <span className="section-overline">READY TO EXPLORE</span>
                    <h2>What would you like to learn?</h2>
                    <p>Ask about the dataset, its quality, or how to prepare an analysis. The Agent will use the selected session.</p>
                    <div className="agent-suggestions" aria-label="Suggested prompts">
                      {(session.modality === "image" ? IMAGE_SUGGESTED_PROMPTS : SUGGESTED_PROMPTS).map((prompt) => (
                        <button type="button" key={prompt} onClick={() => setDraft(prompt)}>{prompt}</button>
                      ))}
                    </div>
                  </div>
                )}
                <div ref={messageEndRef} />
              </div>

              {pipelineAssignmentState === "ready" && !pipelineAssignment && (
                <div className="agent-inline-alert">
                  <Alert tone="info" title="The Agent needs your AI provider — training does not">
                    Chat uses your own provider key, so it is unavailable until you configure and test one.{" "}
                    <Link href="/workspace/settings/ai-providers">Configure a provider</Link>, or train now with
                    Standard AutoML in Analysis Studio — free, no key needed.
                  </Alert>
                </div>
              )}
              <form className="agent-composer" onSubmit={(event) => { void handleSend(event); }}>
                <label className="sr-only" htmlFor="agent-message">Message the Pipeline Agent</label>
                <textarea
                  id="agent-message"
                  value={draft}
                  maxLength={20_000}
                  rows={3}
                  placeholder={isAwaitingInput ? "Provide the requested details to continue…" : session ? "Ask about your dataset…" : "Select a dataset session first"}
                  disabled={!session || Boolean(session.archived_at) || sessionLoading || messagesState !== "ready" || isSubmitting || isRunActive}
                  onChange={(event) => setDraft(event.currentTarget.value)}
                  onKeyDown={handleComposerKeyDown}
                />
                <div className="agent-composer-footer">
                  <span>Enter to send · Shift+Enter for a new line{draft.length > 18_000 ? ` · ${draft.length.toLocaleString(intlLocale(currentLocale()))}/20,000` : ""}</span>
                  <Button type="submit" loading={isSubmitting} disabled={!session || Boolean(session.archived_at) || messagesState !== "ready" || !draft.trim() || isRunActive} leadingIcon={<Send size={14} />}>
                    {isRunActive ? "Agent working" : isAwaitingInput ? "Reply" : session?.archived_at ? "Archived" : "Send"}
                  </Button>
                </div>
              </form>
              <p className="agent-safety-note">The Agent can make mistakes. Review important analysis decisions.</p>
            </section>
          </div>

        </div>
      </AppShell>

      {accessToken && (
        <DatasetImportDialog
          open={importDialogOpen}
          token={accessToken}
          onClose={() => setImportDialogOpen(false)}
          onUpload={() => setUploadOpen(true)}
          onCreated={(created) => { void handleCreated(created); }}
          onUnauthorized={logout}
        />
      )}

      {accessToken && (
        <UploadDatasetDialog
          open={uploadOpen}
          token={accessToken}
          onClose={() => setUploadOpen(false)}
          onCreated={(created) => { void handleCreated(created); }}
        />
      )}
    </>
  );
}

export function AgentWorkspacePage() {
  return <AgentWorkspacePageContent />;
}
