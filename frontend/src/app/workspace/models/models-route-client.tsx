"use client";

import { useSearchParams } from "next/navigation";
import { ModelRegistryPage } from "@/features/models/model-registry-page";
import { UUID_PATTERN } from "@/lib/shared";

export function ModelsRouteClient() {
  const params = useSearchParams();
  const rawRunId = params.get("run_id");
  const initialRunId = rawRunId && UUID_PATTERN.test(rawRunId) ? rawRunId : undefined;
  return <ModelRegistryPage key={initialRunId ?? "all-runs"} initialRunId={initialRunId} />;
}
