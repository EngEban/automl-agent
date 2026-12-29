import type { Metadata } from "next";
import { ModelRegistryPage } from "@/features/models/model-registry-page";
import { UUID_PATTERN } from "../../../lib/shared.ts";

type SearchParams = Record<string, string | string[] | undefined>;

export const metadata: Metadata = { title: "Models" };

export default async function WorkspaceModelsRoute({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const rawRunId = Array.isArray(params.run_id) ? params.run_id[0] : params.run_id;
  const initialRunId = rawRunId && UUID_PATTERN.test(rawRunId) ? rawRunId : undefined;

  return (
    <>
      <ModelRegistryPage key={initialRunId ?? "all-runs"} initialRunId={initialRunId} />
    </>
  );
}
