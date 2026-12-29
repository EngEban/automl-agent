import type { Metadata } from "next";
import { RunsHistoryPage } from "@/features/runs/runs-history-page";

export const metadata: Metadata = { title: "Runs" };

export default function WorkspaceRunsRoute() {
  return (
    <>
      <RunsHistoryPage />
    </>
  );
}
