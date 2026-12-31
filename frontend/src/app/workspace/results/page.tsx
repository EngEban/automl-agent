import type { Metadata } from "next";
import { Suspense } from "react";
import { ResultsRouteClient } from "./results-route-client";

export const metadata: Metadata = { title: "Results & reports" };

export default function WorkspaceResultsRoute() {
  return (
    <Suspense>
      <ResultsRouteClient />
    </Suspense>
  );
}
