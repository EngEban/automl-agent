import { Suspense } from "react";
import { ReportsRouteClient } from "./reports-route-client";

export default function WorkspaceReportsRoute() {
  return (
    <Suspense>
      <ReportsRouteClient />
    </Suspense>
  );
}
