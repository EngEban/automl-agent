import type { Metadata } from "next";
import { Suspense } from "react";
import { ModelDetailRouteClient } from "./detail-route-client";

export const metadata: Metadata = { title: "Model version" };

export default function WorkspaceModelDetailRoute() {
  return (
    <Suspense>
      <ModelDetailRouteClient />
    </Suspense>
  );
}
