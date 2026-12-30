import type { Metadata } from "next";
import { Suspense } from "react";
import { ModelsRouteClient } from "./models-route-client";

export const metadata: Metadata = { title: "Models" };

export default function WorkspaceModelsRoute() {
  return (
    <Suspense>
      <ModelsRouteClient />
    </Suspense>
  );
}
