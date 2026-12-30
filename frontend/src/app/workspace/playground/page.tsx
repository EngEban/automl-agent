import type { Metadata } from "next";
import { Suspense } from "react";
import { PlaygroundRouteClient } from "./playground-route-client";

export const metadata: Metadata = { title: "Playground" };

export default function WorkspacePlaygroundRoute() {
  return (
    <Suspense>
      <PlaygroundRouteClient />
    </Suspense>
  );
}
