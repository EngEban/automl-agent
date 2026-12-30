"use client";

// Desktop-export-friendly model detail route: the id travels as a
// query parameter because a static export cannot generate pages for
// arbitrary [modelVersionId] segments. The dynamic route still exists
// for existing web links; internal links use this route everywhere so
// web and desktop navigate identically.
import { useSearchParams } from "next/navigation";
import { ModelVersionDetailPage } from "@/features/models/model-version-detail-page";

export function ModelDetailRouteClient() {
  const params = useSearchParams();
  return <ModelVersionDetailPage modelVersionId={params.get("id") ?? ""} />;
}
