import type { Metadata } from "next";
import { ModelVersionDetailPage } from "@/features/models/model-version-detail-page";

export const metadata: Metadata = { title: "Model version" };

export default async function WorkspaceModelVersionRoute({
  params,
}: {
  params: Promise<{ modelVersionId: string }>;
}) {
  const { modelVersionId } = await params;
  return (
    <>
      <ModelVersionDetailPage modelVersionId={modelVersionId} />
    </>
  );
}
