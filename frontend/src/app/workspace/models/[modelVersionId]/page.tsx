import { ModelVersionDetailPage } from "@/features/models/model-version-detail-page";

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
