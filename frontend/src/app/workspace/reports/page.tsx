import { redirect } from "next/navigation";
import { resultsReportsHref } from "@/features/results/results-reports-routing";

type SearchParams = Record<string, string | string[] | undefined>;

export default async function WorkspaceReportsRoute({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  redirect(resultsReportsHref({ ...params, tab: "reports" }));
}
