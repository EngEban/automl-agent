"use client";

import { useEffect } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { resultsReportsHref } from "@/features/results/results-reports-routing";

export function ReportsRouteClient() {
  const params = useSearchParams();
  const router = useRouter();
  useEffect(() => {
    const next = new URLSearchParams(params.toString());
    next.set("tab", "reports");
    router.replace(resultsReportsHref(next));
  }, [params, router]);
  return null;
}
