"use client";

// PUX-18: global search across datasets, models, and runs, backed by
// the existing server-side search parameters of each list endpoint.
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Boxes, Database, Activity, Search } from "lucide-react";
import { Modal } from "@/components/ui/modal";
import { useAuth } from "@/features/auth/auth-provider";
import { listAgentSessions } from "@/features/agent-workspace/agent-api";
import { listModelRegistry } from "@/features/models/model-registry-api";
import { listRunHistory } from "@/features/runs/runs-history-api";
import { useLocale } from "@/features/i18n/locale-provider";
import { shortId } from "@/lib/shared";

interface SearchHit {
  kind: "dataset" | "model" | "run";
  id: string;
  title: string;
  detail: string;
  href: string;
}

export function GlobalSearch() {
  const { accessToken } = useAuth();
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [state, setState] = useState<"idle" | "loading" | "ready" | "partial" | "error">("idle");
  const requestRef = useRef(0);
  // FE-8: label the shortcut for the platform the user is on.
  const [isMac] = useState(
    () => typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform),
  );

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        // FE-8: do not hijack Ctrl/Cmd+K while the user is typing in
        // a field (it is insert-link / delete-line in editors).
        const target = event.target as HTMLElement | null;
        if (
          target
          && (target.isContentEditable
            || target.tagName === "INPUT"
            || target.tagName === "TEXTAREA"
            || target.tagName === "SELECT")
        ) {
          return;
        }
        event.preventDefault();
        setOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!open || !accessToken) return;
    const trimmed = query.trim();
    if (trimmed.length < 2) return;
    const request = ++requestRef.current;
    // FE-8: the AbortController must live in the effect scope so the
    // cleanup can actually abort the in-flight requests. Previously
    // it was created inside the timeout callback and its cleanup was
    // returned from that callback (dead code), so superseded
    // searches kept running to completion.
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setState("loading");
      Promise.allSettled([
        listAgentSessions(accessToken, 5, 0, controller.signal, false, trimmed),
        listModelRegistry(accessToken, {
          page: 1, pageSize: 5, search: trimmed, taskType: "",
          sortBy: "created_at", sortOrder: "desc",
        }, controller.signal),
        listRunHistory(accessToken, {
          page: 1, pageSize: 5, search: trimmed, status: "", dateFrom: "", dateTo: "",
          sortBy: "created_at", sortOrder: "desc",
        }, controller.signal),
      ]).then(([datasets, models, runs]) => {
        if (requestRef.current !== request) return;
        const next: SearchHit[] = [];
        if (datasets.status === "fulfilled") {
          for (const session of datasets.value) {
            next.push({
              kind: "dataset", id: session.id, title: session.name,
              detail: `${session.modality === "image" ? "Image" : "Tabular"} dataset · ${session.status.replaceAll("_", " ")}`,
              href: `/workspace/agent?session_id=${encodeURIComponent(session.id)}`,
            });
          }
        }
        if (models.status === "fulfilled") {
          for (const model of models.value.items) {
            next.push({
              kind: "model", id: model.id,
              title: `${model.model_name ?? "Model"} v${model.version}`,
              detail: `${model.dataset_name ?? "Dataset"} · ${model.lifecycle_status.replaceAll("_", " ")}`,
              href: `/workspace/models/${encodeURIComponent(model.id)}`,
            });
          }
        }
        if (runs.status === "fulfilled") {
          for (const run of runs.value.items) {
            next.push({
              kind: "run", id: run.id, title: run.dataset_name || `Run ${shortId(run.id)}`,
              detail: `Run · ${run.status.replaceAll("_", " ")}`,
              href: `/workspace/results?session_id=${encodeURIComponent(run.session_id)}&run_id=${encodeURIComponent(run.id)}`,
            });
          }
        }
        setHits(next);
        // FE-8: a partial failure (one source down) is surfaced
        // instead of silently presenting incomplete results.
        const rejected = [datasets, models, runs].filter((r) => r.status === "rejected").length;
        setState(rejected === 3 ? "error" : rejected > 0 ? "partial" : "ready");
      });
    }, 300);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [open, query, accessToken]);

  const icons = { dataset: Database, model: Boxes, run: Activity };
  return (
    <>
      <button type="button" className="global-search-trigger" onClick={() => setOpen(true)} aria-label={t("nav.search")}>
        <Search size={16} aria-hidden="true" />
        <span>{t("nav.search")}</span>
        <kbd>{isMac ? "⌘ K" : "Ctrl K"}</kbd>
      </button>
      <Modal open={open} onClose={() => setOpen(false)} title={t("nav.search")}>
        <div className="global-search">
          <label className="sr-only" htmlFor="global-search-input">{t("nav.search")}</label>
          <input
            id="global-search-input"
            type="search"
            value={query}
            autoFocus
            placeholder={t("search.placeholder")}
            onChange={(event) => setQuery(event.currentTarget.value)}
          />
          {state === "loading" && <p role="status">{t("search.searching")}</p>}
          {state === "error" && <p role="alert">{t("search.unavailable")}</p>}
          {state === "partial" && <p role="status">{t("search.partial")}</p>}
          {(state === "ready" || state === "partial") && query.trim().length >= 2 && hits.length === 0 && <p>{t("search.noMatches")} “{query.trim()}”.</p>}
          {query.trim().length >= 2 && hits.length > 0 && (
            <ul className="global-search-results">
              {hits.map((hit) => {
                const Icon = icons[hit.kind];
                return (
                  <li key={`${hit.kind}-${hit.id}`}>
                    <Link href={hit.href} onClick={() => setOpen(false)}>
                      <Icon size={16} aria-hidden="true" />
                      <span><strong dir="auto" className="bidi-isolate">{hit.title}</strong><small>{hit.detail}</small></span>
                    </Link>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </Modal>
    </>
  );
}
