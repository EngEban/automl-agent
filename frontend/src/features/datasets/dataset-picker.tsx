"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { TextInput } from "@/components/ui/form-controls";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { SessionListItem } from "@/types/api";
import {
  dismissDatasetRecent,
  listDatasetRecents,
  searchDatasetSessions,
  useDatasetSession,
} from "./dataset-picker-api";
import {
  filterDatasetPickerResults,
  isNewDatasetSelection,
  recentDatasetSuggestions,
  removeDatasetSuggestion,
  uniqueDatasetSessions,
} from "./dataset-picker-state";

const SEARCH_PAGE_SIZE = 50;

function pickerError(error: unknown): string {
  if (isApiCancelled(error)) return "";
  if (error instanceof ApiError && error.status === 404) return "This dataset session is unavailable to your account.";
  if (error instanceof ApiError && error.status >= 500) return "Dataset sessions are temporarily unavailable. Please try again shortly.";
  return "Dataset sessions could not be loaded. Please try again.";
}

function sessionStatusLabel(session: SessionListItem): string {
  return [session.source_type, session.status].filter(Boolean).join(" · ");
}

export interface DatasetPickerProps {
  accessToken: string;
  value: string | null;
  selectedSession?: SessionListItem | null;
  onChange: (session: SessionListItem) => void;
  label?: string;
  hint?: string;
  disabled?: boolean;
  className?: string;
}

export function DatasetPicker({
  accessToken,
  value,
  selectedSession = null,
  onChange,
  label = "Dataset session",
  hint = "Select an existing dataset session. Search results use the saved session and never re-import the file.",
  disabled = false,
  className,
}: DatasetPickerProps) {
  const [search, setSearch] = useState("");
  const [recent, setRecent] = useState<SessionListItem[]>([]);
  const [searchResults, setSearchResults] = useState<SessionListItem[]>([]);
  const [searchOffset, setSearchOffset] = useState(0);
  const [searchHasMore, setSearchHasMore] = useState(false);
  const [recentLoading, setRecentLoading] = useState(true);
  const [searchLoading, setSearchLoading] = useState(false);
  const [actionSessionId, setActionSessionId] = useState("");
  const [error, setError] = useState("");

  const refreshRecent = useCallback(async (signal?: AbortSignal) => {
    try {
      const sessions = await listDatasetRecents(accessToken, signal);
      if (signal?.aborted) return;
      setRecent(recentDatasetSuggestions(sessions));
      setError("");
    } catch (requestError) {
      if (signal?.aborted || isApiCancelled(requestError)) return;
      setError(pickerError(requestError));
    } finally {
      if (!signal?.aborted) setRecentLoading(false);
    }
  }, [accessToken]);

  useEffect(() => {
    if (!accessToken) {
      setRecent([]);
      setRecentLoading(false);
      return;
    }
    const controller = new AbortController();
    setRecentLoading(true);
    void refreshRecent(controller.signal);
    return () => controller.abort();
  }, [refreshRecent]);

  useEffect(() => {
    const query = search.trim();
    if (!accessToken || !query) {
      setSearchResults([]);
      setSearchOffset(0);
      setSearchHasMore(false);
      setSearchLoading(false);
      return;
    }

    const controller = new AbortController();
    setSearchLoading(true);
    void searchDatasetSessions(accessToken, query, SEARCH_PAGE_SIZE, 0, controller.signal)
      .then((sessions) => {
        if (controller.signal.aborted) return;
        setSearchResults(uniqueDatasetSessions(filterDatasetPickerResults(sessions, query)));
        setSearchOffset(sessions.length);
        setSearchHasMore(sessions.length === SEARCH_PAGE_SIZE);
        setError("");
      })
      .catch((requestError: unknown) => {
        if (controller.signal.aborted || isApiCancelled(requestError)) return;
        setSearchResults([]);
        setSearchOffset(0);
        setSearchHasMore(false);
        setError(pickerError(requestError));
      })
      .finally(() => {
        if (!controller.signal.aborted) setSearchLoading(false);
      });
    return () => controller.abort();
  }, [accessToken, search]);

  const displayedSessions = useMemo(() => {
    const source = search.trim() ? searchResults : recent;
    const current = selectedSession && selectedSession.id === value ? [selectedSession] : [];
    return uniqueDatasetSessions([...current, ...source]);
  }, [recent, search, searchResults, selectedSession, value]);

  async function selectSession(session: SessionListItem) {
    if (!accessToken || disabled || actionSessionId || !isNewDatasetSelection(value, session.id)) return;
    setActionSessionId(session.id);
    setError("");
    try {
      const used = await useDatasetSession(accessToken, session.id);
      onChange(used);
      await refreshRecent();
    } catch (requestError) {
      if (!isApiCancelled(requestError)) setError(pickerError(requestError));
    } finally {
      setActionSessionId("");
    }
  }

  async function dismissSession(session: SessionListItem) {
    if (!accessToken || disabled || actionSessionId) return;
    const confirmed = window.confirm(
      `Remove “${session.name}” from recent dataset suggestions? The dataset session and its history will remain available.`,
    );
    if (!confirmed) return;

    setActionSessionId(session.id);
    setError("");
    try {
      const result = await dismissDatasetRecent(accessToken, session.id);
      if (result.dismissed) setRecent((current) => removeDatasetSuggestion(current, session.id));
      await refreshRecent();
    } catch (requestError) {
      if (!isApiCancelled(requestError)) setError(pickerError(requestError));
    } finally {
      setActionSessionId("");
    }
  }

  async function loadMoreSearchResults() {
    const query = search.trim();
    if (!accessToken || !query || searchLoading || !searchHasMore || actionSessionId) return;
    setSearchLoading(true);
    try {
      const sessions = await searchDatasetSessions(accessToken, query, SEARCH_PAGE_SIZE, searchOffset);
      setSearchResults((current) => uniqueDatasetSessions(
        filterDatasetPickerResults([...current, ...sessions], query),
      ));
      setSearchOffset((current) => current + sessions.length);
      setSearchHasMore(sessions.length === SEARCH_PAGE_SIZE);
    } catch (requestError) {
      if (!isApiCancelled(requestError)) setError(pickerError(requestError));
    } finally {
      setSearchLoading(false);
    }
  }

  const loading = search.trim() ? searchLoading : recentLoading;

  return (
    <div className={`dataset-picker${className ? ` ${className}` : ""}`}>
      <TextInput
        label={label}
        hint={hint}
        type="search"
        value={search}
        disabled={disabled || Boolean(actionSessionId)}
        onChange={(event) => setSearch(event.currentTarget.value)}
        placeholder="Search all owned datasets"
      />
      {error && <Alert tone="error" title="Dataset picker unavailable">{error}</Alert>}
      <div className="dataset-picker-list-heading">
        <span className="section-overline">{search.trim() ? "SEARCH RESULTS" : "RECENT DATASETS"}</span>
        {!search.trim() && <span className="field-hint">Up to five most recently used</span>}
      </div>
      {loading ? (
        <p className="dataset-picker-empty">Loading dataset sessions…</p>
      ) : displayedSessions.length === 0 ? (
        <p className="dataset-picker-empty">{search.trim() ? "No owned dataset sessions match this search." : "No recently used dataset sessions yet."}</p>
      ) : (
        <ul className="dataset-picker-list">
          {displayedSessions.map((session) => {
            const isSelected = session.id === value;
            const isBusy = actionSessionId === session.id;
            const canDismiss = !search.trim() && recent.some((item) => item.id === session.id);
            return (
              <li key={session.id} className="dataset-picker-item">
                <Button
                  type="button"
                  variant={isSelected ? "secondary" : "outline"}
                  size="compact"
                  disabled={disabled || Boolean(actionSessionId)}
                  loading={isBusy}
                  aria-pressed={isSelected}
                  onClick={() => { void selectSession(session); }}
                >
                  <span className="dataset-picker-item-copy"><strong>{session.name}</strong><small>{sessionStatusLabel(session)}</small></span>
                </Button>
                {canDismiss && <Button type="button" variant="ghost" size="compact" disabled={disabled || Boolean(actionSessionId)} onClick={() => { void dismissSession(session); }}>Remove</Button>}
              </li>
            );
          })}
        </ul>
      )}
      {search.trim() && searchHasMore && (
        <Button type="button" variant="ghost" size="compact" loading={searchLoading} disabled={disabled || Boolean(actionSessionId)} onClick={() => { void loadMoreSearchResults(); }}>
          Load more matching datasets
        </Button>
      )}
      {selectedSession && selectedSession.id === value && !displayedSessions.some((session) => session.id === value) && (
        <p className="dataset-picker-current">Current session: {selectedSession.name}</p>
      )}
    </div>
  );
}
