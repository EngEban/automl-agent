"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Alert } from "@/components/ui/feedback";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { TextInput } from "@/components/ui/form-controls";
import { ApiError, isApiCancelled } from "@/lib/api/client";
import type { SessionListItem } from "@/types/api";
import {
  dismissDatasetRecent,
  listDatasetRecents,
  searchDatasetSessions,
  recordDatasetSessionUse,
} from "./dataset-picker-api";
import {
  filterDatasetPickerResults,
  isNewDatasetSelection,
  recentDatasetSuggestions,
  removeDatasetSuggestion,
  uniqueDatasetSessions,
} from "./dataset-picker-state";

const SEARCH_PAGE_SIZE = 50;

type RecentState =
  | { token: string; state: "ready"; sessions: SessionListItem[] }
  | { token: string; state: "error" | "cancelled"; sessions: SessionListItem[] };

interface SearchPageState {
  token: string;
  query: string;
  results: SessionListItem[];
  offset: number;
  hasMore: boolean;
  loadingMore: boolean;
}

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
  const [recentState, setRecentState] = useState<RecentState | null>(null);
  const [searchPageState, setSearchPageState] = useState<SearchPageState | null>(null);
  const [actionSessionId, setActionSessionId] = useState("");
  const [error, setError] = useState("");
  const [dismissTarget, setDismissTarget] = useState<SessionListItem | null>(null);
  const [debouncedSearch, setDebouncedSearch] = useState("");
  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedSearch(search.trim()), 250);
    return () => window.clearTimeout(timer);
  }, [search]);
  const searchQuery = debouncedSearch;
  const currentRecentState = recentState?.token === accessToken ? recentState : null;
  const recent = useMemo(() => currentRecentState?.sessions ?? [], [currentRecentState]);
  const recentLoading = Boolean(accessToken) && currentRecentState === null;
  const currentSearchPage = searchPageState?.token === accessToken && searchPageState.query === searchQuery
    ? searchPageState
    : null;
  const searchResults = useMemo(() => currentSearchPage?.results ?? [], [currentSearchPage]);
  const searchOffset = currentSearchPage?.offset ?? 0;
  const searchHasMore = currentSearchPage?.hasMore ?? false;
  const searchLoading = Boolean(accessToken && searchQuery)
    && (currentSearchPage === null || currentSearchPage.loadingMore);

  const refreshRecent = useCallback(async (signal?: AbortSignal) => {
    try {
      const sessions = await listDatasetRecents(accessToken, signal);
      if (signal?.aborted) return;
      setRecentState({ token: accessToken, state: "ready", sessions: recentDatasetSuggestions(sessions) });
      setError("");
    } catch (requestError) {
      if (signal?.aborted) return;
      if (isApiCancelled(requestError)) {
        setRecentState({ token: accessToken, state: "cancelled", sessions: [] });
        return;
      }
      setRecentState({ token: accessToken, state: "error", sessions: [] });
      setError(pickerError(requestError));
    }
  }, [accessToken]);

  useEffect(() => {
    if (!accessToken) return;
    const controller = new AbortController();
    listDatasetRecents(accessToken, controller.signal)
      .then((sessions) => {
        if (controller.signal.aborted) return;
        setRecentState({ token: accessToken, state: "ready", sessions: recentDatasetSuggestions(sessions) });
        setError("");
      })
      .catch((requestError: unknown) => {
        if (controller.signal.aborted) return;
        if (isApiCancelled(requestError)) {
          setRecentState({ token: accessToken, state: "cancelled", sessions: [] });
          return;
        }
        setRecentState({ token: accessToken, state: "error", sessions: [] });
        setError(pickerError(requestError));
      });
    return () => controller.abort();
  }, [accessToken]);

  useEffect(() => {
    if (!accessToken || !searchQuery) return;

    const controller = new AbortController();
    void searchDatasetSessions(accessToken, searchQuery, SEARCH_PAGE_SIZE, 0, controller.signal)
      .then((sessions) => {
        if (controller.signal.aborted) return;
        setSearchPageState({
          token: accessToken,
          query: searchQuery,
          results: uniqueDatasetSessions(filterDatasetPickerResults(sessions, searchQuery)),
          offset: sessions.length,
          hasMore: sessions.length === SEARCH_PAGE_SIZE,
          loadingMore: false,
        });
        setError("");
      })
      .catch((requestError: unknown) => {
        if (controller.signal.aborted) return;
        setSearchPageState({
          token: accessToken,
          query: searchQuery,
          results: [],
          offset: 0,
          hasMore: false,
          loadingMore: false,
        });
        if (isApiCancelled(requestError)) return;
        setError(pickerError(requestError));
      });
    return () => controller.abort();
  }, [accessToken, searchQuery]);

  const displayedSessions = useMemo(() => {
    const source = searchQuery ? searchResults : recent;
    const current = selectedSession && selectedSession.id === value ? [selectedSession] : [];
    return uniqueDatasetSessions([...current, ...source]);
  }, [recent, searchQuery, searchResults, selectedSession, value]);

  async function selectSession(session: SessionListItem) {
    if (!accessToken || disabled || actionSessionId || !isNewDatasetSelection(value, session.id)) return;
    setActionSessionId(session.id);
    setError("");
    try {
      const used = await recordDatasetSessionUse(accessToken, session.id);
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

    setActionSessionId(session.id);
    setError("");
    try {
      const result = await dismissDatasetRecent(accessToken, session.id);
      if (result.dismissed) {
        setRecentState((current) => current?.token === accessToken && current.state === "ready"
          ? { ...current, sessions: removeDatasetSuggestion(current.sessions, session.id) }
          : current);
      }
      await refreshRecent();
    } catch (requestError) {
      if (!isApiCancelled(requestError)) setError(pickerError(requestError));
    } finally {
      setActionSessionId("");
    }
  }

  async function loadMoreSearchResults() {
    const query = searchQuery;
    if (!accessToken || !query || searchLoading || !searchHasMore || actionSessionId) return;
    const requestToken = accessToken;
    setSearchPageState((current) => current?.token === requestToken && current.query === query
      ? { ...current, loadingMore: true }
      : current);
    try {
      const sessions = await searchDatasetSessions(accessToken, query, SEARCH_PAGE_SIZE, searchOffset);
      setSearchPageState((current) => current?.token === requestToken && current.query === query
        ? {
          ...current,
          results: uniqueDatasetSessions(filterDatasetPickerResults([...current.results, ...sessions], query)),
          offset: current.offset + sessions.length,
          hasMore: sessions.length === SEARCH_PAGE_SIZE,
          loadingMore: false,
        }
        : current);
    } catch (requestError) {
      if (!isApiCancelled(requestError)) setError(pickerError(requestError));
    } finally {
      setSearchPageState((current) => current?.token === requestToken && current.query === query
        ? { ...current, loadingMore: false }
        : current);
    }
  }

  const loading = searchQuery ? searchLoading : recentLoading;

  return (
    <div className={`dataset-picker${className ? ` ${className}` : ""}`}>
      <TextInput
        label={label}
        hint={hint}
        type="search"
        maxLength={100}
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
                {canDismiss && <Button type="button" variant="ghost" size="compact" disabled={disabled || Boolean(actionSessionId)} onClick={() => setDismissTarget(session)}>Remove</Button>}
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
      <ConfirmDialog
        open={dismissTarget !== null}
        title={dismissTarget ? `Remove “${dismissTarget.name}” from suggestions?` : ""}
        confirmLabel="Remove suggestion"
        busy={Boolean(actionSessionId)}
        onClose={() => setDismissTarget(null)}
        onConfirm={() => {
          if (!dismissTarget) return;
          const target = dismissTarget;
          setDismissTarget(null);
          void dismissSession(target);
        }}
      >
        <p>Only the recent-suggestion entry is removed. The dataset session, its runs, and its history remain available.</p>
      </ConfirmDialog>
    </div>
  );
}
