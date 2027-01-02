/**
 * Lifecycle-safe object URLs for authenticated image previews.
 *
 * The previous inline effect created object URLs inside
 * `Promise.all` and revoked only the URLs that existed when the
 * cleanup ran. A download still in flight at unmount (or at a
 * session switch) created its URL *after* cleanup, so it was
 * never revoked — one leaked blob per preview per navigation,
 * and the fetch itself was never aborted.
 *
 * This loader owns the whole lifecycle: it aborts in-flight
 * downloads on dispose, never creates a URL for a result that
 * arrives after dispose (revoking immediately if creation raced
 * disposal), and revokes every live URL exactly once.
 */
export interface PreviewUrlDeps<T> {
  fetchBlob: (item: T, signal: AbortSignal) => Promise<Blob>;
  createObjectURL?: (blob: Blob) => string;
  revokeObjectURL?: (url: string) => void;
}

export interface PreviewUrls<T> {
  /** Resolves to the previews that loaded before disposal. */
  load: () => Promise<Array<{ item: T; url: string }>>;
  /** Abort in-flight downloads and revoke every live URL. */
  dispose: () => void;
  /** URLs currently alive (for tests/diagnostics). */
  liveUrls: () => string[];
}

export function createPreviewUrls<T>(
  items: readonly T[],
  deps: PreviewUrlDeps<T>,
): PreviewUrls<T> {
  const create = deps.createObjectURL ?? ((blob: Blob) => URL.createObjectURL(blob));
  const revoke = deps.revokeObjectURL ?? ((url: string) => URL.revokeObjectURL(url));
  const controller = new AbortController();
  const live = new Set<string>();
  let disposed = false;

  const revokeOnce = (url: string) => {
    if (live.delete(url)) revoke(url);
  };

  return {
    async load() {
      const settled = await Promise.all(
        items.map(async (item) => {
          try {
            const blob = await deps.fetchBlob(item, controller.signal);
            if (disposed) return null;
            const url = create(blob);
            if (disposed) {
              revoke(url);
              return null;
            }
            live.add(url);
            return { item, url };
          } catch {
            return null;
          }
        }),
      );
      if (disposed) {
        for (const entry of settled) {
          if (entry) revokeOnce(entry.url);
        }
        return [];
      }
      return settled.filter(
        (entry): entry is { item: T; url: string } => entry !== null,
      );
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      controller.abort();
      for (const url of [...live]) revokeOnce(url);
    },
    liveUrls() {
      return [...live];
    },
  };
}
