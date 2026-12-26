"use client";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <main className="app-page-content" role="alert" style={{ padding: "48px 24px", maxWidth: 640, margin: "0 auto" }}>
      <h1>Something went wrong</h1>
      <p>Your data is safe. This view failed to load; retrying usually fixes it.</p>
      {error.digest && <p>Support reference: <code>{error.digest}</code></p>}
      <button type="button" className="button" onClick={() => reset()}>
        Try again
      </button>
    </main>
  );
}
