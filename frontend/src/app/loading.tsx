export default function Loading() {
  return (
    <main className="app-page-content" aria-busy="true" aria-live="polite" style={{ padding: "48px 24px", maxWidth: 960, margin: "0 auto" }}>
      <p>Loading Melyron…</p>
      <span className="skeleton" style={{ height: 28, marginBottom: 16 }} />
      <span className="skeleton" style={{ height: 180 }} />
    </main>
  );
}
