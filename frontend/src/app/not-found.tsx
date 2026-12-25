import Link from "next/link";

export default function NotFound() {
  return (
    <main className="app-page-content" style={{ padding: "48px 24px", maxWidth: 640, margin: "0 auto" }}>
      <h1>Page not found</h1>
      <p>The page you requested does not exist or was moved.</p>
      <Link className="button" href="/">
        Back to Melyron
      </Link>
    </main>
  );
}
