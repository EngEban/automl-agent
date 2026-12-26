"use client";

// PUX-20: copyable support reference under an error, so a Beta user
// can report exactly which request failed without leaking internals.
import { useState } from "react";
import { supportReference } from "@/lib/api/errors";

export function ErrorSupportDetails({ error }: { error: unknown }) {
  const [copied, setCopied] = useState(false);
  const reference = supportReference(error);
  return (
    <p className="error-support">
      <span>Support reference: <code>{reference}</code></span>
      <button
        type="button"
        onClick={() => {
          void navigator.clipboard?.writeText(reference).then(
            () => setCopied(true),
            () => setCopied(false),
          );
        }}
      >
        {copied ? "Copied" : "Copy"}
      </button>
    </p>
  );
}
