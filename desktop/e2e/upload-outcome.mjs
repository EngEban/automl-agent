// Upload outcome oracle for the Windows UI E2E.
//
// The upload dialog saves its pending-retry operation BEFORE the
// request starts, so "Saved upload retry" / "Retry dataset upload"
// are visible while a first upload is still in flight. Treating
// that label as a terminal error made the E2E fail immediately on
// a loaded runner while the upload was actually progressing
// (PR #68 Desktop run). Only the terminal error alert counts.

export function uploadOutcomeFromText(text) {
  if (/Dataset session created/.test(text)) return "success";
  if (/Uploading dataset|Processing dataset|File sent/.test(text)) {
    return null;
  }
  if (/could not confirm|Upload status/.test(text)) {
    return `error: ${text.slice(0, 2000)}`;
  }
  return null;
}
