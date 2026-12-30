import type { MetadataRoute } from "next";

// Required for the desktop static export; harmless on the web.
export const dynamic = "force-static";

// FE-11: public pages may be indexed; the authenticated workspace
// and auth routes must not be crawled.
export default function robots(): MetadataRoute.Robots {
  return {
    rules: {
      userAgent: "*",
      allow: "/",
      disallow: ["/workspace/", "/login", "/register", "/design-preview"],
    },
  };
}
