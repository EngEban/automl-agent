import type { MetadataRoute } from "next";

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
