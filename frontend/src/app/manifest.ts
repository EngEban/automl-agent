import type { MetadataRoute } from "next";

// Required for the desktop static export; harmless on the web.
export const dynamic = "force-static";

// FE-11: basic installable-app manifest using the existing brand
// mark. Colors are the Carbon & Citrus canvas/carbon tokens.
export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Melyron — From Data to Intelligence",
    short_name: "Melyron",
    description:
      "Tabular and image-classification AutoML: import, train with Standard AutoML, compare models, and predict.",
    start_url: "/workspace",
    display: "standalone",
    background_color: "#0A0A09",
    theme_color: "#0A0A09",
    icons: [
      {
        src: "/assets/brand/icon-192.png",
        sizes: "192x192",
        type: "image/png",
        purpose: "any",
      },
      {
        src: "/assets/brand/icon-512.png",
        sizes: "512x512",
        type: "image/png",
        purpose: "any",
      },
      {
        src: "/assets/brand/icon-maskable-512.png",
        sizes: "512x512",
        type: "image/png",
        purpose: "maskable",
      },
      {
        src: "/assets/brand/brand-mark.svg",
        sizes: "any",
        type: "image/svg+xml",
        purpose: "any",
      },
    ],
  };
}
