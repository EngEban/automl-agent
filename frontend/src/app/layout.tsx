import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { Bricolage_Grotesque, Geist, Geist_Mono, IBM_Plex_Sans_Arabic } from "next/font/google";
import { AuthProvider } from "@/features/auth/auth-provider";
import { NeuralBackground } from "@/components/layout/neural-background";
import { ThemeProvider } from "@/features/theme/theme-provider";
import { THEME_BOOTSTRAP_SCRIPT } from "@/features/theme/theme-preference";
import { LocaleProvider, SkipLink } from "@/features/i18n/locale-provider";
import { LOCALE_BOOTSTRAP_SCRIPT } from "@/features/i18n/locale";
import "./globals.css";

// PUX-26: fonts are self-hosted through next/font (fetched at build
// time, served from our origin at runtime) instead of a Google CDN
// request on every load. IBM Plex Sans Arabic covers the Arabic UI.
// FRESH-F6: only the primary sans is preloaded. Display/mono/Arabic
// load on demand (swap) instead of competing with first paint on
// every route, including ones that never render them.
const displayFont = Bricolage_Grotesque({
  subsets: ["latin"],
  weight: ["700", "800"],
  variable: "--font-display-loaded",
  display: "swap",
  preload: false,
});
const sansFont = Geist({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700", "800"],
  variable: "--font-sans-loaded",
  display: "swap",
});
const monoFont = Geist_Mono({
  subsets: ["latin"],
  weight: ["500", "600"],
  variable: "--font-mono-loaded",
  display: "swap",
  preload: false,
});
const arabicFont = IBM_Plex_Sans_Arabic({
  subsets: ["arabic"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-arabic-loaded",
  display: "swap",
  preload: false,
});

export const metadata: Metadata = {
  title: {
    default: "Melyron — From Data to Intelligence",
    template: "%s · Melyron",
  },
  description:
    "Tabular and image-classification AutoML: import a table or an image ZIP, train with Standard AutoML (no AI key needed), compare models, and predict.",
  applicationName: "Melyron",
  // FE-11: basic social/robots metadata. No metadataBase is set
  // because the deployment origin is not fixed in code; relative
  // OG image URLs resolve against the serving origin.
  openGraph: {
    type: "website",
    siteName: "Melyron",
    title: "Melyron — From Data to Intelligence",
    description:
      "Tabular and image-classification AutoML: import a table or an image ZIP, train with Standard AutoML (no AI key needed), compare models, and predict.",
    images: [{ url: "/images/og-melyron.png", width: 1200, height: 630, type: "image/png" }],
  },
  twitter: {
    card: "summary_large_image",
    title: "Melyron — From Data to Intelligence",
    description:
      "Tabular and image-classification AutoML with Standard AutoML, model comparison, and prediction.",
    images: ["/images/og-melyron.png"],
  },
  robots: { index: true, follow: true },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#F3F1EA" },
    { media: "(prefers-color-scheme: dark)", color: "#0A0A09" },
  ],
  colorScheme: "light dark",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html
      lang="en"
      dir="ltr"
      data-theme="system"
      data-scroll-behavior="smooth"
      suppressHydrationWarning
      className={`${displayFont.variable} ${sansFont.variable} ${monoFont.variable} ${arabicFont.variable}`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOTSTRAP_SCRIPT }} />
        <script dangerouslySetInnerHTML={{ __html: LOCALE_BOOTSTRAP_SCRIPT }} />
      </head>
      <body className="min-h-screen bg-workspace font-sans text-ink antialiased">
        <ThemeProvider>
          <LocaleProvider>
            <NeuralBackground />
            <SkipLink />
            <AuthProvider>
              <div id="main-content" tabIndex={-1}>{children}</div>
            </AuthProvider>
          </LocaleProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
