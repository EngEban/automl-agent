/* eslint-disable @next/next/no-page-custom-font -- The App Router root layout loads these fonts for every route. */
import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { AuthProvider } from "@/features/auth/auth-provider";
import { NeuralBackground } from "@/components/layout/neural-background";
import { ThemeProvider } from "@/features/theme/theme-provider";
import { THEME_BOOTSTRAP_SCRIPT } from "@/features/theme/theme-preference";
import "./globals.css";
import "./dashboard-visuals.css";

export const metadata: Metadata = {
  title: {
    default: "Melyron — From Data to Intelligence",
    template: "%s · Melyron",
  },
  description: "A thoughtful workspace for dataset exploration, model evaluation, and reliable analysis runs.",
  applicationName: "Melyron",
};

export const viewport: Viewport = {
  themeColor: "#0A0A09",
  colorScheme: "light dark",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en" data-theme="dark" data-scroll-behavior="smooth" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_BOOTSTRAP_SCRIPT }} />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&display=swap" />
        <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700;800&family=Geist+Mono:wght@500;600&display=swap" />
      </head>
      <body className="min-h-screen bg-workspace font-sans text-ink antialiased">
        <ThemeProvider>
          <NeuralBackground />
          <a className="skip-link" href="#main-content">Skip to main content</a><AuthProvider><div id="main-content" tabIndex={-1}>{children}</div></AuthProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
