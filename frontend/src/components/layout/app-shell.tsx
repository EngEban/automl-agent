"use client";

import { useEffect, useRef, useState, useSyncExternalStore, type KeyboardEvent as ReactKeyboardEvent, type RefObject } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import {
  Activity, Boxes, ChartNoAxesCombined, ChevronRight, Command, FlaskConical,
  FolderKanban, LayoutDashboard, Menu, PanelLeftClose,
  Cpu, Monitor, Moon, ShieldCheck, Sparkles, Sun, X,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { BrandMark } from "@/components/shared/brand-mark";
import { useAuth } from "@/features/auth/auth-provider";
import type { ThemePreference } from "@/features/theme/theme-preference";
import { useTheme } from "@/features/theme/theme-provider";
import { isNavigationItemActive, navigationGroups, type NavigationItemKey } from "@/components/layout/navigation";
import { LanguageSwitcher, useLocale } from "@/features/i18n/locale-provider";
import type { TranslationKey } from "@/features/i18n/locale";
import { GlobalSearch } from "@/features/search/global-search";
import { elementDirection, nextRadioIndex } from "@/components/ui/radio-group";
import { useDismissibleDetails } from "@/components/ui/use-dismissible-details";
import { listRunHistory } from "@/features/runs/runs-history-api";
import { APP_RELEASE_LABEL } from "@/lib/app-version";
import { desktopApiBaseUrl, isDesktopRuntime, workerHealthNotice } from "@/lib/runtime";
import { apiRequest } from "@/lib/api/client";
import type { UserRead } from "@/types/api";

interface NavigationItem {
  label: string;
  icon: LucideIcon;
  href: string;
  active?: boolean;
  badge?: number;
}

const navigationIcons: Record<NavigationItemKey, LucideIcon> = {
  overview: LayoutDashboard,
  datasets: FolderKanban,
  "agent-workspace": Sparkles,
  "results-reports": ChartNoAxesCombined,
  models: Boxes,
  runs: Activity,
  playground: FlaskConical,
  "account-settings": ShieldCheck,
  "ai-providers": Cpu,
};

export function SidebarNavItem({ item, collapsed = false, onNavigate }: { item: NavigationItem; collapsed?: boolean; onNavigate?: () => void }) {
  const { t } = useLocale();
  const Icon = item.icon;
  const className = cn("sidebar-item", item.active && "sidebar-item-active", collapsed && "sidebar-item-collapsed");
  return <Link className={className} href={item.href} onClick={onNavigate} aria-label={collapsed ? item.label : undefined} aria-current={item.active ? "page" : undefined} title={collapsed ? item.label : undefined}>
    <Icon size={18} strokeWidth={1.8} aria-hidden="true" /><span>{item.label}</span>
    {item.badge ? <span className="sidebar-badge" aria-label={`${item.badge} ${t("shell.activeBadge")}`}>{item.badge}</span> : null}
  </Link>;
}

function WorkspaceSidebar({ collapsed, onToggle, onNavigate, activeItem, homeHref, sidebarRef, activeRuns }: { collapsed: boolean; onToggle: () => void; onNavigate: () => void; activeItem?: string; homeHref: string; sidebarRef: RefObject<HTMLElement | null>; activeRuns: number }) {
  const { t } = useLocale();
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  const navigationRef = useRef<HTMLElement>(null);
  const markerRef = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const navigation = navigationRef.current;
    const marker = markerRef.current;
    if (!navigation || !marker) return;
    const positionMarker = () => {
      const active = navigation.querySelector<HTMLElement>('[aria-current="page"]');
      marker.style.visibility = active ? "visible" : "hidden";
      if (active) {
        const bounds = active.getBoundingClientRect();
        marker.style.transform = `translateY(${bounds.top - navigation.getBoundingClientRect().top + navigation.scrollTop}px)`;
        marker.style.height = bounds.height + "px";
      }
    };
    positionMarker();
    const observer = new ResizeObserver(positionMarker);
    observer.observe(navigation);
    window.addEventListener("resize", positionMarker);
    return () => { observer.disconnect(); window.removeEventListener("resize", positionMarker); };
  }, [activeItem, collapsed]);
  return (
    <aside id="app-sidebar" ref={sidebarRef} className={cn("app-sidebar", collapsed && "is-collapsed")} aria-label={t("shell.appNavigation")}>
      <div className="sidebar-brand-row">
        <Link className="sidebar-brand" href={homeHref} onClick={onNavigate}>
          <BrandMark compact={collapsed} />
          {collapsed && <span className="sr-only">Melyron</span>}
        </Link>
        <button className="icon-button sidebar-collapse" type="button" aria-label={collapsed ? t("shell.expandSidebar") : t("shell.collapseSidebar")} aria-expanded={!collapsed} onClick={onToggle}>
          {collapsed ? <ChevronRight size={17} /> : <PanelLeftClose size={17} />}
        </button>
      </div>
      <div className="workspace-switcher">
        <span className="workspace-avatar"><Command size={16} aria-hidden="true" /></span>
        <span className="workspace-copy"><strong>{t("shell.workspace")}</strong><small>{t("shell.personal")}</small></span>
      </div>
      <nav ref={navigationRef} className="sidebar-navigation" aria-label={t("shell.primaryNavigation")}>
        <span ref={markerRef} className="sidebar-active-marker" aria-hidden="true" />
        {navigationGroups.map((group) => (
          <div className="sidebar-group" key={group.label}>
            <p className="sidebar-group-label">{t(group.labelKey as TranslationKey)}</p>
            {group.items.filter((item) => !onDesktop || item.key !== "account-settings").map((item) => <SidebarNavItem key={item.key} item={{ ...item, label: t(item.labelKey as TranslationKey), icon: navigationIcons[item.key], active: isNavigationItemActive(item.label, activeItem), badge: item.key === "runs" ? activeRuns : undefined }} collapsed={collapsed} onNavigate={onNavigate} />)}
          </div>
        ))}
      </nav>
      <div className="sidebar-footer">
        <div className="sidebar-build-note"><span>{APP_RELEASE_LABEL}</span></div>
      </div>
    </aside>
  );
}

export interface BreadcrumbItem {
  label: string;
  href?: string;
}

export function Breadcrumbs({ items }: { items: BreadcrumbItem[] }) {
  const { t } = useLocale();
  return (
    <nav className="breadcrumbs" aria-label={t("shell.breadcrumb")}>
      <ol>
        {items.map((item, index) => (
          <li key={`${item.label}-${index}`}>
            {index > 0 && <ChevronRight size={13} aria-hidden="true" />}
            {item.href && index < items.length - 1
              ? <Link href={item.href} dir="auto" className="bidi-isolate">{item.label}</Link>
              : <span dir="auto" className="bidi-isolate" aria-current={index === items.length - 1 ? "page" : undefined}>{item.label}</span>}
          </li>
        ))}
      </ol>
    </nav>
  );
}

const themeOptions: Array<{ value: ThemePreference; labelKey: TranslationKey; icon: typeof Sun }> = [
  { value: "light", labelKey: "shell.light", icon: Sun },
  { value: "dark", labelKey: "shell.dark", icon: Moon },
  { value: "system", labelKey: "shell.system", icon: Monitor },
];

function ThemeSelector() {
  const { preference, setPreference } = useTheme();
  const { t } = useLocale();
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);

  // FE-13: roving tabindex + arrow/Home/End selection, RTL-aware.
  function onKeyDown(event: ReactKeyboardEvent<HTMLButtonElement>, index: number) {
    const next = nextRadioIndex(
      event.key, index, themeOptions.length, elementDirection(event.currentTarget),
    );
    if (next < 0) return;
    event.preventDefault();
    setPreference(themeOptions[next].value);
    optionRefs.current[next]?.focus();
  }

  return (
    <fieldset className="theme-selector">
      <legend>{t("shell.appearance")}</legend>
      <div className="theme-options" role="radiogroup" aria-label={t("shell.themePreference")}>
        {themeOptions.map(({ value, labelKey, icon: Icon }, index) => (
          <button
            key={value}
            ref={(node) => { optionRefs.current[index] = node; }}
            className="theme-option"
            type="button"
            role="radio"
            aria-checked={preference === value}
            tabIndex={preference === value ? 0 : -1}
            onClick={() => setPreference(value)}
            onKeyDown={(event) => onKeyDown(event, index)}
          >
            <Icon size={14} strokeWidth={1.8} aria-hidden="true" />
            <span>{t(labelKey)}</span>
          </button>
        ))}
      </div>
    </fieldset>
  );
}

function UserMenu() {
  const router = useRouter();
  const { t } = useLocale();
  const { isAuthenticated, user, logout } = useAuth();
  const [logoutError, setLogoutError] = useState("");
  const menuRef = useRef<HTMLDetailsElement | null>(null);
  useDismissibleDetails(menuRef);
  const onDesktop = useSyncExternalStore(
    () => () => undefined,
    () => isDesktopRuntime(),
    () => false,
  );
  const desktopName = user?.display_name?.trim() ? user.display_name : null;
  const accountLabel = onDesktop ? (desktopName ?? "Local user") : (user?.email ?? t("shell.guest"));
  // First code point, not first UTF-16 unit: an emoji-led name
  // would otherwise render a lone surrogate in the avatar.
  const avatarLabel = [...((onDesktop ? desktopName : user?.email) ?? "A")][0]?.toUpperCase() ?? "A";

  async function handleAccountAction() {
    if (isAuthenticated) {
      setLogoutError("");
      const revoked = await logout();
      if (revoked) {
        router.replace("/login");
      } else {
        setLogoutError(t("shell.logoutFailed"));
      }
      return;
    }
    router.push("/login");
  }

  return (
    <details className="user-menu" ref={menuRef}>
      {/* FE-14: the accessible name identifies whose menu this is. */}
      <summary className="user-menu-trigger" aria-label={`${t("shell.openMenu")} (${accountLabel})`}>
        <span className="user-avatar" aria-hidden="true">{avatarLabel}</span>
        <span className="user-menu-copy"><strong>{onDesktop ? "Local workspace" : isAuthenticated ? t("shell.account") : t("shell.guest")}</strong><small dir="auto" className="bidi-isolate">{accountLabel}</small></span>
        <ChevronRight className="user-menu-chevron" size={15} aria-hidden="true" />
      </summary>
      <div className="user-menu-panel">
        <p>{onDesktop ? "Signed in locally on this computer — no account or password needed." : isAuthenticated ? <span dir="auto" className="bidi-isolate">{accountLabel}</span> : t("shell.signInPrompt")}</p>
        {logoutError && <p role="alert">{logoutError}</p>}
        {isAuthenticated && (
          <nav className="user-menu-links" aria-label={onDesktop ? "Workspace" : t("shell.account")}>
            {!onDesktop && <Link href="/workspace/settings/account">{t("nav.account")}</Link>}
            {onDesktop && (
              <button
                type="button"
                onClick={() => {
                  if (menuRef.current) menuRef.current.open = false;
                  window.dispatchEvent(new Event(DESKTOP_RENAME_EVENT));
                }}
              >
                Change name
              </button>
            )}
            <Link href="/workspace/settings/ai-providers">{t("nav.providers")}</Link>
            <Link href="/support">{t("nav.feedback")}</Link>
          </nav>
        )}
        <ThemeSelector />
        <LanguageSwitcher />
        {!onDesktop && <button type="button" onClick={handleAccountAction}>{isAuthenticated ? t("shell.signOut") : t("shell.signIn")}</button>}
      </div>
    </details>
  );
}

const DESKTOP_RENAME_EVENT = "melyron:rename-desktop-user";

function DesktopNamePrompt() {
  const { user, accessToken, replaceUser } = useAuth();
  const [name, setName] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [renaming, setRenaming] = useState(false);
  const onDesktop = useSyncExternalStore(() => () => undefined, () => isDesktopRuntime(), () => false);
  const currentName = user?.display_name?.trim() ? user.display_name : null;
  // Rename path: the user menu asks for the prompt again; without
  // this a mistyped first-run name could never be changed on
  // desktop (there is no account settings page there).
  useEffect(() => {
    if (!onDesktop) return;
    const open = () => {
      setName(currentName ?? "");
      setError("");
      setRenaming(true);
    };
    window.addEventListener(DESKTOP_RENAME_EVENT, open);
    return () => window.removeEventListener(DESKTOP_RENAME_EVENT, open);
  }, [onDesktop, currentName]);
  // Guards: only on desktop, only with a local session that can
  // actually save (no token = session still restoring; showing a
  // modal whose Start button silently does nothing would trap the
  // user), and only when a name is missing or a rename was asked.
  if (!onDesktop || !user || !accessToken || (currentName && !renaming)) return null;
  async function save() {
    if (saving) return;
    // Mirror the backend rule (collapse whitespace, printable,
    // 1-120 chars) so invalid names fail here with a message
    // instead of a round-trip error.
    const cleaned = name.split(/\s+/).filter(Boolean).join(" ");
    if (!cleaned) {
      setError("Enter your name to continue.");
      return;
    }
    if (cleaned.length > 120 || /[\u0000-\u001f\u007f]/.test(cleaned)) {
      setError("Use at most 120 printable characters.");
      return;
    }
    setSaving(true); setError("");
    try {
      const updated = await apiRequest<UserRead, { display_name: string }>("/auth/me/display-name", {
        method: "PATCH", token: accessToken ?? undefined, body: { display_name: cleaned },
      });
      replaceUser(updated);
      setRenaming(false);
      setName("");
    } catch {
      setError("Could not save your name. Try again.");
    } finally { setSaving(false); }
  }
  function cancelRename() {
    if (saving) return;
    setRenaming(false);
    setName("");
    setError("");
  }
  return (
    <div role="dialog" aria-modal="true" aria-label="Your name" style={{ position: "fixed", inset: 0, zIndex: 1300, display: "grid", placeItems: "center", background: "rgba(10,10,9,.72)", padding: 20 }}>
      <div className="card" style={{ width: "min(420px, 100%)", padding: 28, display: "grid", gap: 14 }}>
        <h2 style={{ margin: 0 }}>{renaming ? "Change your name" : "What should we call you?"}</h2>
        <p style={{ margin: 0 }}>Your workspace and data stay on this computer, saved under your name. No email or password needed.</p>
        <label className="field"><span className="field-label">Your name</span>
          <input className="input" autoFocus maxLength={120} value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") void save(); if (e.key === "Escape" && renaming) cancelRename(); }} placeholder="Your name" />
        </label>
        {error && <p role="alert">{error}</p>}
        <div style={{ display: "flex", gap: 10 }}>
          <button className="button button-primary" type="button" disabled={!name.trim() || saving} onClick={() => void save()}>{saving ? "Saving…" : renaming ? "Save name" : "Start"}</button>
          {renaming && <button className="button button-outline" type="button" disabled={saving} onClick={cancelRename}>Cancel</button>}
        </div>
      </div>
    </div>
  );
}

/**
 * Desktop worker-health banner: a background worker in the
 * supervisor's give-up cooldown used to be visible only in
 * supervisor.log while queued runs waited silently. Polls the
 * sidecar /health worker summary (desktop only, 15s, paused while
 * hidden like the active-runs indicator) and shows the notice from
 * workerHealthNotice; a failed probe shows nothing here — the
 * shell's own backend banner owns sidecar-down states.
 */
function DesktopWorkerHealthBanner() {
  const onDesktop = useSyncExternalStore(() => () => undefined, () => isDesktopRuntime(), () => false);
  const [notice, setNotice] = useState<string | null>(null);
  useEffect(() => {
    if (!onDesktop) return;
    let cancelled = false;
    let inFlight = false;
    const load = async () => {
      // Batch 07: visibility toggles must not stack overlapping
      // probes whose responses can land out of order.
      if (inFlight) return;
      const base = desktopApiBaseUrl();
      if (!base) {
        if (!cancelled) setNotice(null);
        return;
      }
      inFlight = true;
      try {
        const controller = new AbortController();
        const timer = window.setTimeout(() => controller.abort(), 3000);
        const response = await fetch(`${base}/health`, { signal: controller.signal });
        window.clearTimeout(timer);
        if (!response.ok) throw new Error(`health ${response.status}`);
        const payload: unknown = await response.json();
        if (!cancelled) setNotice(workerHealthNotice(payload));
      } catch {
        // Batch 07: a failed probe means the worker state is
        // unknown (backend down/restarting — the shell banner owns
        // that state). Keeping the last worker notice up would
        // claim a specific worker failure that may already have
        // recovered during the restart.
        if (!cancelled) setNotice(null);
      } finally {
        inFlight = false;
      }
    };
    void load();
    let interval: number | null = null;
    const startInterval = () => {
      if (interval === null) interval = window.setInterval(load, 15_000);
    };
    const stopInterval = () => {
      if (interval !== null) {
        window.clearInterval(interval);
        interval = null;
      }
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") {
        stopInterval();
      } else {
        void load();
        startInterval();
      }
    };
    if (document.visibilityState !== "hidden") startInterval();
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      cancelled = true;
      stopInterval();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [onDesktop]);
  if (!onDesktop || !notice) return null;
  return (
    <div className="alert alert-warning" role="alert" style={{ margin: "12px 16px 0" }}>
      <div>
        <strong>Background worker needs attention</strong>
        <p className="alert-message">{notice}</p>
      </div>
    </div>
  );
}

export function Header({
  breadcrumbs,
  mobileOpen,
  onToggleMobileNavigation,
  mobileMenuButtonRef,
}: {
  breadcrumbs: BreadcrumbItem[];
  mobileOpen: boolean;
  onToggleMobileNavigation: () => void;
  mobileMenuButtonRef: RefObject<HTMLButtonElement | null>;
}) {
  const { t } = useLocale();
  return (
    <header className="app-header">
      <button ref={mobileMenuButtonRef} className="icon-button mobile-menu-button" type="button" aria-label={mobileOpen ? t("shell.closeNavigation") : t("shell.openNavigation")} aria-controls="app-sidebar" aria-expanded={mobileOpen} onClick={onToggleMobileNavigation}>
        {mobileOpen ? <X size={19} /> : <Menu size={19} />}
      </button>
      <div className="header-brand-mobile"><BrandMark compact /></div>
      <Breadcrumbs items={breadcrumbs} />
      <div className="header-tools"><GlobalSearch /><UserMenu /></div>
    </header>
  );
}

export function AppShell({
  children,
  title = "Design system",
  eyebrow = "FOUNDATION PREVIEW",
  description = "A shared visual language for the Melyron workspace.",
  breadcrumbs = [{ label: "Workspace", href: "/design-preview" }, { label: "Design system" }],
  activeItem,
  homeHref = "/",
  actions,
  embedded = false,
  hidePageHeader = false,
}: {
  children: ReactNode;
  title?: string;
  eyebrow?: string;
  description?: string;
  breadcrumbs?: BreadcrumbItem[];
  activeItem?: string;
  homeHref?: string;
  actions?: ReactNode;
  embedded?: boolean;
  hidePageHeader?: boolean;
}) {
  const { accessToken } = useAuth();
  const { t } = useLocale();
  const [activeRuns, setActiveRuns] = useState(0);
  useEffect(() => {
    if (!accessToken || embedded) return;
    let cancelled = false;
    const load = async () => {
      try {
        const [running, queued] = await Promise.all([
          listRunHistory(accessToken, { page: 1, pageSize: 1, search: "", status: "running", dateFrom: "", dateTo: "", sortBy: "created_at", sortOrder: "desc" }),
          listRunHistory(accessToken, { page: 1, pageSize: 1, search: "", status: "queued", dateFrom: "", dateTo: "", sortBy: "created_at", sortOrder: "desc" }),
        ]);
        if (!cancelled) setActiveRuns(running.total + queued.total);
      } catch {
        // Indicator only; page-level errors surface elsewhere.
      }
    };
    void load();
    // FE-9: do not poll in hidden tabs; refresh immediately when
    // the tab becomes visible again.
    let interval: number | null = null;
    const startInterval = () => {
      if (interval === null) interval = window.setInterval(load, 30_000);
    };
    const stopInterval = () => {
      if (interval !== null) {
        window.clearInterval(interval);
        interval = null;
      }
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") {
        stopInterval();
      } else {
        void load();
        startInterval();
      }
    };
    if (document.visibilityState !== "hidden") startInterval();
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      cancelled = true;
      stopInterval();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [accessToken, embedded]);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const sidebarRef = useRef<HTMLElement | null>(null);
  const mobileMenuButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!mobileOpen) return;

    document.body.classList.add("mobile-nav-lock");
    const sidebar = sidebarRef.current;
    const returnFocusTarget = mobileMenuButtonRef.current;
    const focusableSelector = "a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1'])";
    const getFocusableElements = () => sidebar ? Array.from(sidebar.querySelectorAll<HTMLElement>(focusableSelector)).filter((element) => element.offsetParent !== null) : [];
    getFocusableElements()[0]?.focus();

    const trapFocusAndCloseOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setMobileOpen(false);
        return;
      }
      if (event.key !== "Tab" || !sidebar) return;

      const focusableElements = getFocusableElements();
      if (focusableElements.length === 0) {
        event.preventDefault();
        return;
      }

      const first = focusableElements[0];
      const last = focusableElements[focusableElements.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener("keydown", trapFocusAndCloseOnEscape);
    return () => {
      document.body.classList.remove("mobile-nav-lock");
      document.removeEventListener("keydown", trapFocusAndCloseOnEscape);
      returnFocusTarget?.focus();
    };
  }, [mobileOpen]);

  if (embedded) return <>{children}</>;

  return (
    <div className={cn("app-frame", collapsed && "sidebar-collapsed", mobileOpen && "mobile-nav-open")}>
      {/* FE-11: the single localized skip link lives in the root
          layout and targets #workspace-content on workspace routes. */}
      <button className="mobile-backdrop" type="button" onClick={() => setMobileOpen(false)} aria-label={t("shell.closeNavigation")} tabIndex={mobileOpen ? 0 : -1} />
      <WorkspaceSidebar activeRuns={activeRuns} sidebarRef={sidebarRef} collapsed={collapsed} onToggle={() => setCollapsed((value) => !value)} onNavigate={() => setMobileOpen(false)} activeItem={activeItem} homeHref={homeHref} />
      <DesktopNamePrompt />
      <div className="app-main-column">
        <Header mobileMenuButtonRef={mobileMenuButtonRef} breadcrumbs={breadcrumbs} mobileOpen={mobileOpen} onToggleMobileNavigation={() => setMobileOpen((value) => !value)} />
        <DesktopWorkerHealthBanner />
        <main id="workspace-content" className="app-page-content" tabIndex={-1}>
          {!hidePageHeader && <PageHeader title={title} eyebrow={eyebrow} description={description} actions={actions} />}
          <div className="app-content-inner">{children}</div>
        </main>
      </div>
    </div>
  );
}

export function PageHeader({
  title,
  eyebrow,
  description,
  actions,
}: {
  title: string;
  eyebrow?: string;
  description?: string;
  actions?: ReactNode;
}) {
  return (
    <div className="page-heading">
      <div>
        {eyebrow && <p className="page-eyebrow">{eyebrow}</p>}
        <h1>{title}</h1>
        {description && <p className="page-description">{description}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </div>
  );
}
