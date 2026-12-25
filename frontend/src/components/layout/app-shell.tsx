"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import {
  Activity, Boxes, ChartNoAxesCombined, ChevronRight, Command,
  FolderKanban, LayoutDashboard, Menu, PanelLeftClose,
  Cpu, Monitor, Moon, ShieldCheck, Sparkles, Sun, X,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { BrandMark } from "@/components/shared/brand-mark";
import { useAuth } from "@/features/auth/auth-provider";
import type { ThemePreference } from "@/features/theme/theme-preference";
import { useTheme } from "@/features/theme/theme-provider";
import { isNavigationItemActive, navigationGroups, type NavigationItemKey } from "@/components/layout/navigation";

interface NavigationItem {
  label: string;
  icon: LucideIcon;
  href?: string;
  active?: boolean;
}

const navigationIcons: Record<NavigationItemKey, LucideIcon> = {
  overview: LayoutDashboard,
  datasets: FolderKanban,
  "agent-workspace": Sparkles,
  "results-reports": ChartNoAxesCombined,
  models: Boxes,
  runs: Activity,
  playground: ChartNoAxesCombined,
  "account-settings": ShieldCheck,
  "ai-providers": Cpu,
};

export function SidebarNavItem({ item, collapsed = false, onNavigate }: { item: NavigationItem; collapsed?: boolean; onNavigate?: () => void }) {
  const Icon = item.icon;
  const className = cn("sidebar-item", item.active && "sidebar-item-active", collapsed && "sidebar-item-collapsed");
  const content = <><Icon size={18} strokeWidth={1.8} aria-hidden="true" /><span>{item.label}</span></>;

  if (!item.href) {
    return <button className={cn(className, "sidebar-item-placeholder")} type="button" disabled aria-label={item.label} title={`${item.label} will be available in a later task`}>
      {content}
      <span className="sidebar-soon">Soon</span>
    </button>;
  }

  return <Link className={className} href={item.href} onClick={onNavigate} aria-label={collapsed ? item.label : undefined} aria-current={item.active ? "page" : undefined} title={collapsed ? item.label : undefined}>
    {content}
  </Link>;
}

function WorkspaceSidebar({ collapsed, onToggle, onNavigate, activeItem, homeHref, sidebarRef }: { collapsed: boolean; onToggle: () => void; onNavigate: () => void; activeItem?: string; homeHref: string; sidebarRef: RefObject<HTMLElement | null> }) {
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
    <aside id="app-sidebar" ref={sidebarRef} className={cn("app-sidebar", collapsed && "is-collapsed")} aria-label="Application navigation">
      <div className="sidebar-brand-row">
        <Link className="sidebar-brand" href={homeHref} onClick={onNavigate} aria-label="Melyron home">
          <BrandMark compact={collapsed} />
          {collapsed && <span className="sr-only">Melyron</span>}
        </Link>
        <button className="icon-button sidebar-collapse" type="button" aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} aria-expanded={!collapsed} onClick={onToggle}>
          {collapsed ? <ChevronRight size={17} /> : <PanelLeftClose size={17} />}
        </button>
      </div>
      <div className="workspace-switcher" title="Melyron workspace">
        <span className="workspace-avatar"><Command size={16} aria-hidden="true" /></span>
        <span className="workspace-copy"><strong>Melyron Workspace</strong><small>Personal workspace</small></span>
        <ChevronRight className="workspace-chevron" size={15} aria-hidden="true" />
      </div>
      <nav ref={navigationRef} className="sidebar-navigation" aria-label="Primary navigation">
        <span ref={markerRef} className="sidebar-active-marker" aria-hidden="true" />
        {navigationGroups.map((group) => (
          <div className="sidebar-group" key={group.label}>
            <p className="sidebar-group-label">{group.label}</p>
            {group.items.map((item) => <SidebarNavItem key={item.key} item={{ ...item, icon: navigationIcons[item.key], active: isNavigationItemActive(item.label, activeItem) }} collapsed={collapsed} onNavigate={onNavigate} />)}
          </div>
        ))}
      </nav>
      <div className="sidebar-footer">
        <div className="sidebar-build-note"><span className="sidebar-build-dot" /> <span>Melyron</span></div>
      </div>
    </aside>
  );
}

export interface BreadcrumbItem {
  label: string;
  href?: string;
}

export function Breadcrumbs({ items }: { items: BreadcrumbItem[] }) {
  return (
    <nav className="breadcrumbs" aria-label="Breadcrumb">
      <ol>
        {items.map((item, index) => (
          <li key={`${item.label}-${index}`}>
            {index > 0 && <ChevronRight size={13} aria-hidden="true" />}
            {item.href && index < items.length - 1
              ? <Link href={item.href}>{item.label}</Link>
              : <span aria-current={index === items.length - 1 ? "page" : undefined}>{item.label}</span>}
          </li>
        ))}
      </ol>
    </nav>
  );
}

const themeOptions: Array<{ value: ThemePreference; label: string; icon: typeof Sun }> = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
  { value: "system", label: "System", icon: Monitor },
];

function ThemeSelector() {
  const { preference, setPreference } = useTheme();

  return (
    <fieldset className="theme-selector">
      <legend>Appearance</legend>
      <div className="theme-options" role="radiogroup" aria-label="Theme preference">
        {themeOptions.map(({ value, label, icon: Icon }) => (
          <button
            key={value}
            className="theme-option"
            type="button"
            role="radio"
            aria-checked={preference === value}
            onClick={() => setPreference(value)}
          >
            <Icon size={14} strokeWidth={1.8} aria-hidden="true" />
            <span>{label}</span>
          </button>
        ))}
      </div>
    </fieldset>
  );
}

function UserMenu() {
  const router = useRouter();
  const { isAuthenticated, user, logout } = useAuth();
  const [logoutError, setLogoutError] = useState("");
  const accountLabel = user?.email ?? "Guest";
  const avatarLabel = user?.email.slice(0, 1).toUpperCase() ?? "A";

  async function handleAccountAction() {
    if (isAuthenticated) {
      setLogoutError("");
      const revoked = await logout();
      if (revoked) {
        router.replace("/login");
      } else {
        setLogoutError("Logout could not be confirmed. Check your connection and try again.");
      }
      return;
    }
    router.push("/login");
  }

  return (
    <details className="user-menu">
      <summary className="user-menu-trigger" aria-label="Open account menu">
        <span className="user-avatar" aria-hidden="true">{avatarLabel}</span>
        <span className="user-menu-copy"><strong>{isAuthenticated ? "Account" : "Guest"}</strong><small>{accountLabel}</small></span>
        <ChevronRight className="user-menu-chevron" size={15} aria-hidden="true" />
      </summary>
      <div className="user-menu-panel">
        <p>{isAuthenticated ? accountLabel : "Sign in to access your workspace."}</p>
        {logoutError && <p role="alert">{logoutError}</p>}
        <ThemeSelector />
        <button type="button" onClick={handleAccountAction}>{isAuthenticated ? "Sign out" : "Sign in"}</button>
      </div>
    </details>
  );
}

export function Header({
  breadcrumbs,
  mobileOpen,
  onToggleMobileNavigation,
  mobileMenuButtonRef,
  statusLabel = "Preview environment",
}: {
  breadcrumbs: BreadcrumbItem[];
  mobileOpen: boolean;
  onToggleMobileNavigation: () => void;
  mobileMenuButtonRef: RefObject<HTMLButtonElement | null>;
  statusLabel?: string;
}) {
  return (
    <header className="app-header">
      <button ref={mobileMenuButtonRef} className="icon-button mobile-menu-button" type="button" aria-label={mobileOpen ? "Close navigation" : "Open navigation"} aria-controls="app-sidebar" aria-expanded={mobileOpen} onClick={onToggleMobileNavigation}>
        {mobileOpen ? <X size={19} /> : <Menu size={19} />}
      </button>
      <div className="header-brand-mobile"><BrandMark compact /></div>
      <Breadcrumbs items={breadcrumbs} />
      <div className="header-tools"><span className="header-status"><span /> {statusLabel}</span><UserMenu /></div>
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
  statusLabel = "Preview environment",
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
  statusLabel?: string;
  actions?: ReactNode;
  embedded?: boolean;
  hidePageHeader?: boolean;
}) {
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
      <a className="skip-link" href="#workspace-content">Skip to content</a>
      <button className="mobile-backdrop" type="button" onClick={() => setMobileOpen(false)} aria-label="Close navigation" tabIndex={mobileOpen ? 0 : -1} />
      <WorkspaceSidebar sidebarRef={sidebarRef} collapsed={collapsed} onToggle={() => setCollapsed((value) => !value)} onNavigate={() => setMobileOpen(false)} activeItem={activeItem} homeHref={homeHref} />
      <div className="app-main-column">
        <Header mobileMenuButtonRef={mobileMenuButtonRef} breadcrumbs={breadcrumbs} mobileOpen={mobileOpen} onToggleMobileNavigation={() => setMobileOpen((value) => !value)} statusLabel={statusLabel} />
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
