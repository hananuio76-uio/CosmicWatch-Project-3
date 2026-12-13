"use client";

import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Table2,
  Network,
  FlaskConical,
  Gauge,
  Rocket,
  BookOpen,
  Orbit,
  PanelLeftClose,
  PanelLeftOpen,
  Menu,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/overview", label: "Overview", icon: LayoutDashboard },
  { href: "/dataset", label: "Dataset Explorer", icon: Table2 },
  { href: "/architecture", label: "Model Architecture", icon: Network },
  { href: "/experiments", label: "Experiments & Tuning", icon: FlaskConical },
  { href: "/evaluation", label: "Model Evaluation", icon: Gauge },
  { href: "/prediction", label: "Prediction Lab", icon: Rocket },
  { href: "/about", label: "About Project", icon: BookOpen },
];

export function Logo() {
  return (
    <Link href="/overview" className="flex items-center gap-3">
      <div className="relative flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-blue-500/30 bg-blue-500/10">
        <Orbit className="h-5 w-5 text-cyan-300" />
        <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full bg-cyan-300 shadow-[0_0_8px_rgba(34,211,238,0.9)]" />
      </div>
      <div className="min-w-0">
        <p className="truncate text-[15px] font-bold leading-tight tracking-[0.14em] text-slate-50">
          COSMIC<span className="text-cyan-300">WATCH</span>
        </p>
        <p className="truncate text-[9.5px] font-semibold uppercase tracking-[0.18em] text-slate-500">
          Deep Learning Observatory
        </p>
      </div>
    </Link>
  );
}

function NavLinks({ collapsed, onNavigate }: { collapsed: boolean; onNavigate?: () => void }) {
  const pathname = usePathname();
  return (
    <nav aria-label="Main" className="flex-1 space-y-1 px-3 py-4">
      {NAV.map(({ href, label, icon: Icon }) => {
        const active = pathname === href;
        return (
          <Link
            key={href}
            href={href}
            onClick={onNavigate}
            title={collapsed ? label : undefined}
            className={cn(
              "group flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium transition",
              active
                ? "border border-blue-500/30 bg-blue-500/15 text-cyan-200"
                : "border border-transparent text-slate-400 hover:bg-slate-800/50 hover:text-slate-200",
            )}
          >
            <Icon className={cn("h-4 w-4 shrink-0", active ? "text-cyan-300" : "text-slate-500 group-hover:text-slate-300")} />
            {!collapsed && <span className="truncate">{label}</span>}
          </Link>
        );
      })}
    </nav>
  );
}

function SidebarFooter({ collapsed }: { collapsed: boolean }) {
  return (
    <div className="border-t border-slate-800/60 px-4 py-3">
      <p className={cn("text-[10px] leading-relaxed text-slate-600", collapsed && "text-center")}>
        {collapsed ? "v1.0" : "PyTorch MLP · 9,345 parameters · FastAPI inference"}
      </p>
    </div>
  );
}

/** Desktop collapsible sidebar */
export function Sidebar() {
  const [collapsed, setCollapsed] = useState(false);
  return (
    <aside
      className={cn(
        "sticky top-0 hidden h-screen shrink-0 flex-col border-r border-slate-800/60 bg-[#0a0f1d]/80 backdrop-blur lg:flex",
        collapsed ? "w-[72px]" : "w-64",
      )}
    >
      <div className={cn("flex items-center px-4 pb-2 pt-5", collapsed && "justify-center px-2")}>
        {collapsed ? (
          <Link href="/overview" className="flex h-10 w-10 items-center justify-center rounded-xl border border-blue-500/30 bg-blue-500/10" title="CosmicWatch">
            <Orbit className="h-5 w-5 text-cyan-300" />
          </Link>
        ) : (
          <Logo />
        )}
      </div>
      <NavLinks collapsed={collapsed} />
      <button
        onClick={() => setCollapsed((c) => !c)}
        className="mx-3 mb-3 flex items-center gap-2 rounded-lg border border-slate-800/60 px-3 py-2 text-[12px] text-slate-500 transition hover:text-slate-300"
        aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
      >
        {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
        {!collapsed && "Collapse"}
      </button>
      <SidebarFooter collapsed={collapsed} />
    </aside>
  );
}

/** Mobile slide-over navigation */
export function MobileNav() {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        onClick={() => setOpen(true)}
        className="rounded-lg border border-slate-800/60 p-2 text-slate-300 lg:hidden"
        aria-label="Open navigation"
      >
        <Menu className="h-5 w-5" />
      </button>
      {open && (
        <div className="fixed inset-0 z-50 lg:hidden" role="dialog" aria-modal="true">
          <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={() => setOpen(false)} />
          <div className="absolute inset-y-0 left-0 flex w-72 flex-col border-r border-slate-800 bg-[#0a0f1d]">
            <div className="flex items-center justify-between px-4 pb-2 pt-5">
              <Logo />
              <button onClick={() => setOpen(false)} aria-label="Close navigation" className="rounded-lg border border-slate-800/60 p-2 text-slate-400">
                <X className="h-4 w-4" />
              </button>
            </div>
            <NavLinks collapsed={false} onNavigate={() => setOpen(false)} />
            <SidebarFooter collapsed={false} />
          </div>
        </div>
      )}
    </>
  );
}
