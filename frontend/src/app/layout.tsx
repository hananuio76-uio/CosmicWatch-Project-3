import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import { Sidebar } from "@/components/layout/Sidebar";
import { Topbar } from "@/components/layout/Topbar";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter", display: "swap" });

export const metadata: Metadata = {
  title: "CosmicWatch — Deep Learning Observatory",
  description:
    "Premium analytics dashboard for the CosmicWatch PyTorch asteroid relative-velocity model: dataset exploration, architecture, experiments, evaluation and live FastAPI inference.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={inter.variable}>
      <body className="antialiased">
        <div className="flex min-h-screen">
          <Sidebar />
          <div className="flex min-w-0 flex-1 flex-col">
            <Topbar />
            <main className="mx-auto w-full max-w-[1400px] flex-1 space-y-5 px-4 py-6 lg:px-6">{children}</main>
            <footer className="border-t border-slate-800/60 px-6 py-4">
              <p className="text-[11px] text-slate-600">
                CosmicWatch · Deep Learning Observatory — educational research on NASA/JPL SBDB
                Close-Approach Data. Not a hazard-assessment system. Predictions are statistical
                estimates from a model with modest R², not orbital dynamics.
              </p>
            </footer>
          </div>
        </div>
      </body>
    </html>
  );
}
