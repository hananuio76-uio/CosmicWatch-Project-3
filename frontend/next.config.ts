import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Fully static-friendly: no filesystem or SQLite assumptions at runtime.
  // All read-only analytics ship as build-time JSON; live inference uses NEXT_PUBLIC_API_URL.
  output: "standalone",
};

export default nextConfig;
