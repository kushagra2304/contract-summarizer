import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Phase 8: "standalone" makes `next build` emit a minimal server
  // (.next/standalone/server.js) with only the node_modules it needs, so the
  // Docker image doesn't carry the whole dev toolchain.
  output: "standalone",
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
