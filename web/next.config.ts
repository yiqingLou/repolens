import type { NextConfig } from "next";

// REPOLENS_STATIC_EXPORT=1 npm run build  ->  plain HTML/JS files in web/out
// the Python server can serve those itself, so a deployment is ONE service instead of two.
// normal `npm run dev` / `npm run build` are not affected.
const staticExport = process.env.REPOLENS_STATIC_EXPORT === "1";

const nextConfig: NextConfig = {
  // the two caching features need a Next.js server, so they're off for a static export
  ...(staticExport ? { output: "export" as const } : { cacheComponents: true, partialPrefetching: true }),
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
