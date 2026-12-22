/**
 * Next.js configuration for the QuickBasket customer web chat.
 *
 * The browser calls the same-origin `/api/...` paths. Next.js proxies those
 * calls to the FastAPI backend, so no API keys or secrets ever reach the
 * browser and the backend only needs to allow this site's origin when called
 * directly (A10, W8).
 */
import { fileURLToPath } from "node:url";

const backendUrl = (
  process.env.BACKEND_URL ||
  process.env.NEXT_PUBLIC_BACKEND_URL ||
  "http://localhost:8000"
).replace(/\/+$/, "");

const appRoot = fileURLToPath(new URL(".", import.meta.url));

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  turbopack: { root: appRoot },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${backendUrl}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
