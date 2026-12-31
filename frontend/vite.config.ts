import { allowedNodeEnvironmentFlags, env } from "node:process";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const rawBackendTarget = env.MERGESTUDIO_BACKEND_URL?.trim();
const backendTarget =
  rawBackendTarget !== undefined && rawBackendTarget.length > 0
    ? rawBackendTarget
    : "http://127.0.0.1:7871";

const vitestExecArgv = allowedNodeEnvironmentFlags.has("--experimental-webstorage")
  ? ["--no-experimental-webstorage"]
  : [];

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: 7870,
    proxy: {
      "/api": {
        target: backendTarget,
        changeOrigin: true,
      },
      "/ws": {
        target: backendTarget,
        ws: true,
        changeOrigin: true,
      },
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id: string): string | undefined {
          if (!id.includes("node_modules")) return undefined;
          if (id.includes("@xyflow")) return "vendor-xyflow";
          if (id.includes("radix-ui") || id.includes("@radix-ui")) return "vendor-radix";
          if (id.includes("lucide-react")) return "vendor-icons";
          if (id.includes("react-resizable-panels")) return "vendor-panels";
          if (/[\\/]react(?:-dom)?[\\/]/.test(id)) {
            return "vendor-react";
          }
          return undefined;
        },
      },
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: "./src/test/setup.ts",
    css: true,
    poolOptions: {
      forks: { execArgv: vitestExecArgv },
      threads: { execArgv: vitestExecArgv },
    },
  },
});
