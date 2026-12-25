import { useEffect } from "react";
import type { HealthResponse } from "../api/types.ts";
import { useCatalogStore } from "../store/catalogStore.ts";

export type HealthState =
  | { state: "loading" }
  | { state: "online"; health: HealthResponse }
  | { state: "offline"; error: string };

export function useBackendHealth(): HealthState {
  const healthStatus = useCatalogStore((s) => s.healthStatus);
  const health = useCatalogStore((s) => s.health);
  const healthError = useCatalogStore((s) => s.healthError);
  const loadHealth = useCatalogStore((s) => s.loadHealth);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  if (healthStatus === "ready" && health) {
    return { state: "online", health };
  }
  if (healthStatus === "error") {
    return { state: "offline", error: healthError ?? "Backend unreachable" };
  }
  return { state: "loading" };
}
