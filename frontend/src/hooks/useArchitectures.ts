import { useEffect } from "react";
import type { ArchProfile } from "../api/types.ts";
import { useCatalogStore, type LoadStatus } from "../store/catalogStore.ts";

export interface UseArchitecturesResult {
  architectures: ArchProfile[];
  status: LoadStatus;
  error: string | null;
}

export function useArchitectures(): UseArchitecturesResult {
  const architectures = useCatalogStore((s) => s.architectures);
  const status = useCatalogStore((s) => s.architecturesStatus);
  const error = useCatalogStore((s) => s.architecturesError);
  const loadArchitectures = useCatalogStore((s) => s.loadArchitectures);

  useEffect(() => {
    void loadArchitectures();
  }, [loadArchitectures]);

  return { architectures, status, error };
}
