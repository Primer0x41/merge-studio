import { useEffect } from "react";
import type { MethodSpec } from "../api/types.ts";
import { useCatalogStore, type LoadStatus } from "../store/catalogStore.ts";

export interface UseMethodsResult {
  methods: MethodSpec[];
  status: LoadStatus;
  error: string | null;
}

export function useMethods(): UseMethodsResult {
  const methods = useCatalogStore((s) => s.methods);
  const status = useCatalogStore((s) => s.methodsStatus);
  const error = useCatalogStore((s) => s.methodsError);
  const loadMethods = useCatalogStore((s) => s.loadMethods);

  useEffect(() => {
    void loadMethods();
  }, [loadMethods]);

  return { methods, status, error };
}
