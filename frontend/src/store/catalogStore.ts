import { create } from "zustand";
import {
  cancelJob as apiCancelJob,
  fetchArchitectures,
  fetchHealth,
  fetchMethods,
  fetchModels,
  listJobs,
  scanModels as apiScanModels,
} from "../api/client.ts";
import type {
  ArchProfile,
  HealthResponse,
  JobProgressEvent,
  JobRecord,
  MethodSpec,
  ModelInspectionResult,
  ScanStatsResponse,
} from "../api/types.ts";

export type LoadStatus = "idle" | "loading" | "ready" | "error";

export interface CatalogState {
  healthStatus: LoadStatus;
  health: HealthResponse | null;
  healthError: string | null;

  architecturesStatus: LoadStatus;
  architectures: ArchProfile[];
  architecturesError: string | null;

  methodsStatus: LoadStatus;
  methods: MethodSpec[];
  methodsError: string | null;

  modelsStatus: LoadStatus;
  models: ModelInspectionResult[];
  modelsError: string | null;
  lastScanStats: ScanStatsResponse | null;
  scanning: boolean;

  jobsStatus: LoadStatus;
  jobs: JobRecord[];
  activeJobId: string | null;

  loadHealth: (force?: boolean) => Promise<void>;
  loadArchitectures: (force?: boolean) => Promise<void>;
  loadMethods: (force?: boolean) => Promise<void>;
  loadModels: (force?: boolean) => Promise<void>;
  rescanModels: () => Promise<void>;
  loadJobs: (force?: boolean) => Promise<void>;
  upsertJob: (job: JobRecord) => void;
  setActiveJobId: (jobId: string | null) => void;
  applyJobProgress: (event: JobProgressEvent) => void;
  cancelJobById: (jobId: string) => Promise<void>;
}

let healthPromise: Promise<void> | null = null;
let architecturesPromise: Promise<void> | null = null;
let methodsPromise: Promise<void> | null = null;
let modelsPromise: Promise<void> | null = null;
let jobsPromise: Promise<void> | null = null;

function isTerminal(status: JobRecord["status"]): boolean {
  return status === "succeeded" || status === "failed" || status === "cancelled";
}

function sortJobsNewestFirst(jobs: JobRecord[]): JobRecord[] {
  return [...jobs].sort((a, b) => b.created_at.localeCompare(a.created_at));
}

export const useCatalogStore = create<CatalogState>((set, get) => ({
  healthStatus: "idle",
  health: null,
  healthError: null,

  architecturesStatus: "idle",
  architectures: [],
  architecturesError: null,

  methodsStatus: "idle",
  methods: [],
  methodsError: null,

  modelsStatus: "idle",
  models: [],
  modelsError: null,
  lastScanStats: null,
  scanning: false,

  jobsStatus: "idle",
  jobs: [],
  activeJobId: null,

  loadHealth: (force = false) => {
    const state = get();
    if (!force && state.healthStatus === "ready") {
      return Promise.resolve();
    }
    if (healthPromise && !force) {
      return healthPromise;
    }
    set({ healthStatus: "loading", healthError: null });
    healthPromise = fetchHealth()
      .then((health) => {
        set({ healthStatus: "ready", health, healthError: null });
      })
      .catch((err: unknown) => {
        const message = err instanceof Error ? err.message : "Backend unreachable";
        set({ healthStatus: "error", health: null, healthError: message });
      })
      .finally(() => {
        healthPromise = null;
      });
    return healthPromise;
  },

  loadArchitectures: (force = false) => {
    const state = get();
    if (!force && state.architecturesStatus === "ready") {
      return Promise.resolve();
    }
    if (architecturesPromise && !force) {
      return architecturesPromise;
    }
    set({ architecturesStatus: "loading", architecturesError: null });
    architecturesPromise = fetchArchitectures()
      .then((architectures) => {
        set({ architecturesStatus: "ready", architectures, architecturesError: null });
      })
      .catch((err: unknown) => {
        const message = err instanceof Error ? err.message : "Failed to load architectures";
        set({ architecturesStatus: "error", architecturesError: message });
      })
      .finally(() => {
        architecturesPromise = null;
      });
    return architecturesPromise;
  },

  loadMethods: (force = false) => {
    const state = get();
    if (!force && state.methodsStatus === "ready") {
      return Promise.resolve();
    }
    if (methodsPromise && !force) {
      return methodsPromise;
    }
    set({ methodsStatus: "loading", methodsError: null });
    methodsPromise = fetchMethods()
      .then((methods) => {
        set({ methodsStatus: "ready", methods, methodsError: null });
      })
      .catch((err: unknown) => {
        const message = err instanceof Error ? err.message : "Failed to load methods";
        set({ methodsStatus: "error", methodsError: message });
      })
      .finally(() => {
        methodsPromise = null;
      });
    return methodsPromise;
  },

  loadModels: (force = false) => {
    const state = get();
    if (!force && state.modelsStatus === "ready") {
      return Promise.resolve();
    }
    if (modelsPromise && !force) {
      return modelsPromise;
    }
    set({ modelsStatus: "loading", modelsError: null });
    modelsPromise = fetchModels()
      .then((models) => {
        set({ modelsStatus: "ready", models, modelsError: null });
      })
      .catch((err: unknown) => {
        const message = err instanceof Error ? err.message : "Failed to load models";
        set({ modelsStatus: "error", modelsError: message });
      })
      .finally(() => {
        modelsPromise = null;
      });
    return modelsPromise;
  },

  rescanModels: async () => {
    set({ scanning: true, modelsError: null });
    try {
      const response = await apiScanModels();
      set({
        modelsStatus: "ready",
        models: response.models,
        lastScanStats: response.stats,
        modelsError: null,
        scanning: false,
      });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Scan failed";
      set({ modelsError: message, scanning: false });
    }
  },

  loadJobs: (force = false) => {
    const state = get();
    if (!force && state.jobsStatus === "ready") {
      return Promise.resolve();
    }
    if (jobsPromise && !force) {
      return jobsPromise;
    }
    set({ jobsStatus: "loading" });
    jobsPromise = listJobs()
      .then((jobs) => {
        const sorted = sortJobsNewestFirst(jobs);
        const running = sorted.find((job) => !isTerminal(job.status));
        set({
          jobsStatus: "ready",
          jobs: sorted,
          activeJobId: running?.id ?? get().activeJobId,
        });
      })
      .catch(() => {
        set({ jobsStatus: "error" });
      })
      .finally(() => {
        jobsPromise = null;
      });
    return jobsPromise;
  },

  upsertJob: (job) => {
    set((state) => {
      const filtered = state.jobs.filter((existing) => existing.id !== job.id);
      const next = sortJobsNewestFirst([job, ...filtered]);
      return {
        jobs: next,
        activeJobId: !isTerminal(job.status)
          ? job.id
          : state.activeJobId === job.id
            ? null
            : state.activeJobId,
      };
    });
  },

  setActiveJobId: (jobId) => {
    set({ activeJobId: jobId });
  },

  applyJobProgress: (event) => {
    set((state) => {
      const idx = state.jobs.findIndex((job) => job.id === event.job_id);
      if (idx === -1) {
        return state;
      }
      const current = state.jobs[idx];
      if (!current) {
        return state;
      }
      const updated: JobRecord = {
        ...current,
        status: event.status,
        output_path: event.output_path ?? current.output_path,
        current_key: event.current_key ?? current.current_key,
        completed_keys: event.completed_keys,
        total_keys: event.total_keys,
        percent: event.percent,
        eta_seconds: event.eta_seconds,
        error: event.status === "failed" ? (event.message ?? current.error) : current.error,
        finished_at: isTerminal(event.status) ? event.timestamp : current.finished_at,
      };
      const nextJobs = [...state.jobs];
      nextJobs[idx] = updated;
      return {
        jobs: nextJobs,
        activeJobId: isTerminal(event.status) && state.activeJobId === event.job_id
          ? null
          : state.activeJobId,
      };
    });
  },

  cancelJobById: async (jobId) => {
    const updated = await apiCancelJob(jobId);
    get().upsertJob(updated);
  },
}));

export function resetCatalogStoreForTests(): void {
  healthPromise = null;
  architecturesPromise = null;
  methodsPromise = null;
  modelsPromise = null;
  jobsPromise = null;
  useCatalogStore.setState({
    healthStatus: "idle",
    health: null,
    healthError: null,
    architecturesStatus: "idle",
    architectures: [],
    architecturesError: null,
    methodsStatus: "idle",
    methods: [],
    methodsError: null,
    modelsStatus: "idle",
    models: [],
    modelsError: null,
    lastScanStats: null,
    scanning: false,
    jobsStatus: "idle",
    jobs: [],
    activeJobId: null,
  });
}
