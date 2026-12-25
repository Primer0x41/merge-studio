export type SoundCue =
  | "click"
  | "tab"
  | "toggleOn"
  | "toggleOff"
  | "step"
  | "slotAssign"
  | "slotClear"
  | "validateOk"
  | "validateWarn"
  | "error"
  | "execute";

const SOUND_STORAGE_KEY = "mergestudio_sfx_enabled";
const MASTER_GAIN = 0.085;
const MIN_CUE_INTERVAL_MS = 28;

type AudioContextCtor = typeof AudioContext;

interface WindowWithWebkitAudio extends Window {
  webkitAudioContext?: AudioContextCtor;
}

type Listener = () => void;

const listeners = new Set<Listener>();
let audioCtx: AudioContext | null = null;
let lastPlayedAt = 0;
let enabledCache: boolean | null = null;

function readStoredEnabled(): boolean {
  if (typeof window === "undefined") return true;
  try {
    const raw = window.localStorage.getItem(SOUND_STORAGE_KEY);
    if (raw === "0" || raw === "false") return false;
    if (raw === "1" || raw === "true") return true;
  } catch {
    // Ignore restricted storage contexts.
  }
  return true;
}

export function isSoundEnabled(): boolean {
  if (enabledCache === null) {
    enabledCache = readStoredEnabled();
  }
  return enabledCache;
}

export function setSoundEnabled(next: boolean): void {
  enabledCache = next;
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(SOUND_STORAGE_KEY, next ? "1" : "0");
    } catch {
      // Ignore restricted storage contexts.
    }
  }
  for (const listener of listeners) {
    listener();
  }
}

export function toggleSoundEnabled(): boolean {
  const next = !isSoundEnabled();
  setSoundEnabled(next);
  if (next) {
    playSound("toggleOn", { force: true });
  }
  return next;
}

export function subscribeSoundEnabled(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function resetSoundStateForTests(enabled = true): void {
  enabledCache = enabled;
  lastPlayedAt = 0;
  audioCtx = null;
}

function getAudioContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  if (audioCtx !== null) {
    if (audioCtx.state === "suspended") {
      void audioCtx.resume().catch(() => {
        // Ignore autoplay resume rejections.
      });
    }
    return audioCtx;
  }
  const win = window as WindowWithWebkitAudio;
  const Ctor = typeof AudioContext !== "undefined" ? AudioContext : win.webkitAudioContext;
  if (!Ctor) return null;
  try {
    audioCtx = new Ctor();
    return audioCtx;
  } catch {
    return null;
  }
}

interface ToneStep {
  delay: number;
  duration: number;
  freqStart: number;
  freqEnd?: number;
  type: OscillatorType;
  gain: number;
}

const CUE_RECIPES: Record<SoundCue, readonly ToneStep[]> = {
  click: [
    { delay: 0, duration: 0.032, freqStart: 920, freqEnd: 640, type: "triangle", gain: 0.45 },
  ],
  tab: [
    { delay: 0, duration: 0.04, freqStart: 620, freqEnd: 880, type: "triangle", gain: 0.45 },
    { delay: 0.025, duration: 0.045, freqStart: 1180, freqEnd: 1320, type: "sine", gain: 0.28 },
  ],
  toggleOn: [
    { delay: 0, duration: 0.042, freqStart: 540, freqEnd: 820, type: "triangle", gain: 0.48 },
    { delay: 0.032, duration: 0.055, freqStart: 1040, freqEnd: 1240, type: "sine", gain: 0.36 },
  ],
  toggleOff: [
    { delay: 0, duration: 0.045, freqStart: 780, freqEnd: 480, type: "triangle", gain: 0.45 },
    { delay: 0.03, duration: 0.05, freqStart: 420, freqEnd: 310, type: "sine", gain: 0.32 },
  ],
  step: [
    { delay: 0, duration: 0.022, freqStart: 1120, freqEnd: 980, type: "sine", gain: 0.3 },
  ],
  slotAssign: [
    { delay: 0, duration: 0.048, freqStart: 660, freqEnd: 880, type: "triangle", gain: 0.5 },
    { delay: 0.042, duration: 0.075, freqStart: 990, freqEnd: 1320, type: "sine", gain: 0.42 },
  ],
  slotClear: [
    { delay: 0, duration: 0.055, freqStart: 620, freqEnd: 340, type: "triangle", gain: 0.42 },
  ],
  validateOk: [
    { delay: 0, duration: 0.06, freqStart: 587.33, type: "triangle", gain: 0.48 },
    { delay: 0.055, duration: 0.07, freqStart: 880, type: "triangle", gain: 0.45 },
    { delay: 0.115, duration: 0.11, freqStart: 1174.66, type: "sine", gain: 0.4 },
  ],
  validateWarn: [
    { delay: 0, duration: 0.07, freqStart: 520, freqEnd: 460, type: "sawtooth", gain: 0.25 },
    { delay: 0.085, duration: 0.09, freqStart: 460, freqEnd: 420, type: "triangle", gain: 0.35 },
  ],
  error: [
    { delay: 0, duration: 0.085, freqStart: 250, freqEnd: 190, type: "sawtooth", gain: 0.34 },
    { delay: 0.095, duration: 0.12, freqStart: 205, freqEnd: 145, type: "sawtooth", gain: 0.34 },
  ],
  execute: [
    { delay: 0, duration: 0.07, freqStart: 330, freqEnd: 660, type: "triangle", gain: 0.52 },
    { delay: 0.06, duration: 0.09, freqStart: 660, freqEnd: 990, type: "triangle", gain: 0.48 },
    { delay: 0.13, duration: 0.15, freqStart: 990, freqEnd: 1480, type: "sine", gain: 0.42 },
  ],
};

export function playSound(cue: SoundCue, options?: { force?: boolean }): boolean {
  if (!options?.force && !isSoundEnabled()) {
    return false;
  }
  const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
  if (!options?.force && nowMs - lastPlayedAt < MIN_CUE_INTERVAL_MS) {
    return false;
  }

  const ctx = getAudioContext();
  if (!ctx) return false;
  lastPlayedAt = nowMs;

  const steps = CUE_RECIPES[cue];
  const baseTime = ctx.currentTime + 0.002;

  try {
    for (const step of steps) {
      const osc = ctx.createOscillator();
      const gainNode = ctx.createGain();
      const start = baseTime + step.delay;
      const end = start + step.duration;
      const peakGain = Math.max(0.0001, MASTER_GAIN * step.gain);

      osc.type = step.type;
      osc.frequency.setValueAtTime(step.freqStart, start);
      if (step.freqEnd !== undefined && step.freqEnd !== step.freqStart) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, step.freqEnd), end);
      }

      gainNode.gain.setValueAtTime(0.0001, start);
      gainNode.gain.linearRampToValueAtTime(peakGain, start + Math.min(0.008, step.duration * 0.25));
      gainNode.gain.exponentialRampToValueAtTime(0.0001, end);

      osc.connect(gainNode);
      gainNode.connect(ctx.destination);
      osc.start(start);
      osc.stop(end + 0.005);
    }
    return true;
  } catch {
    return false;
  }
}
