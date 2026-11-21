export const FACINGS = ["front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right"] as const;
export type Facing = (typeof FACINGS)[number];

export interface Inspection { photos: { facing: Facing; score: number; warnings: string[]; sure: boolean }[]; primary: number; advice: string }
export interface Refinement { step: string; accepted: boolean; before: Record<string, number>; after: Record<string, number>; detail: string }
export interface Report {
  seconds: number; backend: string; preset: string; notes: string[]; paint: number[];
  stages: { name: string; seconds: number }[]; refinements: Refinement[];
  metrics: { initial: Record<string, number>; refined: Record<string, number> };
  coverage: { observed: number; inferred: number; uncertain: number };
  memory: { peak_process_gb: number };
  primary: string;
  views: { name: string; azimuth?: number; facing: string; used?: boolean; iou?: number; warnings: string[] }[];
  wheels: { radius: number } | null;
}
export interface Status { id: string; status: "queued" | "running" | "done" | "failed"; stage?: string; progress?: number; elapsed?: number; preview?: string; error?: string; report?: Report }
export interface System { free_gb: number; engines: { id: string; label: string; available: boolean; detail: string; license: string }[]; presets: { id: string; label: string; notes: string[] }[] }
export interface Look { paint: string | null; finish: string; wheels: string; tint: number; chrome_delete: boolean; ride_height: number }
export const STOCK: Look = { paint: null, finish: "gloss", wheels: "original", tint: 0, chrome_delete: false, ride_height: 0 };

/** The hosted showroom has no server: finished cars are plain files under /demo. */
export const DEMO = import.meta.env.VITE_DEMO === "1";
export interface DemoCar { id: string; name: string; photos: number; credit: string; licence: string; source: string }
export const wheelUrl = (style: string) => (DEMO ? `/demo/wheels/${style}.png` : `/api/wheels/${style}.png`);

async function ok(r: Response): Promise<Response> {
  if (r.ok) return r;
  const body = await r.json().catch(() => null);
  throw new Error(typeof body?.detail === "string" ? body.detail : `The local server answered ${r.status}`);
}
const form = (files: File[], extra: Record<string, string> = {}) => {
  const f = new FormData();
  files.forEach((x) => f.append("photos", x));
  Object.entries(extra).forEach(([k, v]) => f.append(k, v));
  return f;
};
export const api = {
  system: () => fetch("/api/system").then(ok).then((r) => r.json() as Promise<System>),
  inspect: (files: File[]) => fetch("/api/inspect", { method: "POST", body: form(files) }).then(ok).then((r) => r.json() as Promise<Inspection>),
  create: (files: File[], preset: string, slots: string[], backend: string) =>
    fetch("/api/projects", { method: "POST", body: form(files, { preset, backend, slots: slots.join(",") }) }).then(ok).then((r) => r.json() as Promise<Status>),
  cars: () => fetch("/demo/cars.json").then(ok).then((r) => r.json() as Promise<DemoCar[]>),
  demo: (id: string): Promise<Status> => fetch(`/demo/${id}/report.json`).then(ok).then((r) => r.json()).then((report: Report) => ({ id, status: "done", report })),
  status: (id: string) => fetch(`/api/projects/${id}`).then(ok).then((r) => r.json() as Promise<Status>),
  async export(id: string, format: "glb" | "obj", look: Look) {
    const r = await fetch(`/api/projects/${id}/export`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ format, ...look }) }).then(ok);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await r.blob());
    a.download = format === "glb" ? "vehicle.glb" : "vehicle_obj.zip";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
  },
  file: (id: string, name: string) => DEMO ? `/demo/${id}/${name}` : `/api/projects/${id}/files/${name}`,
};
