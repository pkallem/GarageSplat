import { useCallback, useEffect, useRef, useState } from "react";
import { api, DEMO, FACINGS, wheelUrl, STOCK, type Facing, type Inspection, type Look, type Report, type Status, type System } from "./api";
import { Viewer, type Compare } from "./Viewer";

interface Photo { key: string; file: File; url: string; facing?: Facing; manual?: boolean; score?: number; warnings: string[] }
const LABEL: Record<Facing, string> = { front: "Front", "front-left": "Front left", left: "Left side", "rear-left": "Rear left", rear: "Rear", "rear-right": "Rear right", right: "Right side", "front-right": "Front right" };
const PAINTS = [["#f2f3f1", "Chalk white"], ["#1b1d1f", "Jet black"], ["#8d9396", "Machine grey"], ["#b3151b", "Signal red"], ["#0f3d7a", "Rally blue"], ["#0f4a33", "Racing green"], ["#d9a514", "Solar yellow"], ["#c4521a", "Burnt orange"]];
const pct = (x: number) => `${Math.round(x * 100)}%`;

export function App() {
  const [system, setSystem] = useState<System | null>(null);
  const [offline, setOffline] = useState(false);
  const [job, setJob] = useState<Status | null>(null);
  const hash = useRef(location.hash.slice(1));

  useEffect(() => {
    api.system().then(setSystem).catch(() => setOffline(true));
    if (/^[0-9a-f]{12}$/.test(hash.current)) api.status(hash.current).then(setJob).catch(() => (location.hash = ""));
  }, []);
  useEffect(() => {
    if (!job || job.status === "done" || job.status === "failed") return;
    const t = setTimeout(() => api.status(job.id).then(setJob).catch(() => setJob({ ...job })), 700);
    return () => clearTimeout(t);
  }, [job]);

  const open = (s: Status) => { location.hash = s.id; setJob(s); };
  const restart = () => { location.hash = ""; setJob(null); api.system().then(setSystem).catch(() => setOffline(true)); };
  if (offline) return <main className="notice"><h1>GarageSplat is not running</h1><p>Start it with <code>uv run garagesplat serve</code>, then reload this page.</p></main>;
  return job ? <Studio job={job} onNew={restart} /> : <Intake system={system} onStart={open} />;
}

/* ---------------------------------------------------------------- intake */

function Intake({ system, onStart }: { system: System | null; onStart: (s: Status) => void }) {
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [advice, setAdvice] = useState("");
  const [preset, setPreset] = useState("balanced");
  const [engine, setEngine] = useState("auto");
  const [busy, setBusy] = useState<"" | "inspect" | "start">("");
  const [error, setError] = useState("");
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const wanted = useRef<Facing | undefined>(undefined);
  const run = useRef(0);

  const inspect = useCallback(async (list: Photo[]) => {
    const id = ++run.current;
    if (!list.length) { setAdvice(""); setBusy(""); return; }
    setBusy("inspect");
    try {
      const r: Inspection = await api.inspect(list.map((p) => p.file));
      if (id !== run.current) return;
      setPhotos((cur) => cur.map((p) => {
        const k = list.findIndex((q) => q.key === p.key);
        return k < 0 ? p : { ...p, score: r.photos[k].score, warnings: r.photos[k].warnings, facing: p.manual ? p.facing : r.photos[k].facing };
      }));
      setAdvice(r.advice);
    } catch (e) { if (id === run.current) setError((e as Error).message); }
    if (id === run.current) setBusy("");
  }, []);

  const add = useCallback((files: FileList | File[] | null) => {
    if (!files?.length) return;
    setError("");
    const images = [...files].filter((f) => f.type.startsWith("image/") || /\.hei[cf]$/i.test(f.name));
    if (!images.length) return setError("Those files are not photos. Use JPEG, PNG or HEIC.");
    const slot = images.length === 1 ? wanted.current : undefined;
    wanted.current = undefined;
    const room = 6 - photos.length;
    if (images.length > room) setError(`Six photos is the maximum, so only the first ${room} were added.`);
    const next = [...photos, ...images.slice(0, room).map((file) => ({ key: crypto.randomUUID(), file, url: URL.createObjectURL(file), warnings: [], facing: slot, manual: !!slot }))];
    setPhotos(next);
    inspect(next);
  }, [photos, inspect]);

  const remove = (key: string) => { const next = photos.filter((p) => p.key !== key); setPhotos(next); setError(""); inspect(next); };
  const face = (key: string, facing: Facing) => setPhotos(photos.map((p) => (p.key === key ? { ...p, facing, manual: true } : p)));
  const browse = (f?: Facing) => { wanted.current = f; input.current?.click(); };
  const start = async () => {
    setBusy("start"); setError(""); run.current++;
    try { onStart(await api.create(photos.map((p) => p.file), preset, photos.map((p) => (p.manual && p.facing) || ""), engine)); }
    catch (e) { setError((e as Error).message); setBusy(""); }
  };
  const usable = photos.some((p) => p.score === undefined || p.score > 0);
  const info = system?.presets.find((p) => p.id === preset);

  return (
    <main className={`intake ${over ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={(e) => { if (e.currentTarget === e.target) setOver(false); }}
      onDrop={(e) => { e.preventDefault(); setOver(false); add(e.dataTransfer.files); }}>
      <input ref={input} type="file" accept="image/*,.heic,.heif" multiple hidden onChange={(e) => { add(e.target.files); e.target.value = ""; }} />
      <section className="lead">
        <p className="brand">GarageSplat</p>
        <h1>Walk around your car. Get it in 3D.</h1>
        <p className="sub">One photo works. Four to six, taken from around the car, look much better. Everything stays on this Mac.</p>
        <button className="ghost" onClick={() => browse()} disabled={photos.length >= 6}>{photos.length ? "Add more photos" : "Choose photos"}</button>
        <p className="hint">or drop them anywhere on this page</p>
        {error && <p className="error" role="alert">{error}</p>}
      </section>

      <section className="bay" aria-label="Photos by viewpoint">
        <CarPlan />
        {FACINGS.map((f) => {
          const here = photos.filter((p) => p.facing === f);
          return (
            <div key={f} className={`spot at-${f}`}>
              {here.length ? here.map((p) => <Thumb key={p.key} p={p} onRemove={() => remove(p.key)} onFace={(x) => face(p.key, x)} />)
                : <button className="slot" onClick={() => browse(f)} disabled={photos.length >= 6}><b aria-hidden>+</b>{LABEL[f]}</button>}
            </div>);
        })}
        {photos.some((p) => !p.facing) && <div className="tray">{photos.filter((p) => !p.facing).map((p) => <Thumb key={p.key} p={p} onRemove={() => remove(p.key)} onFace={(x) => face(p.key, x)} />)}</div>}
      </section>

      <footer className="dock">
        <p className="advice" aria-live="polite">{busy === "inspect" ? "Checking your photos…" : advice || "Start with a front three-quarter view: one side and the front in the same shot."}</p>
        <div className="seg" role="radiogroup" aria-label="Quality">
          {(system?.presets ?? []).map((p) => <button key={p.id} role="radio" aria-checked={preset === p.id} onClick={() => setPreset(p.id)}>{p.label}</button>)}
        </div>
        <label className="engine">Engine <select value={engine} onChange={(e) => setEngine(e.target.value)}>
          <option value="auto">Automatic</option>
          {system?.engines.filter((e) => e.available).map((e) => <option key={e.id} value={e.id}>{e.label.replace(/ \(.*/, "")}</option>)}
        </select></label>
        <button className="go" disabled={!photos.length || !usable || busy === "start"} onClick={start}>{busy === "start" ? "Starting…" : "Generate"}</button>
        {!!info?.notes.length && <p className="memnote">{info.notes.join(". ")}.</p>}
      </footer>
    </main>);
}

function Thumb({ p, onRemove, onFace }: { p: Photo; onRemove: () => void; onFace: (f: Facing) => void }) {
  const state = p.score === undefined ? "wait" : p.warnings.length ? "warn" : "good";
  return (
    <figure className={`thumb ${state}`}>
      <img src={p.url} alt={p.facing ? `${LABEL[p.facing]} photo` : "Uploaded photo"} />
      <button className="x" onClick={onRemove} aria-label="Remove photo">×</button>
      <figcaption>
        {p.facing && <select value={p.facing} onChange={(e) => onFace(e.target.value as Facing)} aria-label="Viewpoint">{FACINGS.map((f) => <option key={f} value={f}>{LABEL[f]}</option>)}</select>}
        {p.warnings[0] && <span>{p.warnings[0]}</span>}
      </figcaption>
    </figure>);
}

const CarPlan = () => (
  <svg className="plan" viewBox="0 0 200 420" aria-hidden>
    <rect x="22" y="72" width="16" height="52" rx="6" className="tyre" /><rect x="162" y="72" width="16" height="52" rx="6" className="tyre" />
    <rect x="22" y="296" width="16" height="52" rx="6" className="tyre" /><rect x="162" y="296" width="16" height="52" rx="6" className="tyre" />
    <path className="body" d="M58 22 Q100 6 142 22 Q166 34 169 78 L171 176 L170 330 Q169 386 146 398 Q100 410 54 398 Q31 386 30 330 L29 176 L31 78 Q34 34 58 22Z" />
    <path className="glass" d="M46 150 Q100 122 154 150 L143 190 Q100 176 57 190Z M57 320 Q100 332 143 320 L151 352 Q100 368 49 352Z" />
    <path className="glass" d="M42 162 L52 196 L52 314 L42 340Z M158 162 L148 196 L148 314 L158 340Z" />
    <path className="line" d="M58 200 Q100 188 142 200 L142 310 Q100 320 58 310Z M56 40 Q60 100 50 146 M144 40 Q140 100 150 146" />
    <path className="lamp" d="M46 40 Q52 26 68 24 L64 36 Q52 42 47 54Z M154 40 Q148 26 132 24 L136 36 Q148 42 153 54Z" />
  </svg>);

/* ---------------------------------------------------------------- studio */

export function Studio({ job, onNew }: { job: Status; onNew: () => void }) {
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<Viewer | null>(null);
  const [look, setLook] = useState<Look>(STOCK);
  const [compare, setCompare] = useState<Compare>("none");
  const [split, setSplit] = useState(0.5);
  const [trust, setTrust] = useState(false);
  const [ready, setReady] = useState(false);
  const [panel, setPanel] = useState<"look" | "report">("look");
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState("");
  const report = job.report;
  const files = useCallback((n: string) => api.file(job.id, n), [job.id]);

  useEffect(() => {
    try { viewer.current = new Viewer(host.current!); } catch { setNote("This browser cannot show 3D. Turn on WebGL, or export the model."); }
    return () => { viewer.current?.dispose(); viewer.current = null; };
  }, []);
  const hasInitial = !!job.preview || job.status === "done";
  useEffect(() => { if (hasInitial) viewer.current?.showInitial(files("initial.glb")).catch(() => setNote("The first shape could not be loaded.")); }, [hasInitial, files]);
  useEffect(() => {
    if (report) viewer.current?.showRefined(files, report.paint, report.views.find((v) => v.name === report.primary)?.azimuth ?? 37).then(() => setReady(true)).catch(() => setNote("The model could not be loaded. Reload the page to try again."));
  }, [report, files]);
  useEffect(() => viewer.current?.setLook(look), [look]);
  useEffect(() => viewer.current?.setCompare(compare), [compare]);
  useEffect(() => viewer.current?.setSplit(split), [split]);
  useEffect(() => viewer.current?.setTrust(trust), [trust]);

  const set = (p: Partial<Look>) => setLook((l) => ({ ...l, ...p }));
  const changed = JSON.stringify(look) !== JSON.stringify(STOCK);
  const save = async (f: "glb" | "obj") => { setSaving(f); setNote(""); try { await api.export(job.id, f, look); } catch (e) { setNote((e as Error).message); } setSaving(""); };
  const drag = (e: React.PointerEvent) => {
    const box = host.current!.getBoundingClientRect();
    const move = (x: number) => setSplit(Math.min(0.96, Math.max(0.04, (x - box.left) / box.width)));
    e.currentTarget.setPointerCapture(e.pointerId);
    const el = e.currentTarget as HTMLElement;
    el.onpointermove = (m) => move(m.clientX);
    el.onpointerup = el.onpointercancel = () => { el.onpointermove = null; };
  };
  const pick = (c: Compare) => { setCompare(compare === c ? "none" : c); setTrust(false); };

  return (
    <main className={`studio ${ready ? "ready" : ""}`}>
      <div className="stage" ref={host}>
        {ready && compare !== "none" && <>
          <button className="split" style={{ left: pct(split) }} onPointerDown={drag} role="slider" aria-label="Comparison position" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(split * 100)}
            onKeyDown={(e) => { if (e.key === "ArrowLeft") setSplit((s) => Math.max(0.04, s - 0.03)); if (e.key === "ArrowRight") setSplit((s) => Math.min(0.96, s + 0.03)); }} />
          <span className="tag l" style={{ right: `calc(${pct(1 - split)} + 14px)` }}>{compare === "refinement" ? "First shape" : "As photographed"}</span>
          <span className="tag r" style={{ left: `calc(${pct(split)} + 14px)` }}>{compare === "refinement" ? "Refined" : "Your version"}</span>
        </>}
        {trust && <div className="legend"><span className="seen">Seen in a photo</span><span className="mirror">Mirrored from the other side</span><span className="guess">Guessed</span></div>}
      </div>
      <header><p className="brand">GarageSplat</p><button className="ghost" onClick={onNew} disabled={job.status === "running" || job.status === "queued"}>{DEMO ? "All cars" : "New car"}</button></header>

      {job.status === "failed" && <div className="card centre" role="alert"><h2>This one did not work</h2><p>{job.error}</p><button className="go" onClick={onNew}>Try other photos</button></div>}
      {(job.status === "running" || job.status === "queued") && <div className="progress" aria-live="polite">
        <div><strong>{job.stage}</strong><span>{job.elapsed ? `${Math.round(job.elapsed)} s` : ""}</span></div>
        <progress max={1} value={job.progress ?? 0} />
        {job.preview && <p>This is the first rough shape. The refined car replaces it when it is ready.</p>}
      </div>}
      {note && <p className="toast" role="alert">{note}</p>}

      {ready && report && <>
        <nav className="modes" aria-label="View">
          <button aria-pressed={compare === "refinement"} onClick={() => pick("refinement")}>Before and after</button>
          <button aria-pressed={compare === "look"} onClick={() => pick("look")} disabled={!changed} title={changed ? "" : "Change something first"}>Original and modified</button>
          <button aria-pressed={trust} onClick={() => { setTrust(!trust); setCompare("none"); }}>What is real</button>
        </nav>
        <aside className="panel">
          <div className="tabs" role="tablist"><button role="tab" aria-selected={panel === "look"} onClick={() => setPanel("look")}>Customize</button><button role="tab" aria-selected={panel === "report"} onClick={() => setPanel("report")}>Details</button></div>
          {panel === "look" ? <Customise look={look} set={set} report={report} onReset={() => setLook(STOCK)} changed={changed} /> : <Details r={report} />}
          {DEMO ? <div className="export one"><a className="go" href={files("refined.glb")} download="vehicle.glb">Download original GLB</a></div> : <div className="export"><button className="go" disabled={!!saving} onClick={() => save("glb")}>{saving === "glb" ? "Saving…" : "Export GLB"}</button><button className="ghost" disabled={!!saving} onClick={() => save("obj")}>{saving === "obj" ? "Saving…" : "Export OBJ"}</button></div>}
        </aside>
      </>}
    </main>);
}

function Customise({ look, set, report, onReset, changed }: { look: Look; set: (p: Partial<Look>) => void; report: Report; onReset: () => void; changed: boolean }) {
  const stock = `rgb(${report.paint.map((x) => Math.round(x * 255)).join(",")})`;
  const noWheels = !report.wheels;
  return (
    <div className="body">
      <fieldset><legend>Paint</legend>
        <div className="swatches">
          <button style={{ background: stock }} aria-pressed={!look.paint} aria-label="Original paint" title="Original paint" onClick={() => set({ paint: null })} />
          {PAINTS.map(([c, n]) => <button key={c} style={{ background: c }} aria-pressed={look.paint === c} aria-label={n} title={n} onClick={() => set({ paint: c })} />)}
          <label className="any" title="Any colour"><input type="color" value={look.paint ?? "#3366aa"} onChange={(e) => set({ paint: e.target.value })} aria-label="Any colour" /></label>
        </div>
        <div className="seg">{["gloss", "metallic", "satin", "matte"].map((f) => <button key={f} aria-pressed={look.finish === f} onClick={() => set({ finish: f })}>{f}</button>)}</div>
      </fieldset>
      <fieldset disabled={noWheels}><legend>Wheels</legend>
        <div className="wheels">{[["original", "Original"], ["five-spoke", "Five spoke"], ["mesh", "Mesh"], ["turbine", "Turbine"], ["disc", "Aero"]].map(([id, n]) =>
          <button key={id} aria-pressed={look.wheels === id} onClick={() => set({ wheels: id })}>{id === "original" ? <i /> : <img src={wheelUrl(id)} alt="" />}{n}</button>)}</div>
        <div className="range"><label htmlFor="ride">Ride height</label><output htmlFor="ride">{look.ride_height ? `${look.ride_height > 0 ? "+" : "−"}${Math.abs(Math.round(look.ride_height * 1000))} mm` : "Stock"}</output>
          <input id="ride" type="range" min={-0.08} max={0.08} step={0.005} value={look.ride_height} onChange={(e) => set({ ride_height: +e.target.value })} /></div>
        {noWheels && <p className="why">The wheels were not visible clearly enough to separate them. Add a side photo to change them.</p>}
      </fieldset>
      <fieldset><legend>Glass and trim</legend>
        <div className="range"><label htmlFor="tint">Window tint</label><output htmlFor="tint">{look.tint ? pct(look.tint) : "None"}</output><input id="tint" type="range" min={0} max={1} step={0.05} value={look.tint} onChange={(e) => set({ tint: +e.target.value })} /></div>
        <label className="check"><input type="checkbox" checked={look.chrome_delete} onChange={(e) => set({ chrome_delete: e.target.checked })} />Black out chrome</label>
      </fieldset>
      <button className="link" onClick={onReset} disabled={!changed}>Back to original</button>
    </div>);
}

function Details({ r }: { r: Report }) {
  const m = r.metrics, c = r.coverage;
  return (
    <div className="body details">
      <h3>Match to your photos</h3>
      <table><thead><tr><th /><th>First</th><th>Refined</th></tr></thead><tbody>
        <tr><th>Outline</th><td>{pct(m.initial.iou)}</td><td>{pct(m.refined.iou)}</td></tr>
        <tr><th>Surface detail</th><td>{pct(m.initial.ssim)}</td><td>{pct(m.refined.ssim)}</td></tr></tbody></table>
      <h3>Where the surface comes from</h3>
      <div className="bar" aria-hidden><i className="seen" style={{ flex: c.observed }} /><i className="mirror" style={{ flex: c.inferred }} /><i className="guess" style={{ flex: c.uncertain }} /></div>
      <p>{pct(c.observed)} photographed, {pct(c.inferred)} mirrored, {pct(c.uncertain)} guessed</p>
      <h3>Corrections</h3>
      <ul>{r.refinements.map((x, i) => <li key={i} className={x.accepted ? "yes" : "no"}>{x.step}<small>{x.accepted ? "Kept" : "Rejected: it matched the photos less well or was unsupported"}{x.detail && `. ${x.detail}`}</small></li>)}</ul>
      <h3>Run</h3>
      <p>{r.seconds} s with {r.backend}, up to {r.memory.peak_process_gb} GB of memory</p>
      <ul className="times">{r.stages.map((s) => <li key={s.name}>{s.name}<span>{s.seconds.toFixed(1)} s</span></li>)}</ul>
      {r.backend.startsWith("Stable") && <p className="why">Powered by Stability AI</p>}
      {r.notes.map((n) => <p key={n} className="why">{n}</p>)}
    </div>);
}
