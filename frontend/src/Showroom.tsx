import { useEffect, useRef, useState } from "react";
import { api, type DemoCar, type Status } from "./api";
import { Studio } from "./App";
import { Viewer } from "./Viewer";

/** The hosted page: finished reconstructions, viewable without the Mac app. */
export function Showroom() {
  const [cars, setCars] = useState<DemoCar[]>([]);
  const [open, setOpen] = useState<Status | null>(null);
  const [error, setError] = useState("");

  useEffect(() => { api.cars().then(setCars).catch(() => setError("The cars could not be loaded. Reload the page to try again.")); }, []);
  useEffect(() => {
    const go = () => {
      const id = location.hash.slice(1);
      if (cars.some((c) => c.id === id)) api.demo(id).then(setOpen).catch(() => setError("That car could not be loaded."));
      else setOpen(null);
    };
    if (cars.length) go();
    addEventListener("hashchange", go);
    return () => removeEventListener("hashchange", go);
  }, [cars]);

  if (open) return <Studio key={open.id} job={open} onNew={() => { location.hash = ""; }} />;
  return (
    <main className="showroom">
      <section className="opening">
        <Turntable car={cars[0]} />
        <div className="words">
          <p className="brand">GarageSplat</p>
          <h1>Walk around your car. Get it in 3D.</h1>
          <p>These cars were rebuilt from ordinary photos, on a Mac. Pick one to spin it, repaint it and see which parts were guessed.</p>
          {cars[0] && <a className="go" href={`#${cars[0].id}`}>Open the {cars[0].name}</a>}
        </div>
      </section>
      {error && <p className="error" role="alert">{error}</p>}
      <section className="cars" aria-label="Cars">
        {cars.map((c) => (
          <a key={c.id} href={`#${c.id}`}>
            <span className="pair"><img src={`/demo/${c.id}/photo.jpg`} alt={`Photo of the ${c.name}`} /><img src={`/demo/${c.id}/render.jpg`} alt={`3D model of the ${c.name}`} /></span>
            <strong>{c.name}</strong><span>{c.photos === 1 ? "From one photo" : `From ${c.photos} photos`}</span>
          </a>))}
      </section>
      <footer>
        <p><strong>Your own car</strong> The rebuild runs on an Apple Silicon Mac, so uploads are not available on this page. Your photos never leave your computer.</p>
        <p><strong>Photos</strong> {cars.map((c, i) => <span key={c.id}>{i > 0 && "; "}{c.name} by <a href={c.source}>{c.credit}</a> ({c.licence})</span>)}. Models of CC BY-SA cars are shared under the same licence.</p>
      </footer>
    </main>);
}

function Turntable({ car }: { car?: DemoCar }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!car) return;
    let v: Viewer | null = null;
    try { v = new Viewer(host.current!, false); } catch { return; }
    api.demo(car.id).then((s) => v?.showRefined((n) => api.file(car.id, n), s.report!.paint, s.report!.views.find((x) => x.name === s.report!.primary)?.azimuth ?? 37)).then(() => v?.sway()).catch(() => {});
    return () => { v?.dispose(); v = null; };
  }, [car]);
  return <div className="turntable" ref={host} />;
}
