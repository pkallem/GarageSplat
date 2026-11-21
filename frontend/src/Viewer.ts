import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { STOCK, wheelUrl, type Look } from "./api";

export type Compare = "none" | "refinement" | "look";
const FINISH: Record<string, [number, number, number]> = { gloss: [0.15, 0.38, 1], metallic: [0.55, 0.34, 1], satin: [0.3, 0.55, 0.15], matte: [0.05, 0.85, 0] };
const BACKDROP = new THREE.Color("#cfd4d5");

/** Studio: overhead softbox, two long side strips and a dim floor, prefiltered for reflections. */
function studio(renderer: THREE.WebGLRenderer): THREE.Texture {
  const s = new THREE.Scene();
  s.background = new THREE.Color(0.42, 0.43, 0.44);
  const panel = (w: number, h: number, i: number, p: [number, number, number]) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(i, i, i), side: THREE.DoubleSide }));
    m.position.set(...p);
    m.lookAt(0, 0, 0);
    s.add(m);
  };
  panel(9, 4, 5.5, [0, 7, 0]);
  panel(12, 1.1, 5, [8, 3.2, 0]);
  panel(12, 1.1, 4, [-8, 3.2, 0]);
  panel(5, 2.2, 2.2, [0, 3, 9]);
  panel(5, 2.2, 1.8, [0, 3, -9]);
  const floor = new THREE.Mesh(new THREE.CircleGeometry(30, 48), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.24, 0.24, 0.25) }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -1;
  s.add(floor);
  const gen = new THREE.PMREMGenerator(renderer);
  const t = gen.fromScene(s, 0.03).texture;
  gen.dispose();
  return t;
}

function contactShadow(): THREE.Mesh {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 512;
  const g = c.getContext("2d")!;
  g.filter = "blur(22px)";
  g.fillStyle = "rgba(10,12,14,.78)";
  g.beginPath(); g.roundRect(62, 60, 132, 392, 46); g.fill();
  const m = new THREE.Mesh(new THREE.PlaneGeometry(3.3, 5.75), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.position.y = 0.002;
  return m;
}

/** The same repaint as materials.recolour() on the server, evaluated per pixel. */
const LOOK_GLSL = /* glsl */ `
  vec4 gm = texture2D(uMasks, vMapUv);
  vec3 s = pow(max(diffuseColor.rgb, 0.0), vec3(1.0 / 2.2));
  float y = dot(s, vec3(0.2126, 0.7152, 0.0722));
  if (uPaintOn > 0.5) {
    float yb = dot(uBase, vec3(0.2126, 0.7152, 0.0722));
    s = mix(s, clamp(uPaint * clamp(1.0 + (y - yb) / max(yb, 0.35), 0.0, 1.35), 0.0, 1.0), gm.r);
  }
  s = mix(s, s * 0.12 + 0.012, gm.g * uTint);
  s = mix(s, vec3(0.03 + 0.10 * y), gm.b * uChrome);
  if (uTrust > 0.5) s = mix(vec3(y), texture2D(uProvenance, vMapUv).rgb, 0.72);
  diffuseColor.rgb = pow(s, vec3(2.2));
`;

export class Viewer {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(28, 1, 0.1, 100);
  private controls: OrbitControls;
  private initial = new THREE.Group();
  private refined = new THREE.Group();
  private uniforms = {
    uMasks: { value: null as THREE.Texture | null }, uProvenance: { value: null as THREE.Texture | null },
    uPaint: { value: new THREE.Vector3() }, uBase: { value: new THREE.Vector3(1, 1, 1) },
    uPaintOn: { value: 0 }, uTint: { value: 0 }, uChrome: { value: 0 }, uTrust: { value: 0 },
  };
  private paint: THREE.MeshPhysicalMaterial | null = null;
  private wheelMats: { m: THREE.MeshStandardMaterial; stock: THREE.Texture | null }[] = [];
  private wheelTex = new Map<string, THREE.Texture>();
  private lifted: THREE.Object3D[] = [];
  private look: Look = STOCK;
  private compare: Compare = "none";
  private split = 0.5;
  private dirty = true;
  private ro: ResizeObserver;
  private generation = 0;

  constructor(private host: HTMLElement, zoom = true) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    host.appendChild(this.renderer.domElement);
    this.renderer.domElement.setAttribute("aria-label", "3D model. Drag to rotate, scroll to zoom.");
    this.scene.background = BACKDROP;
    this.scene.fog = new THREE.Fog(BACKDROP, 14, 34);
    this.scene.environment = studio(this.renderer);
    this.scene.environmentIntensity = 0.95;
    const floor = new THREE.Mesh(new THREE.CircleGeometry(40, 64), new THREE.MeshBasicMaterial({ color: "#c3c9ca" }));
    floor.rotation.x = -Math.PI / 2;
    this.scene.add(floor, contactShadow(), this.initial, this.refined);
    this.camera.position.set(5.6, 2.1, 7.4);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.08, minDistance: 4, maxDistance: 16, maxPolarAngle: 1.54, enablePan: false, autoRotateSpeed: 1.1 });
    this.controls.enableZoom = zoom; // on a scrolling page the wheel must scroll the page
    this.controls.target.set(0, 0.62, 0);
    this.controls.addEventListener("change", () => (this.dirty = true));
    this.controls.addEventListener("start", () => (this.controls.autoRotate = false));
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      if (this.dirty || this.controls.autoRotate) this.draw();
    });
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    // keep the whole vehicle in frame on narrow screens
    this.camera.fov = w / h > 1.25 ? 28 : Math.min(60, (2 * Math.atan((Math.tan((14 * Math.PI) / 180) * 1.25) / (w / h)) * 180) / Math.PI);
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  private clear(g: THREE.Group) {
    g.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        o.geometry.dispose();
        for (const m of [o.material].flat()) { (m as THREE.MeshStandardMaterial).map?.dispose(); m.dispose(); }
      }
    });
    g.clear();
  }

  private texture(url: string, srgb: boolean): Promise<THREE.Texture> {
    return new THREE.TextureLoader().loadAsync(url).then((t) => {
      t.flipY = false;
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.anisotropy = 8;
      return t;
    });
  }

  /** Swing gently around the current view: the photographed side is the one worth showing. */
  sway(range = 0.75) {
    const middle = this.controls.getAzimuthalAngle();
    this.spin(true);
    this.controls.addEventListener("change", () => {
      let d = this.controls.getAzimuthalAngle() - middle;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      if (Math.abs(d) > range) this.controls.autoRotateSpeed = Math.sign(d) * 1.1; // positive speed lowers the angle
    });
  }
  spin(on: boolean) { this.controls.autoRotate = on && !matchMedia("(prefers-reduced-motion: reduce)").matches; this.dirty = true; }

  async showInitial(url: string) {
    const gen = this.generation;
    const g = await new GLTFLoader().loadAsync(url);
    if (gen !== this.generation) return;
    this.clear(this.initial);
    this.initial.add(g.scene);
    if (!this.refined.children.length) this.controls.autoRotate = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.dirty = true;
  }

  async showRefined(files: (name: string) => string, paint: number[], azimuth: number) {
    const gen = this.generation;
    const [g, masks, prov] = await Promise.all([
      new GLTFLoader().loadAsync(files("refined.glb")), this.texture(files("masks.png"), false), this.texture(files("provenance.png"), false)]);
    if (gen !== this.generation) return;
    this.clear(this.refined);
    this.wheelMats = []; this.lifted = []; this.paint = null;
    this.uniforms.uMasks.value = masks;
    this.uniforms.uProvenance.value = prov;
    this.uniforms.uBase.value.fromArray(paint);
    g.scene.traverse((o) => {
      if (o.name === "Body" || o.name === "WheelWells") this.lifted.push(o);
      if (!(o instanceof THREE.Mesh)) return;
      const m = o.material as THREE.MeshPhysicalMaterial;
      if (m.map) m.map.anisotropy = 8;
      if (m.name === "Paint") this.paint = m;
      if (/^(Rubber|Alloy)_/.test(m.name)) {
        if (!this.wheelMats.some((w) => w.m === m)) this.wheelMats.push({ m, stock: m.map });
      } else if (m.map) {
        m.onBeforeCompile = (sh) => {
          Object.assign(sh.uniforms, this.uniforms);
          sh.fragmentShader = `uniform sampler2D uMasks, uProvenance; uniform vec3 uPaint, uBase; uniform float uPaintOn, uTint, uChrome, uTrust;\n` +
            sh.fragmentShader.replace("#include <map_fragment>", `#include <map_fragment>\n{${LOOK_GLSL}}`);
        };
        m.customProgramCacheKey = () => "look";
      }
    });
    this.refined.add(g.scene);
    this.controls.autoRotate = false;
    // open on the photographed side, slightly off-axis when that is a flat front or side view
    const a = ((azimuth + (Math.round(azimuth / 45) % 2 ? 0 : 35)) * Math.PI) / 180;
    this.camera.position.set(9.3 * Math.sin(a), 2.1, 9.3 * Math.cos(a));
    this.dirty = true;
  }

  setLook(look: Look) {
    this.look = look;
    if (look.wheels !== "original" && !this.wheelTex.has(look.wheels))
      this.texture(wheelUrl(look.wheels), true).then((t) => { this.wheelTex.set(look.wheels, t); this.dirty = true; });
    this.dirty = true;
  }
  setCompare(c: Compare) { this.compare = c; this.dirty = true; }
  setSplit(x: number) { this.split = x; this.dirty = true; }
  setTrust(on: boolean) { this.uniforms.uTrust.value = on ? 1 : 0; this.dirty = true; }

  private apply(l: Look) {
    const u = this.uniforms;
    u.uPaintOn.value = l.paint ? 1 : 0;
    if (l.paint) u.uPaint.value.set(...([1, 3, 5].map((i) => parseInt(l.paint!.slice(i, i + 2), 16) / 255) as [number, number, number]));
    u.uTint.value = l.tint;
    u.uChrome.value = l.chrome_delete ? 1 : 0;
    if (this.paint) [this.paint.metalness, this.paint.roughness, this.paint.clearcoat] = FINISH[l.finish];
    const t = l.wheels === "original" ? null : this.wheelTex.get(l.wheels);
    for (const w of this.wheelMats) w.m.map = t ?? w.stock;
    for (const o of this.lifted) o.position.y = l.ride_height;
  }

  private draw() {
    this.dirty = false;
    const { clientWidth: w, clientHeight: h } = this.host;
    const r = this.renderer, hasRefined = this.refined.children.length > 0;
    const pass = (initial: boolean, look: Look) => {
      this.initial.visible = initial; this.refined.visible = !initial;
      this.apply(look);
      r.render(this.scene, this.camera);
    };
    if (!hasRefined || this.compare === "none") {
      r.setScissorTest(false);
      pass(!hasRefined, this.look);
      return;
    }
    const x = Math.round(w * this.split);
    r.setScissorTest(true);
    r.setScissor(0, 0, x, h);
    pass(this.compare === "refinement", this.compare === "refinement" ? this.look : STOCK);
    r.setScissor(x, 0, w - x, h);
    pass(false, this.look);
    r.setScissorTest(false);
  }

  reset() {
    this.generation++;
    this.clear(this.initial);
    this.clear(this.refined);
    this.setLook(STOCK);
  }

  dispose() {
    this.generation++;
    this.renderer.setAnimationLoop(null);
    this.ro.disconnect();
    this.controls.dispose();
    this.clear(this.initial); this.clear(this.refined);
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
