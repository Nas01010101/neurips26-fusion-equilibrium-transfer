// Zoom from the MAST machine down to one deuterium atom, 12 orders of magnitude, at one point of
// the plasma edge. Each length scale is its own scene; near a boundary both neighbouring scenes are
// rendered at the same view width and cross-dissolved. Machine: machine.js. Plasma scales: computed
// below from measured Te and ne at the zoom point. Source numbers [n] match the list in zoom.html.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { machine, setupRenderer, makeComposer } from "./machine.js";

const E = 1.602176634e-19, ME = 9.1093837e-31, MD = 3.3435838e-27, EPS0 = 8.8541878e-12, A0 = 5.29177e-11;
// Zoom point: outer midplane, R = 1.30 m. Te and ne are the Thomson measurement of MAST shot 28348
// at t = 140 ms (starter-kit input columns thomson_core_*). B is the vacuum toroidal field, design
// value 0.52 T at R = 0.85 m scaled as 1/R. Ti = Te is assumed.
const PT = { R: 1.30, Te: 59, ne: 2.5e19 };
const TE_PROF = [[1.10, 295], [1.20, 161], [1.30, 59], [1.35, 26]];  // same Thomson frame
const B = 0.52 * 0.85 / PT.R;
const vth = m => Math.sqrt(2 * PT.Te * E / m);
const RHO_I = MD * vth(MD) / (E * B), RHO_E = ME * vth(ME) / (E * B);
const LD = Math.sqrt(EPS0 * PT.Te / (PT.ne * E));
const GAP = PT.ne ** (-1 / 3);
const ND = 4 / 3 * Math.PI * LD ** 3 * PT.ne;
const WI = E * B / MD, WE = E * B / ME;  // gyro-frequencies, rad/s

const len = m => {
  for (const [f, u] of [[1, "m"], [1e-2, "cm"], [1e-3, "mm"], [1e-6, "µm"], [1e-9, "nm"], [1e-12, "pm"]])
    if (m >= f * 0.999) { const x = m / f; return `${x >= 10 ? x.toFixed(0) : x.toFixed(1)} ${u}`; }
  return `${(m / 1e-15).toFixed(1)} fm`;
};
const sci = x => { const e = Math.floor(Math.log10(x)); return `${(x / 10 ** e).toFixed(1)}×10<sup>${e}</sup>`; };
let seed = 11;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

function dot() {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const x = c.getContext("2d"), g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.3, "rgba(255,255,255,0.55)"); g.addColorStop(1, "rgba(255,255,255,0)");
  x.fillStyle = g; x.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
const DOT = dot();
const points = (pos, color, size, atten = false, opacity = 1) => new THREE.Points(
  Object.assign(new THREE.BufferGeometry(), {}).setAttribute("position", new THREE.BufferAttribute(pos, 3)),
  new THREE.PointsMaterial({ map: DOT, color, size, sizeAttenuation: atten, transparent: true, opacity,
    depthWrite: false, blending: THREE.AdditiveBlending }));

const RAMP = [[0, [1.0, 0.95, 0.80]], [0.4, [1.0, 0.69, 0.41]], [0.7, [0.95, 0.38, 0.49]], [1, [0.49, 0.18, 0.56]]];
const ramp = v => {
  v = Math.min(1, Math.max(0, v));
  for (let i = 1; i < RAMP.length; i++) if (v <= RAMP[i][0]) {
    const [a, ca] = RAMP[i - 1], [b, cb] = RAMP[i], w = (v - a) / (b - a);
    return ca.map((x, k) => x + (cb[k] - x) * w);
  }
  return RAMP[RAMP.length - 1][1];
};
// ---- Gyrating particles: helices around B (scene z axis), trails computed from the orbit ----
function swarm(s, unit, list, color, slow, K = 90, opacity = 0.9) {
  const heads = new Float32Array(list.length * 3), lines = [];
  for (const p of list) {
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(K * 3), 3));
    const ln = new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.55 * opacity })); s.add(ln); lines.push(ln);
  }
  const hp = points(heads, color, 9, false, opacity); s.add(hp);
  const box = 5;  // wrap z within +-box scene units
  return t => {
    const tr = t / slow;
    list.forEach((p, i) => {
      const a = lines[i].geometry.attributes.position.array, dt = p.trail / K;
      let z0 = ((p.z + p.vpar * tr / unit + box) % (2 * box) + 2 * box) % (2 * box) - box;
      for (let k = 0; k < K; k++) {
        const tk = tr - k * dt, ph = p.sign * p.w * tk + p.ph;
        a[3 * k] = p.x + p.rho / unit * Math.cos(ph); a[3 * k + 1] = p.y + p.rho / unit * Math.sin(ph); a[3 * k + 2] = z0 - p.vpar * k * dt / unit;
        if (k === 0) heads.set([a[0], a[1], a[2]], 3 * i);
      }
      lines[i].geometry.attributes.position.needsUpdate = true;
    });
    hp.geometry.attributes.position.needsUpdate = true;
  };
}
function maxwell(m, w, sign, n, spread, unit, turns) {
  const sig = Math.sqrt(PT.Te * E / m);
  return Array.from({ length: n }, (_, i) => {
    const vperp = sig * Math.hypot(gauss(), gauss()), vpar = sig * gauss();
    return { x: i ? (rnd() - 0.5) * spread : 0, y: i ? (rnd() - 0.5) * spread : 0, z: (rnd() - 0.5) * 8,
      rho: i ? vperp / w : m * vth(m) / (E * B), vpar: i ? vpar : 0.4 * vth(m), w, sign, ph: rnd() * 6.28, trail: turns * 2 * Math.PI / w };
  });
}
const plasmaScene = bg => { const s = new THREE.Scene(); s.background = new THREE.Color(bg); return s; };

// ---- Levels: s = log10(width of view in metres) ----
function levels(D, renderer) {
  const mach = machine(D, renderer), f = mach.f;
  const TH = Math.atan(f.a / (f.q95 * PT.R));
  const L = [];
  L.push({ name: "MAST, cut open", top: 1.2, bot: -0.5, unit: 1, scene: mach.scene, tick: mach.tick,
    text: `Steel vacuum vessel 4.0 m wide and 4.4 m tall [1], drawn see-through. Inside: the graphite-tiled centre column around a copper rod of 24 wedge conductors [6], the solenoid, and the poloidal-field coils in their cases [7] at the conductor positions shipped with the challenge inputs; the cut faces show the copper turns. The 12 copper toroidal-field limbs return outside the vessel at R = 2.09 m [2]. The plasma is our predicted equilibrium for private-test shot 0000 (q<sub>95</sub> = ${f.q95.toFixed(1)}). Its glow is a layer about 1 cm thick on the last closed flux surface, where neutrals from the wall are ionised and emit D<sub>α</sub> light [3]; that surface is ${(2.0 - mach.lcfsR).toFixed(2)} m from the wall at the midplane. The white ring marks the zoom point, R = ${PT.R.toFixed(2)} m.` });

  { // field lines near the zoom point, coloured by measured Te
    const unit = 10 ** -0.5 / 10, s = plasmaScene(0x0a0c10), g = new THREE.Group(); g.rotation.x = -TH; s.add(g);
    const pos = [], col = [], tmax = Math.log(TE_PROF[0][1]), tmin = Math.log(TE_PROF[3][1]);
    const te = R => { const P = TE_PROF; let i = 1; while (i < P.length - 1 && R > P[i][0]) i++;
      const [r0, a] = P[i - 1], [r1, b] = P[i], w = (R - r0) / (r1 - r0); return Math.exp(Math.log(a) + (Math.log(b) - Math.log(a)) * w); };
    for (let i = 0; i < 260; i++) {
      const x = (rnd() - 0.5) * 0.30, y = (rnd() - 0.5) * 0.30, c = ramp(1 - (Math.log(te(PT.R + x)) - tmin) / (tmax - tmin));
      pos.push(x / unit, y / unit, -0.5 / unit, x / unit, y / unit, 0.5 / unit); col.push(...c, ...c);
    }
    const lg = new THREE.BufferGeometry(); lg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); lg.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    g.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.7, blending: THREE.AdditiveBlending })));
    const N = 1500, pp = new Float32Array(N * 3), sp = new Float32Array(N);
    for (let i = 0; i < N; i++) { const k = Math.floor(rnd() * 260) * 6; pp.set([pos[k], pos[k + 1], (rnd() - 0.5) / unit], 3 * i); sp[i] = (0.5 + rnd()) * (rnd() < 0.5 ? 1 : -1); }
    const pts = points(pp, 0xffe6f2, 5, false, 0.8); g.add(pts);
    L.push({ name: "Field lines at the edge", top: -0.5, bot: -1.7, unit, scene: s,
      tick(t, dt) { for (let i = 0; i < N; i++) { let z = pp[3 * i + 2] + sp[i] * dt * 2; if (z > 0.5 / unit) z -= 1 / unit; if (z < -0.5 / unit) z += 1 / unit; pp[3 * i + 2] = z; } pts.geometry.attributes.position.needsUpdate = true; },
      text: `Here B = ${B.toFixed(2)} T and runs almost around the torus, at a pitch angle of about ${(TH * 180 / Math.PI).toFixed(1)}°, estimated as tan θ = a / (q<sub>95</sub> R). B is the vacuum field, 0.52 T at R = 0.85 m [2], scaled as 1/R. Colour is the electron temperature measured by Thomson scattering [4]: ${TE_PROF[0][1]} eV at R = ${TE_PROF[0][0].toFixed(2)} m, falling to ${TE_PROF[3][1]} eV at ${TE_PROF[3][0].toFixed(2)} m. Ions and electrons stream along the lines.` });
  }
  { // ions gyrating
    const unit = 10 ** -1.7 / 10, s = plasmaScene(0x0e0810), g = new THREE.Group(); g.rotation.x = -TH; s.add(g);
    const slow = 1.5 * WI / (2 * Math.PI);
    const tick = swarm(g, unit, maxwell(MD, WI, -1, 26, 0.012 / unit, unit, 2.5), 0xffb070, slow);
    L.push({ name: "Deuterium ions", top: -1.7, bot: -3.0, unit, scene: s, tick,
      text: `Each deuteron circles a field line. At Te = Ti = ${PT.Te} eV its Larmor radius is ρ<sub>i</sub> = m<sub>i</sub>v<sub>⊥</sub>/(eB) = ${len(RHO_I)}, with v<sub>⊥</sub> = √(2T/m<sub>i</sub>) [5]. It turns at f = eB/(2πm<sub>i</sub>) = ${(WI / 2 / Math.PI / 1e6).toFixed(1)} MHz. Time is slowed ${sci(slow)} times.` });
  }
  { // electrons gyrating, one ion arc passing
    const unit = 10 ** -3.0 / 10, s = plasmaScene(0x0b0910), g = new THREE.Group(); g.rotation.x = -TH; s.add(g);
    const slow = 2 * WE / (2 * Math.PI);
    const te = swarm(g, unit, maxwell(ME, WE, 1, 30, 0.0008 / unit, unit, 2.5), 0x7fd8ff, slow);
    const ti = swarm(g, unit, [{ x: -RHO_I / unit + 1.5, y: 0, z: 0, rho: RHO_I, vpar: 0, w: WI, sign: -1, ph: 0, trail: 1e-8 }], 0xffb070, slow, 60);
    L.push({ name: "Electrons", top: -3.0, bot: -4.3, unit, scene: s, tick: (t, dt) => { te(t); ti(t); },
      text: `Electrons are 3,670 times lighter than deuterons: ρ<sub>e</sub> = ${len(RHO_E)} and f = eB/(2πm<sub>e</sub>) = ${(WE / 2 / Math.PI / 1e9).toFixed(1)} GHz. At this scale an ion orbit (orange) is a near-straight arc. Time is slowed ${sci(slow)} times.` });
  }
  { // Debye sphere
    const unit = 10 ** -4.3 / 10, s = plasmaScene(0x0a0a10), half = 25e-6, N = 16000;
    const per = Math.round(PT.ne * (2 * half) ** 3 / N);
    for (const [c, op] of [[0xffb070, 0.8], [0x7fd8ff, 0.8]]) {
      const p = new Float32Array(N * 3); for (let i = 0; i < 3 * N; i++) p[i] = (rnd() - 0.5) * 2 * half / unit; s.add(points(p, c, 3.2, false, op));
    }
    s.add(new THREE.Mesh(new THREE.SphereGeometry(LD / unit, 18, 10), new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.08 })));
    s.add(points(new Float32Array([0, 0, 0]), 0xffd090, 22));
    L.push({ name: "Debye sphere", top: -4.3, bot: -5.6, unit, scene: s, tick() {},
      text: `Beyond the Debye length λ<sub>D</sub> = √(ε<sub>0</sub>T<sub>e</sub>/(n<sub>e</sub>e<sup>2</sup>)) = ${len(LD)} (sphere) a charge is screened by the particles around it [5]. N<sub>D</sub> = (4/3)πλ<sub>D</sub><sup>3</sup>n<sub>e</sub> = ${sci(ND)} electrons share this sphere; here each dot stands for ${per}.` });
  }
  { // individual particles at true density
    const unit = 10 ** -5.6 / 10, s = plasmaScene(0x08080d), half = 1.5e-6, n = Math.round(PT.ne * (2 * half) ** 3), hs = half / unit;
    const sets = [[MD, 0xffb070], [ME, 0x7fd8ff]].map(([m, c]) => {
      const p = new Float32Array(n * 3), v = new Float32Array(n * 3), sig = Math.sqrt(PT.Te * E / m) / unit;
      for (let i = 0; i < 3 * n; i++) { p[i] = (rnd() - 0.5) * 2 * hs; v[i] = sig * gauss(); }
      const o = points(p, c, 6, false, 1); s.add(o); return { p, v, o };
    });
    s.add(points(new Float32Array([0, 0, 0]), 0xffffff, 16));
    const slow = 6 / (2 * half / vth(ME));
    L.push({ name: "Individual particles", top: -5.6, bot: -8.0, unit, scene: s,
      tick(t, dt) { for (const { p, v, o } of sets) { for (let i = 0; i < p.length; i++) { let x = p[i] + v[i] * dt / slow; if (x > hs) x -= 2 * hs; if (x < -hs) x += 2 * hs; p[i] = x; } o.geometry.attributes.position.needsUpdate = true; } },
      text: `At n<sub>e</sub> = ${sci(PT.ne)} m<sup>−3</sup> neighbours sit n<sub>e</sub><sup>−1/3</sup> = ${len(GAP)} apart. This ${len(2 * half)} box holds the true count: ${n} deuterons (orange) and ${n} electrons (blue), electrons moving √(m<sub>i</sub>/m<sub>e</sub>) = 61 times faster. The white dot is a neutral deuterium atom, recycled from the wall. Time is slowed ${sci(slow)} times.` });
  }
  { // the atom
    const unit = 1e-9 / 10, s = plasmaScene(0x050608), N = 24000, p = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {  // radius from |psi_1s|^2 r^2, a Gamma(3, a0/2) distribution
      const r = -(A0 / 2) * Math.log(rnd() * rnd() * rnd() + 1e-300) / unit, u = 2 * rnd() - 1, ph = 2 * Math.PI * rnd(), q = Math.sqrt(1 - u * u);
      p.set([r * q * Math.cos(ph), r * u, r * q * Math.sin(ph)], 3 * i);
    }
    s.add(points(p, 0x6fb8ff, 2.5, false, 0.45));
    const nuc = 0.85e-12 / unit;  // proton radius 0.85 fm drawn 1000 times larger
    for (const [x, c] of [[-nuc, 0xff5a4a], [nuc, 0xd8dde3]]) { const m = new THREE.Mesh(new THREE.SphereGeometry(nuc, 24, 16), new THREE.MeshBasicMaterial({ color: c })); m.position.x = x; s.add(m); }
    const ring = new THREE.Line(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 129 }, (_, i) => new THREE.Vector3(A0 / unit * Math.cos(i / 64 * Math.PI), A0 / unit * Math.sin(i / 64 * Math.PI), 0))),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }));
    s.add(ring);
    L.push({ name: "A deuterium atom", top: -8.0, bot: -10.6, unit, scene: s, tick(t) { s.rotation.y = t * 0.15; ring.rotation.y = -s.rotation.y; },
      text: `Ground state. The electron's probability cloud peaks at the Bohr radius, ${len(A0)} (ring). The nucleus, one proton (red) and one neutron, is about 4 fm across and is drawn 1,000 times too large to be visible. In a ${PT.Te} eV plasma this atom is ionised within about a microsecond (rate coefficient near 3×10<sup>−14</sup> m<sup>3</sup>/s).` });
  }
  return L;
}

// Two linear HDR render targets and a full-screen mix, routed through EffectComposer + UnrealBloomPass + OutputPass.
function dissolver(renderer, cam) {
  const samples = renderer.capabilities.isWebGL2 ? 4 : 0;
  const rt = [0, 1].map(() => new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples }));
  const mat = new THREE.ShaderMaterial({
    uniforms: { a: { value: rt[0].texture }, b: { value: rt[1].texture }, w: { value: 0 } },
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: `uniform sampler2D a; uniform sampler2D b; uniform float w; varying vec2 vUv;
      void main() { gl_FragColor = mix(texture2D(a, vUv), texture2D(b, vUv), w); }`,
    depthTest: false, depthWrite: false,
  });
  const mixScene = new THREE.Scene(), mixCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  mixScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat));
  const { composer, resize } = makeComposer(renderer, mixScene, mixCam);
  const renderPass = composer.passes[0];
  return {
    size(w, h, pr) { rt.forEach(r => r.setSize(w * pr, h * pr)); resize(w, h, pr); },
    draw(k, s, c) { renderer.setRenderTarget(rt[k]); renderer.render(s, c); },
    direct(s) { renderPass.scene = s; renderPass.camera = cam; composer.render(); },
    show(w) { mat.uniforms.w.value = w; renderPass.scene = mixScene; renderPass.camera = mixCam; composer.render(); },
  };
}

function start(D) {
  const root = document.getElementById("view");
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch { root.classList.add("failed"); return; }
  setupRenderer(renderer);
  root.prepend(renderer.domElement);
  const cam = new THREE.PerspectiveCamera(40, 1, 0.01, 100), K = 1 / (2 * Math.tan(20 * Math.PI / 180));
  const L = levels(D, renderer), TOP = L[0].top, BOT = L[L.length - 1].bot, mix = dissolver(renderer, cam);
  const ctl = new OrbitControls(cam, renderer.domElement);
  ctl.enableZoom = false; ctl.enablePan = false; ctl.enableDamping = true;
  const C = new THREE.Vector3(0.6, 0, -0.4), P = new THREE.Vector3(1.30, 0, 0);
  ctl.target.copy(C); cam.position.set(5.2, 2.6, -7.4); ctl.update();
  let s = 0.85, goal = null, last = performance.now(), cur = -1;
  const $ = id => document.getElementById(id), slider = $("s");
  slider.min = BOT; slider.max = TOP; slider.step = 0.01;
  const ruler = $("ruler");
  ruler.innerHTML = L.map(l => `<span style="flex:${l.top - l.bot}" title="${l.name}">${l.name}</span>`).join("");
  const set = v => { s = Math.min(TOP, Math.max(BOT, v)); slider.value = s; };
  slider.addEventListener("input", () => { goal = null; set(+slider.value); });
  renderer.domElement.addEventListener("wheel", e => { e.preventDefault(); goal = null; set(s + e.deltaY * 0.0015); }, { passive: false });
  const idx = () => L.findIndex(l => s <= l.top + 1e-9 && s > l.bot - 1e-9);
  $("in").onclick = () => { const i = idx(); goal = i < L.length - 1 ? (L[i + 1].top + L[i + 1].bot) / 2 + 0.25 : BOT; };
  $("out").onclick = () => { const i = idx(); goal = i > 0 ? (L[i - 1].top + L[i - 1].bot) / 2 + 0.25 : TOP; };
  $("dive").onclick = () => { goal = BOT; };
  addEventListener("keydown", e => { if (e.key === "+" || e.key === "=") $("in").click(); if (e.key === "-") $("out").click(); });
  const size = () => {
    const w = root.clientWidth, h = root.clientHeight, pr = renderer.getPixelRatio();
    if (!w || !h) return;
    renderer.setSize(w, h); mix.size(w, h, pr); cam.aspect = w / h; cam.updateProjectionMatrix();
  };
  addEventListener("resize", size); size();
  // A portrait screen is narrow, so start wider to fit the 4.4 m vessel height.
  set(s + Math.log10(Math.max(1, 0.65 / cam.aspect)));

  // Put the camera for level k at view width 10^s, keeping the orbit direction.
  const place = (k, dir, width) => {
    const tgt = k === 0 ? C.clone().lerp(P, 1 - THREE.MathUtils.smoothstep(s, -0.4, 0.8)) : new THREE.Vector3();
    // Portrait: the caption card sits at the bottom, so aim below the machine to lift it on screen.
    if (k === 0 && cam.aspect < 1) tgt.y -= 0.09 * width;
    const d = width * K / L[k].unit;
    ctl.target.copy(tgt); cam.position.copy(tgt).addScaledVector(dir, d);
    cam.near = d * 0.01; cam.far = d * (k === 0 ? 8 : 60); cam.updateProjectionMatrix();
  };
  const BAND = 0.15;  // decades on each side of a boundary over which two scenes are blended
  renderer.setAnimationLoop(now => {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    const t = now / 1000;
    if (goal !== null) { const d = goal - s, st = Math.sign(d) * Math.min(Math.abs(d), dt * 0.9); set(s + st); if (Math.abs(d) < 1e-3) goal = null; }
    const i = Math.max(0, idx()), lv = L[i], width = 10 ** s;
    if (i !== cur) { cur = i; $("title").textContent = lv.name; $("text").innerHTML = lv.text; [...ruler.children].forEach((c, k) => c.classList.toggle("on", k === i)); }
    // Neighbour j and its weight: 0.5 at the boundary, 0 at BAND decades inside level i.
    let j = -1, w = 0;
    if (i > 0 && lv.top - s < BAND) { j = i - 1; w = 0.5 * (1 - (lv.top - s) / BAND); }
    else if (i < L.length - 1 && s - lv.bot < BAND) { j = i + 1; w = 0.5 * (1 - (s - lv.bot) / BAND); }
    place(i, cam.position.clone().sub(ctl.target).normalize(), width);
    ctl.update();
    const dir = cam.position.clone().sub(ctl.target).normalize();
    lv.tick(t, dt, width);
    $("wv").textContent = len(width);
    if (j < 0) { mix.direct(lv.scene); return; }
    L[j].tick(t, dt, width);
    place(j, dir, width); mix.draw(1, L[j].scene, cam);
    place(i, dir, width); mix.draw(0, lv.scene, cam);
    mix.show(w);
  });
}

fetch("figures/shot_replay.json").then(r => r.json()).then(start).catch(() => document.getElementById("view").classList.add("failed"));
