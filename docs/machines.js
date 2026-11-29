// Side-by-side 3D comparison of DIII-D (EFIT training label) and MAST (zero-shot prediction) on one
// metre scale in matte light-studio style (DeepMind research blog aesthetic).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { label, setLightStage, setupRenderer, addLightGround, inkedLight, fit } from "./machine.js";

const root = document.getElementById("machines3d");
const SPAN = 1.5 * Math.PI, PHI0 = -0.25 * Math.PI, M = 65;
const GAP = 4.9, SHIFT = -0.49;
const put = (a, i, R, Z, phi) => { a[3 * i] = R * Math.cos(phi); a[3 * i + 1] = Z; a[3 * i + 2] = R * Math.sin(phi); };
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

function fail() {
  if (!root) return;
  root.classList.add("failed");
  const img = document.createElement("img");
  img.src = "figures/two_machines.png";
  img.alt = "DIII-D training equilibrium beside zero-shot MAST prediction on one metre scale";
  root.replaceChildren(img);
}

function revolve(poly) {
  const k = poly.length / 2, pos = [], idx = [];
  for (let i = 0; i < M; i++) {
    const phi = PHI0 + SPAN * i / (M - 1);
    for (let j = 0; j < k; j++) { const o = []; put(o, 0, poly[2 * j], poly[2 * j + 1], phi); pos.push(...o); }
  }
  for (let i = 0; i < M - 1; i++) for (let j = 0; j < k; j++) {
    const a = i * k + j, b = i * k + (j + 1) % k;
    idx.push(a, b, a + k, b, b + k, a + k);
  }
  for (const i of [0, M - 1]) for (let j = 1; j < k - 1; j++) idx.push(i * k, i * k + j, i * k + j + 1);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function lines(v, color, opacity) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false }));
}

const ring = (c, phi) => {
  const v = [], n = c.length / 2;
  for (let j = 0; j < n; j++) {
    const a = [], b = [], q = (j + 1) % n;
    put(a, 0, c[2 * j], c[2 * j + 1], phi);
    put(b, 0, c[2 * q], c[2 * q + 1], phi);
    v.push(...a, ...b);
  }
  return v;
};

function plasmaShellMat(baseHex, coreHex, psiN, isEdge) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(baseHex) },
      uCore: { value: new THREE.Color(coreHex) },
      uPsiN: { value: psiN },
      uEdge: { value: isEdge ? 1.0 : 0.0 },
    },
    vertexShader: `
      attribute vec2 aPuv;
      varying vec3 vN;
      varying vec3 vV;
      varying vec2 vPuv;
      void main() {
        vPuv = aPuv;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal);
        vV = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uColor;
      uniform vec3 uCore;
      uniform float uPsiN;
      uniform float uEdge;
      varying vec3 vN;
      varying vec3 vV;
      varying vec2 vPuv;
      void main() {
        float mu = clamp(abs(dot(normalize(vN), normalize(vV))), 0.0, 1.0);
        float fil = 0.86 + 0.14 * sin(vPuv.x * 6.0 - vPuv.y * 8.0 - uTime * 1.8);
        float limb = pow(1.0 - mu, uEdge > 0.5 ? 2.2 : 1.4);
        float alpha = (uEdge > 0.5 ? (0.06 + 0.48 * limb) : (0.16 + 0.20 * (1.0 - uPsiN)) * (0.6 + 0.4 * mu)) * fil;
        vec3 col = mix(uColor, uCore, (1.0 - uPsiN) * 0.55);
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.78));
        #include <colorspace_fragment>
      }`,
    blending: THREE.NormalBlending,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

function buildMachine(m, levels, matsOut, isMast) {
  const g = new THREE.Group();
  const L = levels.length, edge = m.c[L - 1], n = edge.length / 2;
  const baseHex = isMast ? 0xe06a9e : 0x7fb8e8;
  const coreHex = isMast ? 0xf7c6dc : 0xd4ebfb;

  for (const p of m.coils) {
    const c = new THREE.Mesh(revolve(p));
    c.name = "coil_pf";
    g.add(inkedLight(c, { angle: 30 }));
  }

  // Layered matte translucent plasma shells.
  for (const idxShell of [0, 2, L - 1]) {
    const c = m.c[idxShell];
    const geo = new THREE.BufferGeometry(), idx = [], p = new Float32Array(n * M * 3), puv = new Float32Array(n * M * 2);
    for (let i = 0; i < M; i++) {
      const phi = PHI0 + SPAN * i / (M - 1);
      for (let j = 0; j < n; j++) {
        put(p, i * n + j, c[2 * j], c[2 * j + 1], phi);
        puv[2 * (i * n + j)] = phi;
        puv[2 * (i * n + j) + 1] = 2 * Math.PI * j / n;
      }
    }
    for (let i = 0; i < M - 1; i++) for (let j = 0; j < n; j++) {
      const a = i * n + j, b = i * n + (j + 1) % n;
      idx.push(a, a + n, b, b, a + n, b + n);
    }
    geo.setAttribute("position", new THREE.BufferAttribute(p, 3));
    geo.setAttribute("aPuv", new THREE.BufferAttribute(puv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const mat = plasmaShellMat(baseHex, coreHex, levels[idxShell], idxShell === L - 1);
    matsOut.push(mat);
    g.add(new THREE.Mesh(geo, mat));
  }

  // Cut faces & Thomson chords.
  const faceTint = isMast ? 0xa83a6e : 0x3f7fb8;
  const edgeTint = isMast ? 0xc2457f : 0x3d84c6;
  for (const phi of [PHI0, PHI0 + SPAN]) {
    const geo = new THREE.BufferGeometry(), idx = [], p = new Float32Array((1 + n) * 3);
    put(p, 0, m.axis[0], m.axis[1], phi);
    for (let j = 0; j < n; j++) { put(p, 1 + j, edge[2 * j], edge[2 * j + 1], phi); idx.push(0, 1 + j, 1 + (j + 1) % n); }
    geo.setAttribute("position", new THREE.BufferAttribute(p, 3));
    geo.setIndex(idx);
    g.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: faceTint, side: THREE.DoubleSide, transparent: true, opacity: 0.42, depthWrite: false })));
    m.c.forEach((c, k) => g.add(lines(ring(c, phi), k === L - 1 ? edgeTint : 0xffffff, k === L - 1 ? 0.95 : 0.65)));
    const tp = new Float32Array(m.thomson.R.length * 3);
    m.thomson.R.forEach((R, i) => put(tp, i, R, m.thomson.Z[i], phi));
    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.BufferAttribute(tp, 3));
    g.add(new THREE.Points(tg, new THREE.PointsMaterial({ color: 0x007b83, size: 0.055, transparent: true, opacity: 0.95 })));
  }

  const ax = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -2.2, 0), new THREE.Vector3(0, 2.2, 0)]),
    new THREE.LineDashedMaterial({ color: 0x80868b, dashSize: 0.07, gapSize: 0.07, transparent: true, opacity: 0.75 })
  );
  ax.computeLineDistances();
  g.add(ax);

  const t = label(m.name, 0.31, "#202124"); t.position.set(0, 2.75, 0); g.add(t);
  const s = label(m.label, 0.19, isMast ? "#9b2f5e" : "#2a5d8f"); s.position.set(0, 2.38, 0); g.add(s);
  return g;
}

function start(D) {
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch { return fail(); }
  setupRenderer(renderer);
  const canvas = renderer.domElement;
  canvas.setAttribute("aria-hidden", "true");
  root.prepend(canvas);

  const scene = new THREE.Scene();
  setLightStage(renderer, scene, 0xffffff);
  addLightGround(scene, -2.35, 6.2);

  const cam = new THREE.PerspectiveCamera(30, 1, 0.1, 80);
  cam.position.set(0, 2.1, -12.2);

  const mats = [];
  D.machines.forEach((m, i) => {
    const g = buildMachine(m, D.levels, mats, i === 1);
    g.position.x = (0.5 - i) * GAP + SHIFT;
    scene.add(g);
  });

  // 1-metre shared scale bar on the studio floor.
  const bar = lines([
    -0.5, -2.18, -1.2, 0.5, -2.18, -1.2,
    -0.5, -2.25, -1.2, -0.5, -2.11, -1.2,
    0.5, -2.25, -1.2, 0.5, -2.11, -1.2,
  ], 0x5f6368, 0.9);
  scene.add(bar);
  const bl = label("1 m", 0.21, "#202124");
  bl.position.set(0, -1.96, -1.2);
  scene.add(bl);

  const ctl = new OrbitControls(cam, canvas);
  ctl.target.set(0, 0.28, 0);
  ctl.enableDamping = true;
  ctl.enablePan = false;
  ctl.enableZoom = false;
  canvas.style.touchAction = "pan-y";

  let zoom = 1;
  const frame = () => {
    fit(cam, ctl, 9.6, 6.5);
    cam.position.sub(ctl.target).multiplyScalar(zoom).add(ctl.target);
  };
  const setZoom = z => { zoom = Math.max(0.45, Math.min(1.4, z)); frame(); };
  root.querySelector("[data-zoom=in]")?.addEventListener("click", () => setZoom(zoom / 1.25));
  root.querySelector("[data-zoom=out]")?.addEventListener("click", () => setZoom(zoom * 1.25));
  root.querySelector("[data-zoom=reset]")?.addEventListener("click", () => { cam.position.set(0, 2.1, -12.2); setZoom(1); });
  root.querySelectorAll("button").forEach(b => { b.disabled = false; });

  const size = () => {
    const w = root.clientWidth, h = root.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    cam.aspect = w / h;
    cam.updateProjectionMatrix();
    frame();
  };
  new ResizeObserver(size).observe(root);
  size();
  root.classList.add("ready");

  document.querySelectorAll("[data-m]").forEach(td => {
    const [i, k] = td.dataset.m.split(":");
    const m = D.machines[+i];
    const v = {
      R0: `${m.R0.toFixed(2)} m`,
      a: `${m.a.toFixed(2)} m`,
      A: (m.R0 / m.a).toFixed(2),
      kappa: m.kappa.toFixed(2),
      V: `${m.V.toFixed(1)} m³`,
      q95: m.q95.toFixed(1),
      betaN: m.betaN.toFixed(1),
      coils: String(m.coils.length),
    }[k];
    td.textContent = v ?? "–";
  });

  let visible = true;
  new IntersectionObserver(es => { visible = es[0].isIntersecting; }).observe(root);
  renderer.setAnimationLoop(now => {
    if (!visible || document.hidden) return;
    if (!still) {
      const t = now / 1000;
      for (const m of mats) m.uniforms.uTime.value = t;
    }
    ctl.update();
    renderer.render(scene, cam);
  });
}

if (root) {
  const io = new IntersectionObserver(es => {
    if (!es[0].isIntersecting) return;
    io.disconnect();
    fetch(root.dataset.src).then(r => r.ok ? r.json() : Promise.reject(r.status)).then(start).catch(fail);
  }, { rootMargin: "350px 0px" });
  io.observe(root);
}
