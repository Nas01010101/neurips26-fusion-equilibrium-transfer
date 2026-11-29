// Figure 1: full start-to-end 3D MAST discharge replay (shot 0000, 58 EFIT frames) in a matte
// light-studio scientific style (DeepMind research blog aesthetic). Realistic spherical-tokamak
// morphology: nearly transparent super-hot core, razor-thin optical-depth Balmer-alpha (D-alpha)
// separatrix sheath clinging to the centre column, upper and lower double-null X-point divertor
// leg curtains anchored to the predicted LCFS extrema, helical field lines at live q95, and the
// midplane Thomson scattering laser beam.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { hardware, SPAN, M, put, setLightStage, setupRenderer, addLightGround, fit } from "./machine.js";
import { VESSEL } from "./vessel.js";

const root = document.getElementById("mast3d");
const SKIP = ["tf_limbs"];
const NL = 32, PER = 8, SUB = 7, LEG_STEPS = 14;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

function fail() {
  root.classList.add("failed");
  const img = document.createElement("img");
  img.src = "figures/mast_flux_poster.png";
  img.alt = "Predicted flux surfaces for MAST private test shot 0000";
  root.replaceChildren(img);
}

// Scientific thermal plasma ramp on light studio paper: cool rose-slate at ramp-up to warm coral-gold core at peak betaN.
function thermalColor(psiN, heat, out = new THREE.Color()) {
  const h = Math.max(0, Math.min(1, heat));
  const core = new THREE.Color().setRGB(0.96 + 0.03 * h, 0.72 + 0.10 * h, 0.83 + 0.04 * h);
  const mid = new THREE.Color().setRGB(0.91 + 0.03 * h, 0.47 + 0.06 * h, 0.67 + 0.03 * h);
  const edge = new THREE.Color().setRGB(0.78 + 0.06 * h, 0.32 + 0.05 * h, 0.55 + 0.03 * h);
  if (psiN < 0.5) return out.copy(core).lerp(mid, psiN / 0.5);
  return out.copy(mid).lerp(edge, (psiN - 0.5) / 0.5);
}

// IRL tokamak optical-depth shader: hot core is faint/nearly clear; visible Balmer-alpha light is
// concentrated in a thin limb-brightened sheath around the separatrix and inboard centre column.
function plasmaLayerMat(psiN, role) {
  // role: 0 = faint hot core haze (psiN 0.2), 1 = helical SOL filaments (psiN 0.8), 2 = crisp D-alpha separatrix (psiN 1.0)
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uHeat: { value: 0.5 },
      uPsiN: { value: psiN },
      uRole: { value: role },
    },
    vertexShader: `
      attribute vec2 aPlasmaUv;
      varying vec3 vN;
      varying vec3 vV;
      varying vec2 vPuv;
      varying float vR;
      void main() {
        vPuv = aPlasmaUv;
        vR = length(position.xz);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal);
        vV = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform float uTime;
      uniform float uHeat;
      uniform float uPsiN;
      uniform float uRole;
      varying vec3 vN;
      varying vec3 vV;
      varying vec2 vPuv;
      varying float vR;
      void main() {
        float mu = clamp(abs(dot(normalize(vN), normalize(vV))), 0.0, 1.0);
        float phi = vPuv.x;
        float pol = vPuv.y;
        float t = uTime * (1.1 + 1.4 * uHeat);

        // Helical scrape-off-layer / ELM filaments aligned to the tokamak field pitch.
        float f1 = sin(phi * 7.0 - pol * 11.0 - t);
        float f2 = sin(phi * 15.0 - pol * 24.0 - t * 1.6) * 0.45;
        float fil = 0.84 + 0.16 * (f1 + f2) / 1.45;
        float bands = pow(0.5 + 0.5 * sin(phi * 9.0 - pol * 15.0 - t * 1.15), 3.0);

        // Inboard centre-column sheath boost (in real MAST shots, neutral recycling lights up the inboard side).
        float inboard = smoothstep(0.58, 0.26, vR);

        vec3 col;
        float alpha;
        if (uRole < 0.5) {
          // Super-hot core: physically almost transparent in visible light, soft warm thermal tint only.
          vec3 coolCore = vec3(0.94, 0.60, 0.75);
          vec3 hotCore = vec3(0.99, 0.82, 0.89);
          col = mix(coolCore, hotCore, uHeat);
          alpha = (0.07 + 0.11 * pow(mu, 0.8)) * (0.65 + 0.45 * uHeat);
        } else if (uRole < 1.5) {
          // Subtle helical filament structure just inside the edge.
          vec3 coolMid = vec3(0.89, 0.45, 0.65);
          vec3 hotMid = vec3(0.93, 0.52, 0.70);
          col = mix(coolMid, hotMid, uHeat);
          float rim = pow(1.0 - mu, 1.9);
          alpha = (0.02 + 0.14 * rim + 0.09 * bands * (0.4 + 0.6 * (1.0 - mu))) * (0.65 + 0.42 * uHeat) * fil;
        } else {
          // Thin Balmer-alpha D-alpha separatrix sheath: razor-sharp optical-depth limb + bright inboard column sheath.
          float limb = pow(1.0 - mu, 2.8);
          vec3 edgeCool = vec3(0.85, 0.38, 0.60);
          vec3 edgeHot = vec3(0.91, 0.44, 0.65);
          vec3 colSheath = mix(edgeCool, edgeHot, uHeat);
          col = mix(colSheath, vec3(0.95, 0.58, 0.78), inboard * 0.45 + limb * 0.25);
          alpha = (0.025 + 0.58 * limb + 0.26 * inboard * (0.4 + 0.6 * (1.0 - mu)) + 0.05 * bands)
                  * (0.72 + 0.34 * uHeat) * fil;
        }

        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.82));
        #include <colorspace_fragment>
      }`,
    blending: THREE.NormalBlending,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

// Double-null divertor leg curtain shader: brightest near the X-point and inboard strike, fading cleanly outward.
function divertorLegMat() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uHeat: { value: 0.5 },
    },
    vertexShader: `
      attribute vec2 aLegUv;
      varying vec3 vN;
      varying vec3 vV;
      varying vec2 vLuv;
      void main() {
        vLuv = aLegUv;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal);
        vV = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform float uTime;
      uniform float uHeat;
      varying vec3 vN;
      varying vec3 vV;
      varying vec2 vLuv;
      void main() {
        float mu = clamp(abs(dot(normalize(vN), normalize(vV))), 0.0, 1.0);
        float s = vLuv.y; // 0 at X-point -> 1 at divertor strike ring
        float phi = vLuv.x;
        float fil = 0.85 + 0.15 * sin(phi * 10.0 - s * 14.0 - uTime * 2.2);
        // Brightest near X-point and near strike plate, thin viewing limb.
        float along = (1.0 - smoothstep(0.0, 1.0, s)) * 0.75 + 0.28 * exp(-pow((s - 0.88) / 0.14, 2.0));
        float fadeEnd = 1.0 - smoothstep(0.88, 1.0, s);
        float limb = 0.35 + 0.65 * pow(1.0 - mu, 1.4);
        vec3 col = mix(vec3(0.86, 0.42, 0.63), vec3(0.96, 0.68, 0.82), (1.0 - s) * (0.4 + 0.5 * uHeat));
        float alpha = along * fadeEnd * limb * (0.28 + 0.22 * uHeat) * fil;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.65));
        #include <colorspace_fragment>
      }`,
    blending: THREE.NormalBlending,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

function makeShellGeo(n) {
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(n * M * 3);
  const puv = new Float32Array(n * M * 2);
  const idx = [];
  for (let i = 0; i < M; i++) {
    const phi = SPAN * i / (M - 1);
    for (let j = 0; j < n; j++) {
      const k = i * n + j;
      puv[2 * k] = phi;
      puv[2 * k + 1] = 2 * Math.PI * j / n;
    }
  }
  for (let i = 0; i < M - 1; i++) for (let j = 0; j < n; j++) {
    const a = i * n + j, b = i * n + (j + 1) % n;
    idx.push(a, a + n, b, b, a + n, b + n);
  }
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("aPlasmaUv", new THREE.BufferAttribute(puv, 2));
  g.setIndex(idx);
  return g;
}

function updateShellGeo(g, c, n) {
  const p = g.attributes.position.array;
  for (let i = 0; i < M; i++) {
    const phi = SPAN * i / (M - 1);
    for (let j = 0; j < n; j++) put(p, i * n + j, c[2 * j], c[2 * j + 1], phi);
  }
  g.attributes.position.needsUpdate = true;
  g.computeVertexNormals();
  g.computeBoundingSphere();
}

// Revolved double-null divertor leg curtain (open curve from X-point to strike plate, swept over 270°).
function makeLegGeo() {
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(LEG_STEPS * M * 3);
  const luv = new Float32Array(LEG_STEPS * M * 2);
  const idx = [];
  for (let i = 0; i < M; i++) {
    const phi = SPAN * i / (M - 1);
    for (let j = 0; j < LEG_STEPS; j++) {
      const k = i * LEG_STEPS + j;
      luv[2 * k] = phi;
      luv[2 * k + 1] = j / (LEG_STEPS - 1);
    }
  }
  for (let i = 0; i < M - 1; i++) for (let j = 0; j < LEG_STEPS - 1; j++) {
    const a = i * LEG_STEPS + j, b = a + 1;
    idx.push(a, a + LEG_STEPS, b, b, a + LEG_STEPS, b + LEG_STEPS);
  }
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("aLegUv", new THREE.BufferAttribute(luv, 2));
  g.setIndex(idx);
  return g;
}

function updateLegGeo(g, rx, zx, rTarget, zTarget, ctrlR, ctrlZ) {
  const p = g.attributes.position.array;
  for (let i = 0; i < M; i++) {
    const phi = SPAN * i / (M - 1);
    for (let j = 0; j < LEG_STEPS; j++) {
      const s = j / (LEG_STEPS - 1), u = 1 - s;
      // Quadratic Bézier flaring smoothly out of the X-point like real MAST divertor field lines.
      const R = u * u * rx + 2 * u * s * ctrlR + s * s * rTarget;
      const Z = u * u * zx + 2 * u * s * ctrlZ + s * s * zTarget;
      put(p, i * LEG_STEPS + j, R, Z, phi);
    }
  }
  g.attributes.position.needsUpdate = true;
  g.computeVertexNormals();
  g.computeBoundingSphere();
}

function makeCutFace(n, L) {
  const totalVerts = 1 + L * n;
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(totalVerts * 3);
  const col = new Float32Array(totalVerts * 3);
  const idx = [];
  for (let j = 0; j < n; j++) idx.push(0, 1 + j, 1 + (j + 1) % n);
  for (let r = 0; r < L - 1; r++) {
    const o0 = 1 + r * n, o1 = 1 + (r + 1) * n;
    for (let j = 0; j < n; j++) {
      const j2 = (j + 1) % n;
      idx.push(o0 + j, o1 + j, o0 + j2, o0 + j2, o1 + j, o1 + j2);
    }
  }
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  g.setIndex(idx);
  return g;
}

function updateCutFace(g, cs, axis, levels, n, phi, heat) {
  const p = g.attributes.position.array;
  const col = g.attributes.color.array;
  const tmp = new THREE.Color();
  put(p, 0, axis[0], axis[1], phi);
  thermalColor(0.0, heat, tmp);
  col[0] = tmp.r; col[1] = tmp.g; col[2] = tmp.b;
  for (let r = 0; r < cs.length; r++) {
    const c = cs[r], o = 1 + r * n;
    thermalColor(levels[r], heat, tmp);
    for (let j = 0; j < n; j++) {
      put(p, o + j, c[2 * j], c[2 * j + 1], phi);
      const k = 3 * (o + j);
      col[k] = tmp.r; col[k + 1] = tmp.g; col[k + 2] = tmp.b;
    }
  }
  g.attributes.position.needsUpdate = true;
  g.attributes.color.needsUpdate = true;
  g.computeBoundingSphere();
}

function dotTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const x = c.getContext("2d");
  const g = x.createRadialGradient(32, 32, 0, 32, 32, 30);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.5, "rgba(255,255,255,0.7)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  x.fillStyle = g;
  x.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function phaseOf(frameIdx, last) {
  const frac = frameIdx / last;
  if (frac < 0.20) return { key: "rampup", label: "Ramp-up", desc: "The predicted plasma surrounds the centre column." };
  if (frac < 0.52) return { key: "heating", label: "Heating", desc: "Predicted βN rises as the plasma shape evolves." };
  if (frac < 0.84) return { key: "peak", label: "High βN", desc: "Predicted βN peaks at 4.14 during this interval." };
  return { key: "rampdown", label: "Ramp-down", desc: "Predicted βN falls during the last frames." };
}

function start(D) {
  const n = D.n, L = D.levels.length, F = D.frames, last = F.length - 1;
  const iEdge = L - 1, i95 = D.levels.indexOf(0.95);

  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch { return fail(); }
  setupRenderer(renderer);
  const canvas = renderer.domElement;
  canvas.setAttribute("aria-hidden", "true");
  root.prepend(canvas);

  const scene = new THREE.Scene();
  setLightStage(renderer, scene, 0xffffff);
  addLightGround(scene, -2.26, 4.3);
  hardware(scene, SKIP, true);

  const cam = new THREE.PerspectiveCamera(32, 1, 0.05, 50);
  cam.position.set(4.5, 2.25, -5.05);

  // Realistic thin-sheath multi-layer spherical tokamak plasma.
  const shellSpecs = [[0, 0], [3, 1], [iEdge, 2]]; // core 0.2, edge filaments 0.8, D-alpha LCFS 1.0
  const shells = shellSpecs.map(([k, role]) => {
    const g = makeShellGeo(n);
    const mat = plasmaLayerMat(D.levels[k], role);
    const mesh = new THREE.Mesh(g, mat);
    mesh.renderOrder = 2 + role;
    scene.add(mesh);
    return { k, g, mat };
  });

  // Four double-null X-point divertor leg curtains (upper/lower × inner/outer) anchored to LCFS extrema.
  const legMat = divertorLegMat();
  const legs = Array.from({ length: 4 }, () => {
    const g = makeLegGeo();
    const m = new THREE.Mesh(g, legMat);
    m.renderOrder = 4;
    scene.add(m);
    return g;
  });

  // Poloidal cut faces at phi = 0 and phi = SPAN: crisp thermal fill + flux contours + axis mark.
  const faceMat = new THREE.MeshBasicMaterial({
    vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.72, depthWrite: false,
  });
  const innerLineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.78, depthWrite: false });
  const edgeLineMat = new THREE.LineBasicMaterial({ color: 0xc2457f, transparent: true, opacity: 0.96, depthWrite: false });
  const axisMat = new THREE.LineBasicMaterial({ color: 0x202124, transparent: true, opacity: 0.92, depthWrite: false });

  const faces = [0, SPAN].map(phi => {
    const fg = makeCutFace(n, L);
    const fm = new THREE.Mesh(fg, faceMat);
    fm.renderOrder = 3;
    scene.add(fm);
    const loops = D.levels.map((_, k) => {
      const lg = new THREE.BufferGeometry();
      lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
      const ln = new THREE.LineLoop(lg, k === iEdge ? edgeLineMat : innerLineMat);
      ln.renderOrder = 6;
      scene.add(ln);
      return lg;
    });
    const axg = new THREE.BufferGeometry();
    axg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(4 * 3), 3));
    const axl = new THREE.LineSegments(axg, axisMat);
    axl.renderOrder = 7;
    scene.add(axl);
    return { phi, fg, loops, axg };
  });

  // Helical magnetic field lines on psi_N = 0.95 and understated streaming tracers.
  const cap = 3 * n * SUB;
  const fieldLineMat = new THREE.LineBasicMaterial({
    color: 0xd0558c, transparent: true, opacity: 0.22, depthWrite: false,
  });
  const fieldLines = Array.from({ length: NL }, () => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(cap * 3), 3));
    const ln = new THREE.Line(g, fieldLineMat);
    ln.renderOrder = 5;
    scene.add(ln);
    return { g, count: 0 };
  });

  const pg = new THREE.BufferGeometry();
  const pp = new Float32Array(NL * PER * 3);
  pg.setAttribute("position", new THREE.BufferAttribute(pp, 3));
  const prog = Float32Array.from({ length: NL * PER }, (_, i) => ((i % PER) + (i * 0.6180339 % 1)) / PER);
  const pMat = new THREE.PointsMaterial({
    map: dotTexture(), size: 0.032, color: 0xe06a9e, transparent: true, opacity: 0.68, depthWrite: false,
  });
  const particlesMesh = new THREE.Points(pg, pMat);
  particlesMesh.renderOrder = 6;
  scene.add(particlesMesh);

  // Midplane Thomson scattering laser chord (crisp teal).
  const ch = D.chord;
  const tp = new Float32Array(ch.R.length * 3);
  ch.R.forEach((r, i) => { tp[3 * i] = r; tp[3 * i + 1] = ch.Z[i]; tp[3 * i + 2] = -0.014; });
  const tg = new THREE.BufferGeometry();
  tg.setAttribute("position", new THREE.BufferAttribute(tp, 3));
  scene.add(new THREE.Points(tg, new THREE.PointsMaterial({
    color: 0x007b83, size: 0.025, transparent: true, opacity: 0.92, depthWrite: false,
  })));
  const rMin = Math.min(...ch.R), rMax = Math.max(...ch.R);
  const beamGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(rMin - 0.08, 0, -0.014),
    new THREE.Vector3(VESSEL.wall, 0, -0.014),
  ]);
  scene.add(new THREE.Line(beamGeo, new THREE.LineBasicMaterial({
    color: 0x007b83, transparent: true, opacity: 0.56, depthWrite: false,
  })));
  const pulseGeo = new THREE.BufferGeometry();
  const pulsePos = new Float32Array([rMax, 0, -0.014]);
  pulseGeo.setAttribute("position", new THREE.BufferAttribute(pulsePos, 3));
  scene.add(new THREE.Points(pulseGeo, new THREE.PointsMaterial({
    map: dotTexture(), size: 0.08, color: 0x007b83, transparent: true, opacity: 0.88, depthWrite: false,
  })));

  // OrbitControls & camera framing.
  const ctl = new OrbitControls(cam, canvas);
  ctl.target.set(0.28, 0.0, -0.22);
  ctl.enableDamping = true;
  ctl.enablePan = false;
  ctl.enableZoom = false;
  canvas.style.touchAction = "pan-y";

  let zoom = 1;
  const frameCam = () => {
    fit(cam, ctl, 4.5, 5.5);
    cam.position.sub(ctl.target).multiplyScalar(zoom).add(ctl.target);
  };
  const setZoom = z => { zoom = Math.max(0.32, Math.min(1.4, z)); frameCam(); };
  root.querySelector("[data-zoom=in]").addEventListener("click", () => setZoom(zoom / 1.25));
  root.querySelector("[data-zoom=out]").addEventListener("click", () => setZoom(zoom * 1.25));
  root.querySelector("[data-zoom=reset]").addEventListener("click", () => {
    cam.position.set(4.5, 2.25, -5.05);
    setZoom(1);
  });
  canvas.addEventListener("wheel", e => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    setZoom(zoom * Math.exp(e.deltaY * 0.01));
  }, { passive: false });
  root.querySelectorAll("button").forEach(b => { b.disabled = false; });

  // Frame interpolation helpers.
  const mix = (a, b, w) => a.map((x, i) => x + (b[i] - x) * w);
  function state(t) {
    const k = Math.min(Math.floor(t), last - 1), w = Math.max(0, t - k);
    const A = F[k], B = F[k + 1];
    const s = { c: A.c.map((c, i) => mix(c, B.c[i], w)), f: mix(A.f, B.f, w), axis: mix(A.axis, B.axis, w) };
    for (const q of ["q95", "betaN", "kappa", "V", "R0", "a"]) s[q] = A[q] + (B[q] - A[q]) * w;
    return s;
  }
  const at = (c, u) => {
    const v = ((u % n) + n) % n, j = Math.floor(v), w = v - j, j2 = (j + 1) % n;
    return [c[2 * j] + (c[2 * j2] - c[2 * j]) * w, c[2 * j + 1] + (c[2 * j2 + 1] - c[2 * j + 1]) * w];
  };
  const turns = (f, u) => {
    const k = Math.floor(u / n), v = u - k * n, j = Math.floor(v), w = v - j;
    const b = j + 1 === n ? 1 : f[j + 1];
    return k + f[j] + (b - f[j]) * w;
  };

  // HUD bindings.
  const $ = id => document.getElementById(id);
  const playBtn = $("rp-play");
  const slider = $("rp-t");
  const spark = $("rp-spark");
  const phaseBtns = [...document.querySelectorAll("[data-phase-frame]")];
  if (slider) { slider.max = String(last); slider.disabled = false; }
  if (playBtn) playBtn.disabled = false;

  const qVals = F.map(f => f.q95), qLo = Math.min(...qVals), qHi = Math.max(...qVals);
  const bVals = F.map(f => f.betaN), bLo = Math.min(...bVals), bHi = Math.max(...bVals);

  function drawSpark(t) {
    if (!spark) return;
    const w = spark.clientWidth, h = spark.clientHeight;
    if (!w || !h) return;
    const r = Math.min(devicePixelRatio, 2);
    if (spark.width !== Math.round(w * r) || spark.height !== Math.round(h * r)) {
      spark.width = Math.round(w * r);
      spark.height = Math.round(h * r);
    }
    const ctx = spark.getContext("2d");
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const padX = 4, padY = 6, plotW = w - 2 * padX, plotH = h - 2 * padY;

    ctx.fillStyle = "rgba(184, 37, 95, 0.06)";
    ctx.fillRect(padX + plotW * 0.52, padY, plotW * 0.32, plotH);

    const drawCurve = (vals, lo, hi, color, fill) => {
      ctx.beginPath();
      vals.forEach((v, i) => {
        const px = padX + plotW * i / last;
        const py = padY + plotH * (1 - (v - lo) / (hi - lo || 1));
        i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.stroke();
      if (fill) {
        ctx.lineTo(padX + plotW, padY + plotH);
        ctx.lineTo(padX, padY + plotH);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      }
    };
    drawCurve(bVals, bLo, bHi, "#b8255f", "rgba(184, 37, 95, 0.10)");
    drawCurve(qVals, qLo, qHi, "#1a73e8", null);

    const cx = padX + plotW * (t / last);
    ctx.strokeStyle = "#202124";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, padY - 2);
    ctx.lineTo(cx, padY + plotH + 2);
    ctx.stroke();
  }

  let S = null, heat = 0.5;
  function applyFrame(t) {
    S = state(t);
    heat = Math.max(0, Math.min(1, (S.betaN - 0.45) / 3.7));
    fieldLineMat.opacity = 0.18 + 0.14 * heat;
    legMat.uniforms.uHeat.value = heat;

    for (const sh of shells) {
      updateShellGeo(sh.g, S.c[sh.k], n);
      sh.mat.uniforms.uHeat.value = heat;
    }

    // Locate upper and lower X-point crowns on the predicted LCFS and flare double-null divertor legs.
    const edge = S.c[iEdge];
    let topR = 0.52, topZ = -9, botR = 0.52, botZ = 9;
    for (let j = 0; j < n; j++) {
      const r = edge[2 * j], z = edge[2 * j + 1];
      if (z > topZ) { topZ = z; topR = r; }
      if (z < botZ) { botZ = z; botR = r; }
    }
    // Upper outer & inner legs, lower outer & inner legs (flaring toward MAST's divertor strike rings).
    updateLegGeo(legs[0], topR, topZ, topR + 0.56, topZ + 0.54, topR + 0.18, topZ + 0.34);
    updateLegGeo(legs[1], topR, topZ, 0.23, topZ + 0.46, Math.max(0.28, topR - 0.15), topZ + 0.28);
    updateLegGeo(legs[2], botR, botZ, botR + 0.56, botZ - 0.54, botR + 0.18, botZ - 0.34);
    updateLegGeo(legs[3], botR, botZ, 0.23, botZ - 0.46, Math.max(0.28, botR - 0.15), botZ - 0.28);

    for (const fc of faces) {
      updateCutFace(fc.fg, S.c, S.axis, D.levels, n, fc.phi, heat);
      fc.loops.forEach((lg, k) => {
        const q = lg.attributes.position.array, c = S.c[k];
        for (let j = 0; j < n; j++) put(q, j, c[2 * j], c[2 * j + 1], fc.phi);
        lg.attributes.position.needsUpdate = true;
        lg.computeBoundingSphere();
      });
      const ax = fc.axg.attributes.position.array, q = 0.04;
      put(ax, 0, S.axis[0] - q, S.axis[1], fc.phi);
      put(ax, 1, S.axis[0] + q, S.axis[1], fc.phi);
      put(ax, 2, S.axis[0], S.axis[1] - q, fc.phi);
      put(ax, 3, S.axis[0], S.axis[1] + q, fc.phi);
      fc.axg.attributes.position.needsUpdate = true;
    }

    const c95 = S.c[i95];
    fieldLines.forEach((ln, i) => {
      const u0 = i * n / NL, f0 = turns(S.f, u0), p = ln.g.attributes.position.array;
      let m = 0;
      for (let u = u0; m < cap; u += 1 / SUB) {
        const phi = 2 * Math.PI * S.q95 * (turns(S.f, u) - f0);
        if (phi > SPAN) break;
        const [R, Z] = at(c95, u);
        put(p, m++, R, Z, phi);
      }
      ln.count = m;
      ln.g.setDrawRange(0, m);
      ln.g.attributes.position.needsUpdate = true;
      ln.g.computeBoundingSphere();
    });

    const idx = Math.round(t);
    const ph = phaseOf(idx, last);
    if ($("rp-frame")) $("rp-frame").textContent = `${idx + 1} / ${F.length}`;
    if ($("rp-phase")) $("rp-phase").textContent = ph.label;
    if ($("rp-phase-desc")) $("rp-phase-desc").textContent = ph.desc;
    if ($("rp-q95")) $("rp-q95").textContent = S.q95.toFixed(2);
    if ($("rp-beta")) $("rp-beta").textContent = S.betaN.toFixed(2);
    if ($("rp-kappa")) $("rp-kappa").textContent = S.kappa.toFixed(2);
    if ($("rp-vol")) $("rp-vol").textContent = `${S.V.toFixed(1)} m³`;
    if ($("rp-axis")) $("rp-axis").textContent = `${S.axis[0].toFixed(2)}, ${S.axis[1] >= 0 ? "+" : "−"}${Math.abs(S.axis[1]).toFixed(2)} m`;
    if (slider) slider.value = String(t);
    phaseBtns.forEach(b => b.classList.toggle("on", b.dataset.phaseKey === ph.key));
    drawSpark(t);
  }

  function stepParticles(dt, nowSec) {
    const speed = 0.14 + 0.16 * heat;
    for (let i = 0; i < NL * PER; i++) {
      const ln = fieldLines[Math.floor(i / PER)];
      if (ln.count < 2) continue;
      if (!still) prog[i] = (prog[i] + dt * speed) % 1;
      const src = ln.g.attributes.position.array;
      const x = prog[i] * (ln.count - 1), j = Math.floor(x), w = x - j;
      const j2 = Math.min(j + 1, ln.count - 1);
      for (let k = 0; k < 3; k++) pp[3 * i + k] = src[3 * j + k] + (src[3 * j2 + k] - src[3 * j + k]) * w;
    }
    pg.attributes.position.needsUpdate = true;

    const u = still ? 0.45 : (nowSec * 0.65) % 1;
    pulsePos[0] = VESSEL.wall - u * (VESSEL.wall - rMin);
    pulseGeo.attributes.position.needsUpdate = true;

    const tm = still ? 0 : nowSec;
    for (const sh of shells) sh.mat.uniforms.uTime.value = tm;
    legMat.uniforms.uTime.value = tm;
  }

  let t = still ? 38 : 0;
  let playing = !still;
  let dirty = true;
  let lastNow = performance.now();
  const RATE = 4.0;

  const setPlay = on => {
    playing = on;
    if (playBtn) {
      playBtn.textContent = on ? "Pause" : "Play";
      playBtn.setAttribute("aria-pressed", String(on));
    }
  };
  setPlay(playing);

  if (playBtn) {
    playBtn.addEventListener("click", () => {
      if (!playing && t >= last - 0.05) t = 0;
      setPlay(!playing);
    });
  }
  if (slider) {
    slider.addEventListener("input", () => { setPlay(false); t = +slider.value; dirty = true; });
  }
  phaseBtns.forEach(b => {
    b.addEventListener("click", () => { t = Number(b.dataset.phaseFrame); dirty = true; });
  });
  if (spark) {
    const scrub = e => {
      const rect = spark.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - 4) / Math.max(1, rect.width - 8)));
      t = frac * last;
      setPlay(false);
      dirty = true;
    };
    spark.addEventListener("pointerdown", e => { scrub(e); spark.setPointerCapture(e.pointerId); });
    spark.addEventListener("pointermove", e => { if (e.buttons) scrub(e); });
  }

  const size = () => {
    const w = root.clientWidth, h = root.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    cam.aspect = w / h;
    cam.updateProjectionMatrix();
    frameCam();
    drawSpark(t);
  };
  new ResizeObserver(size).observe(root);
  size();
  applyFrame(t);
  root.classList.add("ready");

  let visible = true;
  new IntersectionObserver(es => { visible = es[0].isIntersecting; }).observe(root);
  renderer.setAnimationLoop(now => {
    const dt = Math.max(0, Math.min((now - lastNow) / 1000, 0.08));
    lastNow = now;
    if (!visible || document.hidden) return;
    if (playing) {
      t += dt * RATE;
      if (t >= last) t = 0;
      dirty = true;
    }
    if (dirty) { applyFrame(t); dirty = false; }
    stepParticles(dt, now / 1000);
    ctl.update();
    renderer.render(scene, cam);
  });
}

fetch(root.dataset.src).then(r => r.ok ? r.json() : Promise.reject(r.status)).then(start).catch(fail);
