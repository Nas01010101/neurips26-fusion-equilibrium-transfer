// Machine scene, PBR materials, environment lighting and post-processing shared by
// figure.js and zoom.js. Hardware geometry comes from figures/mast_glb.json.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { VESSEL } from "./vessel.js";

export const SPAN = 1.5 * Math.PI, M = 73;
export const put = (a, i, R, Z, phi) => { a[3 * i] = R * Math.cos(phi); a[3 * i + 1] = Z; a[3 * i + 2] = R * Math.sin(phi); };

// Dark-stage palette: the deuterium Balmer-alpha pink is the plasma light; hardware is neutral metal and copper.
export const BP = {
  bg: 0x0a0c10,
  paper: "#0a0c10",
  ink: 0xb8c0ce,
  face: 0x160a14,
  contour: 0xe6dce4,
  plasma: 0xe0409a,
  lcfs: 0xff5cb8,
  line: 0xf088c2,
  probe: new THREE.Color().setRGB(0.45, 1.25, 2.8),
};

export function setupRenderer(renderer) {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
}

const roomEnvCache = new WeakMap();

export function setStage(renderer, scene) {
  if (!scene.background) scene.background = new THREE.Color(BP.bg);
  if (renderer && !scene.environment) {
    if (!roomEnvCache.has(renderer)) {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const room = new RoomEnvironment();
      roomEnvCache.set(renderer, pmrem.fromScene(room, 0.04).texture);
      room.dispose();
      pmrem.dispose();
    }
    scene.environment = roomEnvCache.get(renderer);
  }
  if (scene.userData.lit) return;
  scene.add(new THREE.HemisphereLight(0xc2cee0, 0x12151c, 0.35));
  const key = new THREE.DirectionalLight(0xffffff, 1.35);
  key.position.set(-3.5, 6.5, -5.0);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xd8e4f5, 0.85);
  rim.position.set(4.5, 2.5, 5.0);
  scene.add(rim);
  const plasmaGlow = new THREE.PointLight(0xe0409a, 0.4, 5.0, 1.6);
  plasmaGlow.position.set(0, 0, 0);
  scene.add(plasmaGlow);
  scene.userData.lit = true;
}

export const setPaper = (scene, renderer = null) => setStage(renderer, scene);

export function makeComposer(renderer, scene, cam, { strength = 0.42, radius = 0.42, threshold = 1.28 } = {}) {
  const samples = renderer.capabilities.isWebGL2 ? 4 : 0;
  const rt = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples });
  const composer = new EffectComposer(renderer, rt);
  composer.addPass(new RenderPass(scene, cam));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), strength, radius, threshold);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());
  const resize = (w, h, pr) => {
    composer.setPixelRatio(pr);
    composer.setSize(w, h);
    bloom.resolution.set(w, h);
  };
  return { composer, bloom, resize };
}

// Subtle ground contact shadow and faint floor reflection directly under a machine.
export function addGround(scene, y = -2.26, radius = 4.4) {
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const x = c.getContext("2d");
  const g = x.createRadialGradient(256, 256, 16, 256, 256, 256);
  g.addColorStop(0.0, "rgba(2, 3, 5, 0.85)");
  g.addColorStop(0.45, "rgba(20, 24, 34, 0.42)");
  g.addColorStop(0.7, "rgba(28, 34, 46, 0.14)");
  g.addColorStop(1.0, "rgba(10, 12, 16, 0.0)");
  x.fillStyle = g;
  x.fillRect(0, 0, 512, 512);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  const disc = new THREE.Mesh(
    new THREE.CircleGeometry(radius, 64),
    new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false })
  );
  disc.rotation.x = -Math.PI / 2;
  disc.position.y = y;
  disc.renderOrder = -1;
  scene.add(disc);
  return disc;
}

function hardwareMaterial(name) {
  if (name.startsWith("coil_")) {
    return new THREE.MeshStandardMaterial({
      color: 0xc2c8d0, metalness: 1.0, roughness: 0.45, envMapIntensity: 0.85, side: THREE.DoubleSide,
    });
  }
  if (name === "centre_rod" || name === "pf_cut_copper" || name === "tf_limbs") {
    return new THREE.MeshStandardMaterial({
      color: 0xb87333, metalness: 1.0, roughness: 0.35, envMapIntensity: 0.9, side: THREE.DoubleSide,
    });
  }
  if (name === "centre_tube") {
    return new THREE.MeshStandardMaterial({
      color: 0x8d949e, metalness: 0.92, roughness: 0.45, envMapIntensity: 0.8, side: THREE.DoubleSide,
    });
  }
  if (name === "column_tiles") {
    return new THREE.MeshStandardMaterial({
      color: 0x262930, metalness: 0.12, roughness: 0.85, side: THREE.DoubleSide,
    });
  }
  if (name === "solenoid") {
    return new THREE.MeshStandardMaterial({
      color: 0x3b4048, metalness: 0.55, roughness: 0.55, side: THREE.DoubleSide,
    });
  }
  if (name === "pf_cut_epoxy") {
    return new THREE.MeshStandardMaterial({
      color: 0x735232, metalness: 0.05, roughness: 0.48, side: THREE.DoubleSide,
    });
  }
  return new THREE.MeshStandardMaterial({
    color: 0xaeb6c2, metalness: 0.9, roughness: 0.45, envMapIntensity: 0.8, side: THREE.DoubleSide,
  });
}

export function inked(mesh, { see = false, angle = 25 } = {}) {
  if (see) {
    mesh.material = new THREE.MeshPhysicalMaterial({
      color: 0x242c38, metalness: 0.8, roughness: 0.38,
      transparent: true, opacity: mesh.name === "vessel_wall" ? 0.08 : 0.14,
      depthWrite: false, side: THREE.DoubleSide,
    });
    mesh.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(mesh.geometry, angle),
      new THREE.LineBasicMaterial({ color: 0x627084, transparent: true, opacity: 0.22, depthWrite: false })
    ));
    mesh.renderOrder = 1;
    return mesh;
  }
  mesh.material = hardwareMaterial(mesh.name);
  return mesh;
}

// Light academic studio stage (DeepMind research blog aesthetic): clean matte lighting, no harsh glare.
export function setLightStage(renderer, scene, bg = 0xf4f6f9) {
  scene.background = new THREE.Color(bg);
  if (scene.userData.lit) return;
  scene.add(new THREE.HemisphereLight(0xffffff, 0xd8dee8, 1.05));
  const key = new THREE.DirectionalLight(0xffffff, 1.15);
  key.position.set(-4.0, 7.5, -5.5);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xeef3fa, 0.65);
  fill.position.set(5.5, 3.0, 4.5);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xf6f8fc, 0.45);
  rim.position.set(0.0, -3.5, 5.0);
  scene.add(rim);
  scene.userData.lit = true;
}

// Soft matte shadow disc under a machine on light studio paper.
export function addLightGround(scene, y = -2.26, radius = 4.2) {
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const x = c.getContext("2d");
  const g = x.createRadialGradient(256, 256, 24, 256, 256, 256);
  g.addColorStop(0.0, "rgba(32, 33, 36, 0.14)");
  g.addColorStop(0.55, "rgba(32, 33, 36, 0.05)");
  g.addColorStop(1.0, "rgba(32, 33, 36, 0.0)");
  x.fillStyle = g;
  x.fillRect(0, 0, 512, 512);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  const disc = new THREE.Mesh(
    new THREE.CircleGeometry(radius, 64),
    new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false })
  );
  disc.rotation.x = -Math.PI / 2;
  disc.position.y = y;
  disc.renderOrder = -1;
  scene.add(disc);
  return disc;
}

// Matte architectural material for light-studio hardware (less shiny, crisp edge definition).
function matteHardwareMaterial(name) {
  if (name.startsWith("coil_")) {
    return new THREE.MeshStandardMaterial({
      color: 0xcdd1d6, metalness: 0.18, roughness: 0.78, side: THREE.DoubleSide,
    });
  }
  if (name === "centre_rod" || name === "pf_cut_copper" || name === "tf_limbs") {
    return new THREE.MeshStandardMaterial({
      color: 0xc3c7cd, metalness: 0.25, roughness: 0.68, side: THREE.DoubleSide,
    });
  }
  if (name === "centre_tube") {
    return new THREE.MeshStandardMaterial({
      color: 0xb3b8bf, metalness: 0.2, roughness: 0.76, side: THREE.DoubleSide,
    });
  }
  if (name === "column_tiles") {
    return new THREE.MeshStandardMaterial({
      color: 0x9ba1a9, metalness: 0.05, roughness: 0.92, side: THREE.DoubleSide,
    });
  }
  if (name === "solenoid") {
    return new THREE.MeshStandardMaterial({
      color: 0xa9afb7, metalness: 0.15, roughness: 0.82, side: THREE.DoubleSide,
    });
  }
  if (name === "pf_cut_epoxy") {
    return new THREE.MeshStandardMaterial({
      color: 0xb9bdc3, metalness: 0.04, roughness: 0.75, side: THREE.DoubleSide,
    });
  }
  return new THREE.MeshStandardMaterial({
    color: 0xc2c7cd, metalness: 0.16, roughness: 0.78, side: THREE.DoubleSide,
  });
}

export function inkedLight(mesh, { see = false, angle = 28 } = {}) {
  if (see) {
    mesh.material = new THREE.MeshStandardMaterial({
      color: 0x9aa4b2, metalness: 0.05, roughness: 0.85,
      transparent: true, opacity: mesh.name === "vessel_wall" ? 0.06 : 0.10,
      depthWrite: false, side: THREE.DoubleSide,
    });
    mesh.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(mesh.geometry, angle),
      new THREE.LineBasicMaterial({ color: 0x7d8794, transparent: true, opacity: 0.34, depthWrite: false })
    ));
    mesh.renderOrder = 1;
    return mesh;
  }
  mesh.material = matteHardwareMaterial(mesh.name);
  if (mesh.name.startsWith("coil_") || mesh.name === "solenoid") {
    mesh.add(new THREE.LineSegments(
      new THREE.EdgesGeometry(mesh.geometry, angle),
      new THREE.LineBasicMaterial({ color: 0x4b5563, transparent: true, opacity: 0.32, depthWrite: false })
    ));
  }
  return mesh;
}

// Hardware from figures/mast_glb.json with optional light-studio matte style.
export function hardware(scene, skip = [], light = false) {
  fetch("figures/mast_glb.json").then(r => r.json()).then(({ glb }) => {
    const bin = Uint8Array.from(atob(glb), c => c.charCodeAt(0));
    new GLTFLoader().parse(bin.buffer, "", g => {
      const parts = [];
      g.scene.traverse(o => { if (o.isMesh) parts.push(o); });
      const styler = light ? inkedLight : inked;
      parts.forEach(o => { if (skip.includes(o.name)) o.visible = false; else styler(o, { see: o.name.startsWith("vessel") }); });
      scene.add(g.scene);
    }, e => console.error("mast.glb", e));
  }).catch(e => console.error("mast_glb.json", e));
}

// Camera distance that fits a w x h box (metres) on screen, keeping the view direction.
export function fit(cam, ctl, w, h) {
  const t = Math.tan(cam.fov * Math.PI / 360), d = Math.max(w / (2 * t * cam.aspect), h / (2 * t));
  cam.position.sub(ctl.target).setLength(d).add(ctl.target);
}

// Line-of-sight emission of a thin shell: path length through a layer of thickness d at angle mu to
// its normal is d / |cos mu|, capped at the tangent chord sqrt(2 r d), i.e. cap = sqrt(2 r / d).
export const shellMat = (color, cap, gain, ink = false) => new THREE.ShaderMaterial({
  uniforms: { color: { value: new THREE.Color(color) }, cap: { value: cap }, gain: { value: gain } },
  vertexShader: `varying vec3 vN; varying vec3 vV; void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `uniform vec3 color; uniform float cap; uniform float gain; varying vec3 vN; varying vec3 vV;
    void main() { float mu = abs(dot(normalize(vN), normalize(vV)));
      float e = gain * min(1.0 / max(mu, 1e-3), cap) / cap;
      gl_FragColor = ${ink ? "vec4(color, clamp(e, 0.0, 1.0))" : "vec4(color * e, 1.0)"};
      #include <colorspace_fragment>
    }`,
  blending: ink ? THREE.NormalBlending : THREE.AdditiveBlending,
  transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
});

// Text label as a sprite, sized in metres; userData.h keeps the base height for rescaling.
export function label(text, h = 0.08, color = "#eef1f6") {
  const F = "400 48px 'Google Sans Flex', Arial, sans-serif", c = document.createElement("canvas"), x = c.getContext("2d");
  x.font = F; c.width = Math.ceil(x.measureText(text).width) + 16; c.height = 64;
  x.font = F; x.fillStyle = color; x.textBaseline = "middle"; x.fillText(text, 8, 34);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, transparent: true, depthTest: false, depthWrite: false }));
  s.userData = { h, k: c.width / 64 }; s.scale.set(h * s.userData.k, h, 1); s.renderOrder = 10;
  return s;
}

const lines = (v, color, opacity) => {
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false }));
};

// Metre scales on the phi = 0 cut plane (scene z = 0): R along the floor, Z beside the vessel, and the
// midplane gap from the last closed flux surface to the wall.
function scales(lcfsR) {
  const g = new THREE.Group(), v = [], labels = [], H = VESSEL.height, W = VESSEL.wall, z = -0.01;
  const yR = -H - 0.14, xZ = W + 0.3;
  v.push(0, yR, z, W, yR, z);
  for (let r = 0; r <= W + 1e-6; r += 0.1) { const k = Math.abs(r / 0.5 - Math.round(r / 0.5)) < 1e-6 ? 0.06 : 0.03; v.push(r, yR, z, r, yR + k, z); }
  for (const r of [0, 0.5, 1, 1.5, 2]) labels.push([r.toFixed(1), r, yR - 0.1]);
  labels.push(["R (m)", W + 0.32, yR]);
  v.push(xZ, -2, z, xZ, 2, z);
  for (let y = -2; y <= 2 + 1e-6; y += 0.5) v.push(xZ, y, z, xZ - (Number.isInteger(y) ? 0.06 : 0.03), y, z);
  for (const y of [-2, -1, 0, 1, 2]) labels.push([String(y), xZ + 0.12, y]);
  labels.push(["Z (m)", xZ, 2.2]);
  v.push(lcfsR, 0, z, W, 0, z, lcfsR, -0.04, z, lcfsR, 0.04, z, W, -0.04, z, W, 0.04, z);
  labels.push([`${(W - lcfsR).toFixed(2)} m to the wall`, (lcfsR + W) / 2, 0.11]);
  g.add(lines(v, 0xdfe6ee, 0.6));
  for (const [t, x, y] of labels) { const s = label(t); s.position.set(x, y, z); g.add(s); }
  return g;
}

export function machine(D, renderer = null) {
  const s = new THREE.Scene();
  setStage(renderer, s);
  addGround(s, -2.26, 4.4);
  hardware(s);

  const f = D.frames.slice(30).find(Boolean) || D.frames.find(Boolean), n = D.n, L = D.levels.length, edge = f.c[L - 1];
  { // emitting layer on the last closed flux surface; cap = sqrt(2 a / 1 cm)
    const g = new THREE.BufferGeometry(), idx = [], p = new Float32Array(n * M * 3);
    for (let i = 0; i < M; i++) for (let j = 0; j < n; j++) put(p, i * n + j, edge[2 * j], edge[2 * j + 1], SPAN * i / (M - 1));
    for (let i = 0; i < M - 1; i++) for (let j = 0; j < n; j++) { const a = i * n + j, b = i * n + (j + 1) % n; idx.push(a, a + n, b, b, a + n, b + n); }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3)); g.setIndex(idx); g.computeVertexNormals();
    s.add(new THREE.Mesh(g, shellMat(BP.plasma, Math.sqrt(2 * f.a / 0.01), 3.0)));
  }
  // Cut faces: dark translucent fill and flux-surface contours psi_N = levels, last closed surface in pink.
  for (const phi of [0, SPAN]) {
    const g = new THREE.BufferGeometry(), idx = [], p = new Float32Array((1 + n) * 3);
    put(p, 0, f.axis[0], f.axis[1], phi);
    for (let j = 0; j < n; j++) { put(p, 1 + j, edge[2 * j], edge[2 * j + 1], phi); idx.push(0, 1 + j, 1 + (j + 1) % n); }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3)); g.setIndex(idx);
    s.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: BP.face, side: THREE.DoubleSide, transparent: true, opacity: 0.48, depthWrite: false })));
    f.c.forEach((c, k) => {
      const v = [];
      for (let j = 0; j < n; j++) { const a = [], b = []; put(a, 0, c[2 * j], c[2 * j + 1], phi); put(b, 0, c[2 * ((j + 1) % n)], c[2 * ((j + 1) % n) + 1], phi); v.push(...a, ...b); }
      s.add(lines(v, k === L - 1 ? BP.lcfs : BP.contour, k === L - 1 ? 0.95 : 0.45));
    });
    const ax = [], q = 0.03, A = (R, Z) => { const o = []; put(o, 0, R, Z, phi); ax.push(...o); };
    A(f.axis[0] - q, f.axis[1]); A(f.axis[0] + q, f.axis[1]); A(f.axis[0], f.axis[1] - q); A(f.axis[0], f.axis[1] + q);
    s.add(lines(ax, 0xf4f5f7, 0.85));
  }
  const lcfsR = Math.max(...edge.filter((_, i) => i % 2 === 0));
  const sc = scales(lcfsR); s.add(sc);
  const mark = new THREE.Mesh(new THREE.RingGeometry(0.035, 0.05, 40), new THREE.MeshBasicMaterial({ color: 0xf4f5f7, side: THREE.DoubleSide }));
  mark.position.set(1.30, 0, -0.004); s.add(mark);
  // Labels keep a constant size on screen: their height scales with the view height.
  // The mark ring shrinks with the view below 3 m so it stays a small target on screen.
  const tick = (t, dt, view) => {
    sc.children.forEach(o => { if (o.isSprite) { const h = o.userData.h * Math.min(1.4, view / 5); o.scale.set(h * o.userData.k, h, 1); } });
    mark.scale.setScalar(Math.min(1, view / 3));
  };
  return { scene: s, f, lcfsR, tick };
}
