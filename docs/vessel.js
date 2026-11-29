// Vessel parts for the machine scene (Figure 2 zoom): the graphite-tiled centre column as a solid,
// and the stainless-steel vacuum vessel as a faint outline so the coils and plasma stay visible.
// The column armour face is at R = 0.20 m, 18 mm of graphite on the centre tube
// (src/fusion_eq/mast.py, WALL_R). The vessel is 4.0 m across and 4.4 m tall with the PF coils
// inside (Gryaznevich 2005). None of this carries data.
import * as THREE from "three";

const COL = [0.182, 0.20], WALL = 2.0, H = 2.2;  // metres

// A tile texture drawn on a canvas: a grid with dark gaps and a little shade noise per cell, so
// the light picks out the joints.
export function panels(cols, rows, base, spread, gap) {
  const S = 1024, c = document.createElement("canvas"); c.width = c.height = S;
  const x = c.getContext("2d"), w = S / cols, h = S / rows;
  x.fillStyle = gap; x.fillRect(0, 0, S, S);
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
    const v = base + (rnd() - 0.5) * spread;
    x.fillStyle = `rgb(${v},${v},${v + 2})`;
    x.fillRect(i * w + 2, j * h + 2, w - 4, h - 4);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8;
  return t;
}

export function column(coil, SPAN) {
  const grp = new THREE.Group();
  // CylinderGeometry sweeps x = r sin(theta), z = r cos(theta); this theta range covers the same
  // phi = 0..SPAN as the plasma, so the column is cut open on the same quarter.
  const t0 = Math.PI / 2 - SPAN;
  grp.add(coil([COL[0], -1.62, COL[1], 1.62], new THREE.MeshStandardMaterial({ color: 0x3a3c40, metalness: 0.05, roughness: 0.92 })));
  const tiles = panels(6, 16, 62, 22, "#141518");
  tiles.repeat.set(4, 4);
  grp.add(new THREE.Mesh(new THREE.CylinderGeometry(COL[1] + 0.001, COL[1] + 0.001, 3.24, 96, 1, true, t0, SPAN),
    new THREE.MeshStandardMaterial({ map: tiles, metalness: 0.05, roughness: 0.9 })));
  return grp;
}

// Vessel outline: wall circles at the roof, midplane and floor, vertical edges every 30 degrees,
// and the vessel cross-section drawn on both cut planes.
export function outline(SPAN, color = 0x9fb3c8, opacity = 0.28) {
  const v = [], P = (R, Z, phi) => v.push(R * Math.cos(phi), Z, R * Math.sin(phi));
  const seg = (a, b) => { P(...a); P(...b); };
  const N = 96;
  for (const Z of [H, 0, -H]) for (let i = 0; i < N; i++) {
    const a = SPAN * i / N, b = SPAN * (i + 1) / N;
    seg([WALL, Z, a], [WALL, Z, b]);
    if (Z !== 0) seg([COL[1], Z, a], [COL[1], Z, b]);
  }
  for (let k = 1; k * Math.PI / 6 < SPAN - 1e-6; k++) seg([WALL, -H, k * Math.PI / 6], [WALL, H, k * Math.PI / 6]);
  for (const phi of [0, SPAN]) {
    seg([COL[1], H, phi], [WALL, H, phi]); seg([WALL, H, phi], [WALL, -H, phi]); seg([WALL, -H, phi], [COL[1], -H, phi]);
  }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false }));
}

// Column plus outline, as used by Figure 1 (figure.js).
export function vessel(coil, SPAN) {
  const g = new THREE.Group(); g.add(column(coil, SPAN), outline(SPAN)); return g;
}

export const VESSEL = { wall: WALL, height: H, column: COL[1] };
