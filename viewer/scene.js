// Optional scene layer: photographic road, tracked vehicles, lights, signs, clay, chevrons, tap-to-go.
// Loaded by the viewer when features.json (or a probe) says the JSON assets exist. Missing files are skipped.

import { MESH_LAYER } from "./look.js";

const NIGHT_BG = 0x02050c;
const DAY_BG = 0x0b0d10;

function loadJson(name, allowed) {
  if (allowed === false) return Promise.resolve(null);
  return fetch(name, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null), () => null);
}

function claim(obj) {
  obj.traverse((o) => o.layers.set(MESH_LAYER));
}

function boxMesh(THREE, l, w, h, color, { emissive = 0, opacity = 1 } = {}) {
  const m = new THREE.Mesh(
    new THREE.BoxGeometry(w, h, l),
    new THREE.MeshStandardMaterial({
      color, roughness: 0.55, metalness: 0.08, emissive, emissiveIntensity: emissive ? 1.6 : 0,
      transparent: opacity < 1, opacity,
    }),
  );
  m.castShadow = true;
  return m;
}

export async function attachScene(THREE, opts) {
  const { scene, camera, renderer, look, M, UP, features, frames, seek, toast, car, ribbon, splat, spark } = opts;
  const root = new THREE.Group();
  root.name = "otrvScene";
  scene.add(root);
  const clayRoot = new THREE.Group();
  clayRoot.name = "otrvClay";
  clayRoot.visible = false;
  scene.add(clayRoot);
  const mapRoot = new THREE.Group();
  mapRoot.name = "otrvFullMap";
  mapRoot.visible = false;
  scene.add(mapRoot);
  const chevrons = new THREE.Group();
  root.add(chevrons);
  const ray = new THREE.Raycaster();
  ray.layers.enable(MESH_LAYER);
  const ndc = new THREE.Vector2();
  const groundPlane = new THREE.Plane();
  const hitPoint = new THREE.Vector3();
  const roadHit = [];
  const mapHit = [];
  let night = false, clay = false, fullMap = false, layer = "full";
  let actors = [], lights = [], chevronMats = [];
  let mapLine = null, mapFrames = [];
  const dayBg = scene.background?.isColor ? scene.background.clone() : new THREE.Color(DAY_BG);

  const [road, actorData, lightData, signData, clayData, mapData] = await Promise.all([
    loadJson("road.json", features?.road),
    loadJson("actors.json", features?.actors),
    loadJson("lights.json", features?.lights),
    loadJson("signs.json", features?.signs),
    loadJson("clay.json", features?.clay),
    loadJson("fullmap.json", features?.fullmap),
  ]);

  if (road?.vertices?.length) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(road.vertices.flat(), 3));
    geo.setAttribute("uv", new THREE.Float32BufferAttribute(road.uvs.flat(), 2));
    geo.setIndex(road.faces.flat());
    geo.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      color: 0x8a8e94, roughness: 0.92, metalness: 0.02, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    });
    if (road.texture) {
      const tex = await new THREE.TextureLoader().loadAsync(road.texture).catch(() => null);
      if (tex) {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = renderer.capabilities.getMaxAnisotropy?.() ?? 8;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        mat.map = tex;
        mat.color.set(0xffffff);
      }
    }
    const mesh = new THREE.Mesh(geo, mat);
    mesh.receiveShadow = true;
    mesh.userData.road = true;
    root.add(mesh);
    roadHit.push(mesh);
  }

  if (actorData?.tracks) {
    for (const tr of actorData.tracks) {
      const body = boxMesh(THREE, tr.length * M, tr.width * M, tr.height * M, new THREE.Color(...tr.color));
      body.position.copy(new THREE.Vector3(...tr.samples[0].p));
      root.add(body);
      actors.push({ mesh: body, samples: tr.samples });
    }
  }

  const LAMP = { red: 0xff2a2a, amber: 0xffb020, green: 0x2ee56a, off: 0x1a1c20 };
  if (lightData?.heads) {
    for (const h of lightData.heads) {
      const g = new THREE.Group();
      g.position.copy(new THREE.Vector3(...h.p));
      const lamps = ["red", "amber", "green"].map((c, i) => {
        const s = new THREE.Mesh(
          new THREE.SphereGeometry(0.12 * M, 12, 10),
          new THREE.MeshStandardMaterial({ color: LAMP.off, emissive: LAMP[c], emissiveIntensity: 0.15, roughness: 0.3 }),
        );
        s.position.addScaledVector(UP, (0.35 - i * 0.35) * M);
        g.add(s);
        return { color: c, mesh: s };
      });
      root.add(g);
      lights.push({ group: g, lamps, samples: h.samples || [] });
    }
  }

  if (signData?.signs) {
    for (const s of signData.signs) {
      const [sw, sh] = s.size;
      const geo = s.diamond
        ? new THREE.PlaneGeometry(sw * M, sh * M)
        : new THREE.PlaneGeometry(sw * M, sh * M);
      const mat = new THREE.MeshStandardMaterial({ color: 0xf2f2e8, roughness: 0.45, side: THREE.DoubleSide });
      if (s.texture) {
        const tex = await new THREE.TextureLoader().loadAsync(s.texture).catch(() => null);
        if (tex) { tex.colorSpace = THREE.SRGBColorSpace; mat.map = tex; mat.color.set(0xffffff); }
      }
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(new THREE.Vector3(...s.p));
      const n = new THREE.Vector3(...s.normal);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n.normalize());
      if (s.diamond) mesh.rotateZ(Math.PI / 4);
      root.add(mesh);
    }
  }

  if (clayData) {
    const paint = new THREE.LineBasicMaterial({ color: 0xf4f1c8 });
    const addLine = (pts, mat) => {
      if (!pts?.length) return;
      const geo = new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(...p)));
      clayRoot.add(new THREE.Line(geo, mat));
    };
    for (const lane of clayData.lanes || []) addLine(lane, paint);
    addLine(clayData.centre, new THREE.LineDashedMaterial({ color: 0xfff4b0, dashSize: 0.8 * M, gapSize: 0.7 * M }));
    clayRoot.traverse((o) => { if (o.isLine && o.computeLineDistances) o.computeLineDistances(); });
    for (const cw of clayData.crosswalks || []) {
      for (const [a, b] of cw.stripes || []) {
        const dir = new THREE.Vector3(...b).sub(new THREE.Vector3(...a));
        const len = dir.length();
        const mesh = new THREE.Mesh(
          new THREE.BoxGeometry(0.12 * M, 0.02 * M, len),
          new THREE.MeshStandardMaterial({ color: 0xf5f2e4, roughness: 0.6, emissive: 0xf5f2e4, emissiveIntensity: 0.08 }),
        );
        mesh.position.copy(new THREE.Vector3(...a).add(new THREE.Vector3(...b)).multiplyScalar(0.5));
        mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), dir.normalize());
        clayRoot.add(mesh);
      }
    }
    for (const b of clayData.buildings || []) {
      const [sx, sy, sz] = b.size;
      const mesh = boxMesh(THREE, sz * M, sx * M, sy * M, 0xb9c4ce, { opacity: 0.92 });
      mesh.position.copy(new THREE.Vector3(...b.p));
      mesh.rotateOnAxis(UP, b.yaw || 0);
      clayRoot.add(mesh);
    }
  }

  if (mapData?.frames?.length) {
    mapFrames = mapData.frames.map((fr) => ({ t: fr.t, p: new THREE.Vector3(...fr.p), f: new THREE.Vector3(...fr.f) }));
    const pts = mapFrames.map((fr) => fr.p);
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    mapLine = new THREE.Line(geo, new THREE.LineBasicMaterial({
      color: 0x5ad4ff, transparent: true, opacity: 0.9, depthTest: true,
    }));
    mapLine.visible = true;
    mapRoot.add(mapLine);
    const right = new THREE.Vector3();
    const strip = [];
    const hw = 1.6 * M;
    for (const fr of mapFrames) {
      right.crossVectors(fr.f, UP).normalize();
      strip.push(fr.p.clone().addScaledVector(right, -hw), fr.p.clone().addScaledVector(right, hw));
    }
    if (strip.length >= 4) {
      const spos = [], idx = [];
      for (const p of strip) spos.push(p.x, p.y, p.z);
      for (let i = 0; i < mapFrames.length - 1; i++) {
        const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
        idx.push(a, c, b, b, c, d);
      }
      const sgeo = new THREE.BufferGeometry();
      sgeo.setAttribute("position", new THREE.Float32BufferAttribute(spos, 3));
      sgeo.setIndex(idx);
      sgeo.computeVertexNormals();
      const stripMesh = new THREE.Mesh(sgeo, new THREE.MeshStandardMaterial({
        color: 0x3aa0c8, roughness: 0.85, transparent: true, opacity: 0.28, depthWrite: false,
      }));
      stripMesh.name = "otrvFullMapStrip";
      mapRoot.add(stripMesh);
      mapHit.push(stripMesh);
    }
  }

  // Glowing sky turn chevrons along the driven path, 8 m apart.
  {
    const step = 8;
    const geo = new THREE.ConeGeometry(0.45 * M, 1.1 * M, 3);
    geo.rotateX(Math.PI / 2);
    for (let i = 0; i < frames.length - 1; i += Math.max(1, Math.round(step / Math.max(0.2, frames[i].p.distanceTo(frames[i + 1].p) / Math.max(M, 1e-6))))) {
      const f = frames[i];
      const mat = new THREE.MeshStandardMaterial({
        color: 0x3d7bff, emissive: 0x3d7bff, emissiveIntensity: 0.55, roughness: 0.35, transparent: true, opacity: 0.0,
      });
      const m = new THREE.Mesh(geo, mat);
      m.position.copy(f.p).addScaledVector(UP, 6.5 * M);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), f.f.clone().normalize());
      chevrons.add(m);
      chevronMats.push({ mesh: m, t: f.t, f: f.f });
    }
  }

  claim(root);
  claim(clayRoot);
  claim(mapRoot);
  look?.adoptOverlay?.(root);
  look?.adoptOverlay?.(clayRoot);
  look?.adoptOverlay?.(mapRoot);

  function sample(samples, t) {
    if (!samples?.length) return null;
    let lo = 0, hi = samples.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; samples[m].t < t ? (lo = m + 1) : (hi = m); }
    return samples[Math.max(0, lo)];
  }

  function applyLayer() {
    const overlays = layer !== "splat";
    root.visible = overlays && !clay;
    clayRoot.visible = overlays && clay;
    mapRoot.visible = fullMap;
    if (car) car.visible = overlays && car.visible;
    if (ribbon) ribbon.visible = overlays && !clay;
    if (splat) splat.visible = !clay && layer !== "difix";
    if (spark) spark.visible = !clay && layer !== "difix";
  }

  const api = {
    get layer() { return layer; },
    get night() { return night; },
    get clay() { return clay; },
    get fullMap() { return fullMap; },
    has: {
      road: !!road, actors: !!actorData?.tracks?.length, lights: !!lightData?.heads?.length,
      signs: !!signData?.signs?.length, clay: !!clayData, fullmap: !!mapData, difix: !!features?.difix,
    },
    setNight(on) {
      night = !!on;
      scene.background = new THREE.Color(night ? NIGHT_BG : dayBg.getHex());
      look?.setNight?.(night);
      for (const c of chevronMats) c.mesh.material.emissiveIntensity = night ? 2.4 : 0.55;
    },
    setClay(on) {
      clay = !!on;
      applyLayer();
    },
    setLayer(name) {
      layer = name;
      applyLayer();
    },
    setFullMap(on) {
      fullMap = !!on;
      if (on && !mapData) toast?.("No stitched full map yet — run `otrv map` on consecutive windows");
      applyLayer();
    },
    tap(clientX, clientY) {
      const rect = renderer.domElement.getBoundingClientRect();
      ndc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
      const targets = fullMap ? roadHit.concat(mapHit) : roadHit;
      const hits = targets.length ? ray.intersectObjects(targets, false) : [];
      let p = hits[0]?.point;
      if (!p && frames[0]) {
        groundPlane.setFromNormalAndCoplanarPoint(UP, frames[0].p);
        if (!ray.ray.intersectPlane(groundPlane, hitPoint)) return null;
        p = hitPoint;
      }
      if (!p) return null;
      const pool = fullMap && mapFrames.length ? mapFrames : frames;
      let best = pool[0], d = Infinity;
      for (const f of pool) {
        const dd = f.p.distanceToSquared(p);
        if (dd < d) { d = dd; best = f; }
      }
      const localEnd = frames[frames.length - 1]?.t ?? best.t;
      const localStart = frames[0]?.t ?? 0;
      if (best.t < localStart - 0.05 || best.t > localEnd + 0.05) {
        const sec = mapData?.sections?.find((s) => best.t >= s.t0 && best.t <= s.t1);
        toast?.(sec ? `full map — ${sec.name}` : "full map");
        return null;
      }
      seek?.(best.t);
      toast?.("tap-to-go");
      return best.t;
    },
    update(t, tel) {
      for (const a of actors) {
        const s = sample(a.samples, t);
        if (!s) continue;
        a.mesh.position.set(...s.p);
        a.mesh.rotation.set(0, s.yaw || 0, 0);
        a.mesh.visible = (s.visible ?? 1) > 0.15;
      }
      for (const h of lights) {
        const s = sample(h.samples, t);
        const col = s?.color || "off";
        for (const lamp of h.lamps) {
          lamp.mesh.material.emissiveIntensity = lamp.color === col ? (night ? 3.2 : 1.8) : 0.08;
        }
      }
      const blinkL = !!tel?.blinkL, blinkR = !!tel?.blinkR, blinkOn = (t * 1.5) % 1 < 0.55;
      const turn = blinkL && blinkOn ? -1 : blinkR && blinkOn ? 1 : 0;
      for (const c of chevronMats) {
        const ahead = c.t >= t - 0.4 && c.t <= t + 8;
        let op = ahead ? 0.18 : 0.0;
        if (turn && ahead) op = night ? 0.95 : 0.72;
        c.mesh.material.opacity = op;
        c.mesh.visible = op > 0.02;
      }
      applyLayer();
    },
  };
  applyLayer();
  return api;
}
