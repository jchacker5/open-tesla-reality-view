// Look: how the meshes (car, ribbon, shadows) are lit and how the frame is finished, so the car sits in
// the reconstruction instead of looking pasted on top of it.
//
//   Lighting   an environment map captured FROM THE SPLAT around the car (Spark renders the cube, over a
//              sky gradient from path.json "sky"), refreshed as the car moves, plus a sun that is fixed in
//              the world (not riding with the camera) and casts a soft shadow onto a shadow-catcher plane.
//   Tone       ACES Filmic, applied inside the mesh materials only. Spark's splat shader never tone-maps,
//              so the reconstruction keeps its trained colours exactly (the renderer itself runs with
//              NoToneMapping; the final pass only converts linear to sRGB).
//   Post       a linear half-float, 4x MSAA target -> GTAO ambient occlusion computed from the meshes
//              only (the splat writes no depth, so it is kept out of the AO normal pass with a layer)
//              -> subtle bloom on lamps and hot highlights -> output (sRGB).
//   Quality    level 2 = everything, 1 = no AO, 0 = direct render (no post), for slow machines. The
//              viewer's frame-time controller steps it down before it lowers the pixel ratio.
//
// Everything degrades gracefully: if a post pass fails to build, the viewer renders directly.

export const MESH_LAYER = 1; // car, ribbon and shadow catcher: the only things the AO pass sees

const EXPOSURE = 0.92;

// ACES applied in a mesh material's own shader (three only tone-maps when drawing straight to the
// screen, and this pipeline draws into a target first). Lamps and other toneMapped:false materials keep
// their HDR values so the bloom pass can pick them up.
export function patchToneMapping(THREE, root) {
  const pars = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
    "uniform float toneMappingExposure;", `const float toneMappingExposure = ${EXPOSURE.toFixed(3)};`);
  root.traverse((o) => {
    const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
    for (const m of mats) {
      if (!m || m.isShaderMaterial || m.isShadowMaterial || m.toneMapped === false || m.userData.otrvTone) continue;
      m.userData.otrvTone = true;
      const prev = m.onBeforeCompile;
      m.onBeforeCompile = (sh, r) => {
        prev?.call(m, sh, r);
        if (!sh.fragmentShader.includes("#include <tonemapping_fragment>")) return;
        sh.fragmentShader = sh.fragmentShader
          .replace("void main() {", `${pars}\nvoid main() {`)
          .replace("#include <tonemapping_fragment>", "gl_FragColor.rgb = ACESFilmicToneMapping( gl_FragColor.rgb );");
      };
      const key = m.customProgramCacheKey?.bind(m);
      m.customProgramCacheKey = () => (key ? key() : "") + "|otrvACES";
      m.needsUpdate = true;
    }
  });
}

// equirectangular sky for the environment capture: path.json sky colours above the horizon, a neutral
// road grey below it (what the splat doesn't cover shows through as sky or road, never as black)
function skyTexture(THREE, sky) {
  const c = document.createElement("canvas");
  c.width = 64; c.height = 128;
  const g = c.getContext("2d");
  const rgb = (a, k = 1) => `rgb(${a.map((x) => Math.round(255 * Math.min(1, x * k))).join(",")})`;
  const top = sky?.top ?? [0.55, 0.65, 0.78], hor = sky?.horizon ?? [0.72, 0.76, 0.8];
  const grd = g.createLinearGradient(0, 0, 0, 128);
  grd.addColorStop(0, rgb(top, 1.08));
  grd.addColorStop(0.47, rgb(hor, 1.12));
  grd.addColorStop(0.5, rgb(hor, 0.8));
  grd.addColorStop(0.56, "rgb(92,94,96)");
  grd.addColorStop(1, "rgb(58,59,60)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 64, 128);
  const t = new THREE.CanvasTexture(c);
  t.mapping = THREE.EquirectangularReflectionMapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// soft blurred blob under the car: ambient occlusion where the body is closest to the road
function contactTexture(THREE) {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 256;
  const g = c.getContext("2d");
  g.filter = "blur(10px)";
  g.fillStyle = "rgba(0,0,0,0.85)";
  g.beginPath(); g.roundRect(34, 40, 60, 176, 24); g.fill();
  g.filter = "blur(5px)";
  g.fillStyle = "#000";
  for (const [x, y] of [[36, 62], [92, 62], [36, 194], [92, 194]]) { g.beginPath(); g.ellipse(x, y, 9, 22, 0, 0, 2 * Math.PI); g.fill(); }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export async function createLook(THREE, opts) {
  const { renderer, scene, camera, spark, car, M, UP, sky } = opts;
  const look = { level: 0, maxLevel: 0, envReady: false };

  // ---- renderer: tone mapping moves into the materials, shadows on ----
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.VSMShadowMap;
  renderer.shadowMap.autoUpdate = false; // drawn once per frame, in the mesh pass

  // ---- sun: fixed in the world, high and to one side of the first heading, soft VSM shadow ----
  const fwd0 = opts.forward.clone().addScaledVector(UP, -opts.forward.dot(UP)).normalize();
  const side0 = new THREE.Vector3().crossVectors(UP, fwd0).normalize();
  const sunDir = new THREE.Vector3().addScaledVector(UP, 0.82).addScaledVector(side0, 0.42).addScaledVector(fwd0, -0.38).normalize();
  const sun = new THREE.DirectionalLight(0xfff3e2, 1.7);
  sun.castShadow = true;
  sun.shadow.mapSize.set(512, 512); // ~1.8 cm per texel over the 9 m box around the car; VSM blurs it
  const sc = sun.shadow.camera;
  sc.left = sc.bottom = -4.5 * M; sc.right = sc.top = 4.5 * M;
  sc.near = 2 * M; sc.far = 40 * M;
  sun.shadow.radius = 5;
  sun.shadow.blurSamples = 8;
  sun.shadow.bias = -0.0004;
  scene.add(sun, sun.target);
  const fill = new THREE.HemisphereLight(0xdfe8f2, 0x3a3a36, 0.35);
  scene.add(fill);
  for (const l of [sun, fill]) l.layers.enable(MESH_LAYER);
  sc.layers.set(MESH_LAYER);

  // ---- shadow catcher + contact occlusion, children of the car (car-local metres) ----
  const catcher = new THREE.Mesh(new THREE.PlaneGeometry(16, 16),
    new THREE.ShadowMaterial({ opacity: 0.34, transparent: true, depthWrite: false }));
  catcher.rotation.x = -Math.PI / 2;
  catcher.position.y = 0.012;
  catcher.receiveShadow = true;
  catcher.renderOrder = 10; // after the splats, which write no depth
  car.add(catcher);
  const contact = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 5.3),
    new THREE.MeshBasicMaterial({ map: contactTexture(THREE), transparent: true, opacity: 0.62, depthWrite: false, toneMapped: false }));
  contact.rotation.x = -Math.PI / 2;
  contact.position.y = 0.01;
  contact.renderOrder = 10;
  car.add(contact);

  // car meshes cast shadows, see the AO pass, and get ACES in their own shaders
  // everything under the car (body, lamps, shadows, beams) is drawn in the mesh pass only
  const claim = (obj) => obj.traverse((o) => o.layers.set(MESH_LAYER));
  look.adoptCar = (group) => {
    claim(car);
    group.traverse((o) => {
      if (!o.isMesh) return;
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      const glassy = mats.every((m) => m?.transparent && (m.opacity ?? 1) < 0.6);
      o.castShadow = !glassy;
      o.receiveShadow = false;
    });
    patchToneMapping(THREE, group);
  };
  look.adoptOverlay = (obj) => { claim(obj); patchToneMapping(THREE, obj); };

  // ---- environment from the splat ----
  const skyTex = skyTexture(THREE, sky);
  const qUp = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), UP);
  const skyRot = new THREE.Euler().setFromQuaternion(qUp);
  const pmrem = new THREE.PMREMGenerator(renderer);
  let envRT = null;
  const envAt = new THREE.Vector3(1e9, 0, 0);
  let envBusy = false, envClock = -1;
  // while a capture is in flight (it awaits), the scene holds capture-only state: the sky background,
  // no environment, Spark sorting paused. `live` keeps the real state so a frame drawn in between
  // (the loop does not wait for the capture) still sees it
  let live = null;
  scene.environmentIntensity = 1.15;
  look.refreshEnv = async (center, { force = false, update = false, hide = [] } = {}) => {
    if (envBusy) return;
    if (!force && envAt.distanceTo(center) < 10 * M && performance.now() - envClock < 6000) return;
    envBusy = true;
    const t0 = performance.now();
    // Spark re-sorts for every new frame it is drawn in, and each cube face is one; without update the
    // capture reuses the current sort (fine for a blurred environment) and the view's sort is untouched
    const auto = spark.autoUpdate;
    if (!update) spark.autoUpdate = false;
    const bg = scene.background, bgRot = scene.backgroundRotation.clone();
    const env = scene.environment;
    live = { bg, bgRot, env, auto };
    try {
      scene.background = skyTex;
      scene.backgroundRotation.copy(skyRot);
      scene.environment = null;
      const at = center.clone().addScaledVector(UP, 1.0 * M);
      const cube = await spark.renderCubeMap({ scene, worldCenter: at, size: 96, near: 0.1 * M, far: 600 * M,
        hideObjects: [car, ...hide], update, filter: true });
      envRT = pmrem.fromCubemap(cube, envRT);
      live.env = envRT.texture;
      envAt.copy(center); envClock = performance.now();
      look.envReady = true;
      look.envStats = { n: (look.envStats?.n ?? 0) + 1, ms: +(performance.now() - t0).toFixed(1) };
    } catch (e) {
      console.warn("look: environment capture failed, keeping the previous one", e);
    } finally {
      scene.environment = live.env;
      scene.background = bg;
      scene.backgroundRotation.copy(bgRot);
      spark.autoUpdate = auto;
      live = null;
      envBusy = false;
    }
  };

  // ---- layered render ----
  // 1. splat pass: the reconstruction alone into an 8-bit target, blended in sRGB exactly as Spark draws
  //    it on screen (Spark would switch to linear blending in an off-screen target; that brightens the
  //    trained splats, so encodeLinear is forced off for this target).
  // 2. mesh pass: car, ribbon and shadows (MESH_LAYER) into a linear half-float 4x MSAA target with a
  //    transparent background, then GTAO from the meshes' own depth and normals.
  // 3. composite: the mesh layer "over" the splat layer in display space (the same layering as
  //    `otrv render`'s overlay-over-splat), then bloom from the mesh layer added on top.
  const aoCam = new THREE.PerspectiveCamera();
  aoCam.layers.set(MESH_LAYER);
  let gtao = null, bloom = null, splatRT = null, meshRT = null, aoRT = null, quad = null, comp = null;
  const origBeforeRender = spark.onBeforeRender;
  spark.onBeforeRender = function (r, ...rest) {
    origBeforeRender.call(this, r, ...rest);
    if (splatRT && r.getRenderTarget() === splatRT) this.uniforms.encodeLinear.value = false;
  };
  try {
    // half-float targets need EXT_color_buffer_float; without it, render directly (level 0)
    if (!renderer.extensions.has("EXT_color_buffer_float")) throw new Error("no EXT_color_buffer_float");
    const [{ GTAOPass }, { UnrealBloomPass }, { FullScreenQuad }] = await Promise.all([
      import("three/addons/postprocessing/GTAOPass.js"), import("three/addons/postprocessing/UnrealBloomPass.js"),
      import("three/addons/postprocessing/Pass.js")]);
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    const w = Math.max(1, size.x), h = Math.max(1, size.y);
    splatRT = new THREE.WebGLRenderTarget(w, h, { type: THREE.UnsignedByteType, depthBuffer: true });
    meshRT = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: 4 });
    aoRT = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, depthBuffer: false });
    gtao = new GTAOPass(scene, aoCam, w >> 1, h >> 1); // AO and bloom are soft: half resolution
    gtao.updateGtaoMaterial({ radius: 0.6 * M, distanceExponent: 1.5, thickness: 1.5 * M, scale: 1.2, samples: 8, screenSpaceRadius: false });
    gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 5, rings: 2, samples: 8 });
    gtao.blendIntensity = 0.75;
    bloom = new UnrealBloomPass(new THREE.Vector2(w >> 1, h >> 1), 0.22, 0.5, 0.95);
    // bloom is added into the mesh layer's colour only (its alpha stays the mesh coverage), so the
    // composite below can treat light beyond the coverage as additive glow over the splat
    Object.assign(bloom.blendMaterial, { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
      blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor });
    bloom.blendMaterial.needsUpdate = true;
    comp = new THREE.ShaderMaterial({
      uniforms: { tSplat: { value: null }, tMesh: { value: null } },
      vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: `
        uniform sampler2D tSplat, tMesh;
        varying vec2 vUv;
        vec3 toSRGB(vec3 c) { c = max(c, 0.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
        void main() {
          vec4 s = texture2D(tSplat, vUv), m = texture2D(tMesh, vUv);
          float a = clamp(m.a, 0.0, 1.0);
          vec3 core = min(max(m.rgb, 0.0), vec3(a));     // premultiplied linear surface colour
          vec3 glow = max(m.rgb - core, 0.0);              // bloom and lamp light beyond the coverage
          vec3 c = a > 1e-4 ? toSRGB(core / a) : vec3(0.0);
          vec3 rgb = c * a + s.rgb * (1.0 - a) + toSRGB(glow);
          gl_FragColor = vec4(min(rgb, 1.0), a + s.a * (1.0 - a));
        }`,
      depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    });
    quad = new FullScreenQuad(comp);
  } catch (e) {
    console.warn("look: post-processing unavailable, rendering directly", e);
    splatRT = null;
  }

  look.targets = { splatRT, meshRT, aoRT };
  look.maxLevel = quad ? 2 : 0;
  look.level = look.maxLevel;
  look.setLevel = (lvl) => { look.level = Math.max(0, Math.min(look.maxLevel, lvl)); };
  look.setSize = () => {
    if (!quad) return;
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    const w = Math.max(1, size.x), h = Math.max(1, size.y);
    if (splatRT.width === w && splatRT.height === h) return;
    splatRT.setSize(w, h); meshRT.setSize(w, h); aoRT.setSize(w, h);
    gtao.setSize(w >> 1, h >> 1); bloom.setSize(w >> 1, h >> 1);
  };

  // per frame: sun and shadow frustum follow the car
  look.update = () => {
    sun.target.position.copy(car.position);
    sun.position.copy(car.position).addScaledVector(sunDir, 20 * M);
    sun.target.updateMatrixWorld();
  };
  look.setNight = (on) => {
    sun.intensity = on ? 0.22 : 1.7;
    fill.intensity = on ? 0.08 : 0.35;
    scene.environmentIntensity = on ? 0.28 : 0.85;
  };
  const clear = new THREE.Color(), rawBg = new THREE.Color();
  look.render = () => {
    if (!live) return renderLayers();
    // mid-capture: swap the live state in for this draw only (synchronous, so the capture never sees it)
    const cap = { bg: scene.background, bgRot: scene.backgroundRotation.clone(), env: scene.environment, auto: spark.autoUpdate };
    scene.background = live.bg; scene.backgroundRotation.copy(live.bgRot); scene.environment = live.env; spark.autoUpdate = live.auto;
    try { renderLayers(); } finally {
      scene.background = cap.bg; scene.backgroundRotation.copy(cap.bgRot); scene.environment = cap.env; spark.autoUpdate = cap.auto;
    }
  };
  const renderLayers = () => {
    look.update();
    const layers = camera.layers.mask;
    if (look.level === 0 || !quad) { // direct: everything in one pass (no AA, no AO, no bloom)
      renderer.shadowMap.needsUpdate = true;
      camera.layers.enable(MESH_LAYER);
      renderer.render(scene, camera);
      camera.layers.mask = layers;
      return;
    }
    look.setSize();
    renderer.getClearColor(clear);
    const clearA = renderer.getClearAlpha();
    // 1. splat (and anything else on layer 0, such as the map underlay). The target holds display
    //    values, so a colour background is cleared with its raw sRGB numbers (three would write a
    //    background colour as linear into an off-screen target).
    const bg = scene.background;
    if (bg?.isColor) {
      scene.background = null;
      renderer.setClearColor(rawBg.setRGB(bg.r, bg.g, bg.b, THREE.LinearSRGBColorSpace).convertLinearToSRGB(), 1);
    }
    camera.layers.set(0);
    renderer.setRenderTarget(splatRT);
    renderer.render(scene, camera);
    // 2. meshes on a transparent background
    scene.background = null;
    camera.layers.set(MESH_LAYER);
    renderer.setClearColor(0x000000, 0);
    renderer.setRenderTarget(meshRT);
    renderer.shadowMap.needsUpdate = true;
    renderer.render(scene, camera);
    scene.background = bg;
    renderer.setClearColor(clear, clearA);
    camera.layers.mask = layers;
    let meshTex = meshRT;
    if (look.level >= 2) {
      aoCam.copy(camera, false);
      aoCam.layers.set(MESH_LAYER);
      aoCam.updateMatrixWorld();
      gtao.render(renderer, aoRT, meshRT);
      meshTex = aoRT;
    }
    // 3. bloom into the mesh layer, then composite it over the splat on the canvas
    bloom.render(renderer, null, meshTex, 0, false);
    comp.uniforms.tSplat.value = splatRT.texture;
    comp.uniforms.tMesh.value = meshTex.texture;
    renderer.setRenderTarget(null);
    quad.render(renderer);
  };
  look.dispose = () => { for (const t of [splatRT, meshRT, aoRT, envRT]) t?.dispose(); gtao?.dispose(); bloom?.dispose(); pmrem.dispose(); };
  return look;
}
