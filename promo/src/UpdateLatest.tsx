import { linearTiming, TransitionSeries } from "@remotion/transitions";
import { fade } from "@remotion/transitions/fade";
import type React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";
import { C, Clip, clamp, ease, inter, Kicker, mono, Rise, Shade } from "./RenderDemo";

const T = 15;

const SCENES = {
  title: 90,
  viewer: 210,
  driver: 150,
  features: 210,
  cta: 105,
};

export const LATEST_FRAMES =
  Object.values(SCENES).reduce((a, b) => a + b, 0) - T * (Object.keys(SCENES).length - 1);

const Caption: React.FC<{ kicker: string; title: string; sub?: string; color?: string }> = ({
  kicker,
  title,
  sub,
  color = C.accent,
}) => (
  <div style={{ position: "absolute", left: 96, bottom: 84, maxWidth: 1280 }}>
    <Kicker delay={6} color={color}>
      {kicker}
    </Kicker>
    <Rise delay={10}>
      <div style={{ fontFamily: inter, fontWeight: 700, fontSize: 64, color: C.text, lineHeight: 1.05, marginTop: 14 }}>
        {title}
      </div>
    </Rise>
    {sub && (
      <Rise delay={16}>
        <div style={{ fontFamily: inter, fontWeight: 300, fontSize: 30, color: "#c9ced8", marginTop: 14 }}>{sub}</div>
      </Rise>
    )}
  </div>
);

const LatestTitle: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const sp = spring({ frame: f - 4, fps, config: { damping: 200 } });
  return (
    <AbsoluteFill style={{ background: C.bg }}>
      <AbsoluteFill style={{ opacity: 0.42, filter: "blur(10px) saturate(1.2)" }}>
        <Clip src="render/difix.mp4" zoom={[1.12, 1.18]} />
      </AbsoluteFill>
      <AbsoluteFill
        style={{ background: "radial-gradient(ellipse at center, rgba(7,8,10,.32), rgba(7,8,10,.95) 75%)" }}
      />
      <AbsoluteFill style={{ alignItems: "center", justifyContent: "center", textAlign: "center", padding: "0 100px" }}>
        <Kicker delay={2}>open tesla reality view · latest on main</Kicker>
        <div
          style={{
            fontFamily: inter,
            fontWeight: 700,
            fontSize: 108,
            letterSpacing: -3,
            color: C.text,
            marginTop: 22,
            transform: `scale(${0.92 + 0.08 * sp})`,
            opacity: sp,
          }}
        >
          6 Cameras to <span style={{ color: C.accent }}>Offline 3D</span>
        </div>
        <Rise delay={16}>
          <div style={{ fontFamily: inter, fontWeight: 300, fontSize: 38, color: "#c9ced8", marginTop: 20 }}>
            GPS priors, multi-clip stitching, GLB meshes, visloc-rs & local WebGL replay.
          </div>
        </Rise>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

const ViewerScene: React.FC = () => (
  <AbsoluteFill style={{ background: C.bg }}>
    <Clip src="render/viewer-offline.mp4" zoom={[1.0, 1.02]} />
    <Shade />
    <Caption
      kicker="vendored viewer · 100% offline"
      title="Six synced dashcams + live 3D splat."
      sub="three@0.180.0 and @sparkjsdev/spark@2.2.0 bundled locally with zero CDN requests."
      color={C.ai}
    />
  </AbsoluteFill>
);

const DriverScene: React.FC = () => (
  <AbsoluteFill style={{ background: C.bg }}>
    <Clip src="render/difix.mp4" zoom={[1.0, 1.04]} trim={60} />
    <Shade />
    <Caption
      kicker="otrv render --cam chase --enhance difix"
      title="Chase, driver, drone, or free orbit."
      sub="Headless Metal Chromium + NVIDIA Difix on MPS fp16 with optical-flow anti-flicker."
    />
  </AbsoluteFill>
);

const FEATURES = [
  {
    k: "01 · gps-priors",
    t: "Metric GPS Priors",
    d: "SEI GPS fixes fed into COLMAP pose_prior_mapper",
    stat: "--gps-priors · ENU 1:1",
  },
  {
    k: "02 · stitch",
    t: "Multi-Clip Stitch",
    d: "Chain consecutive ±5 s TeslaCam clips seamlessly",
    stat: "otrv prep --stitch",
  },
  {
    k: "03 · export-mesh",
    t: "PLY & GLB Mesh",
    d: "Drivable corridor heightfield + voxel geometry",
    stat: "19.9k verts · 35.7k tris",
  },
  {
    k: "04 · visloc-rs",
    t: "Cross-Platform",
    d: "Single binary gsplat_photos — no COLMAP needed",
    stat: "--backend visloc",
  },
  {
    k: "05 · offline",
    t: "Vendored Replay",
    d: "Local three.js + Spark modules, strict CSP",
    stat: "zero external CDN",
  },
  {
    k: "06 · verified",
    t: "Tested End-to-End",
    d: "Unit, synthetic e2e, render, C++20 sanitizers",
    stat: "364+ tests · Linux + Mac",
  },
];

const FeaturesScene: React.FC = () => {
  const f = useCurrentFrame();
  return (
    <AbsoluteFill style={{ background: C.bg, padding: "84px 96px", justifyContent: "center" }}>
      <Kicker>just landed on main</Kicker>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 26, marginTop: 40 }}>
        {FEATURES.map((s, i) => {
          const p = interpolate(f - 6 - i * 10, [0, 20], [0, 1], { ...clamp, easing: ease });
          const lit = f > 6 + i * 10 + 16;
          return (
            <div
              key={s.k}
              style={{
                opacity: p,
                transform: `translateY(${(1 - p) * 36}px)`,
                border: `1px solid ${lit ? C.accent : C.line}`,
                background: "#0e1014",
                borderRadius: 18,
                padding: "28px 28px",
                boxShadow: lit ? "0 0 36px rgba(61,123,255,.16)" : "none",
              }}
            >
              <div style={{ fontFamily: mono, fontSize: 21, color: C.accent }}>{s.k}</div>
              <div style={{ fontFamily: inter, fontWeight: 500, fontSize: 38, color: C.text, marginTop: 12 }}>{s.t}</div>
              <div style={{ fontFamily: inter, fontWeight: 300, fontSize: 23, color: C.dim, marginTop: 8 }}>{s.d}</div>
              <div style={{ fontFamily: mono, fontSize: 22, color: C.ai, marginTop: 16 }}>{s.stat}</div>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

const LatestCta: React.FC = () => (
  <AbsoluteFill style={{ background: C.bg }}>
    <AbsoluteFill style={{ opacity: 0.36 }}>
      <Clip src="render/difix.mp4" zoom={[1.0, 1.05]} trim={120} />
    </AbsoluteFill>
    <AbsoluteFill
      style={{ background: "radial-gradient(ellipse at center, rgba(7,8,10,.35), rgba(7,8,10,.95) 75%)" }}
    />
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center", textAlign: "center" }}>
      <Kicker>mit licensed · local-first · open source</Kicker>
      <Rise delay={6}>
        <div style={{ fontFamily: inter, fontWeight: 700, fontSize: 84, color: C.text, marginTop: 20 }}>
          Open Tesla <span style={{ color: C.accent }}>Reality View</span>
        </div>
      </Rise>
      <Rise delay={14}>
        <div style={{ fontFamily: mono, fontSize: 36, color: "#c9ced8", marginTop: 26 }}>
          github.com/jchacker5/open-tesla-reality-view
        </div>
      </Rise>
      <Rise delay={22}>
        <div style={{ fontFamily: inter, fontWeight: 300, fontSize: 24, color: C.dim, marginTop: 36 }}>
          Difix weights: NVIDIA License, non-commercial use only.
        </div>
      </Rise>
    </AbsoluteFill>
  </AbsoluteFill>
);

export const UpdateLatest: React.FC = () => {
  const order: [keyof typeof SCENES, React.FC][] = [
    ["title", LatestTitle],
    ["viewer", ViewerScene],
    ["driver", DriverScene],
    ["features", FeaturesScene],
    ["cta", LatestCta],
  ];
  return (
    <TransitionSeries>
      {order.flatMap(([k, S], i) => {
        const seq = (
          <TransitionSeries.Sequence key={k} durationInFrames={SCENES[k]}>
            <S />
          </TransitionSeries.Sequence>
        );
        return i === 0
          ? [seq]
          : [
              <TransitionSeries.Transition
                key={`${k}-t`}
                presentation={fade()}
                timing={linearTiming({ durationInFrames: T })}
              />,
              seq,
            ];
      })}
    </TransitionSeries>
  );
};
