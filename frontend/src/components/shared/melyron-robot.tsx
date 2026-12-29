"use client";

import { useEffect, useRef } from "react";
import styles from "./melyron-robot.module.css";

/**
 * Melyron robot v2 — premium Carbon & Citrus agent, inline SVG + CSS.
 * No text anywhere: abstract bars, dots and nodes only. Interactive:
 * eyes/head follow the pointer (rAF-throttled, transform only), hover
 * lifts the core glow, click/tap triggers a bounce + antenna spin.
 * Decorative: aria-hidden, fully reduced-motion safe.
 */
export function MelyronRobot({ variant = "hero" }: { variant?: "hero" | "workspace" }) {
  const rootRef = useRef<SVGSVGElement>(null);
  const frameRef = useRef(0);

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const onMove = (event: PointerEvent) => {
      if (frameRef.current) return;
      frameRef.current = requestAnimationFrame(() => {
        frameRef.current = 0;
        const rect = root.getBoundingClientRect();
        const x = Math.max(-1, Math.min(1, ((event.clientX - rect.left) / rect.width) * 2 - 1));
        const y = Math.max(-1, Math.min(1, ((event.clientY - rect.top) / rect.height) * 2 - 1));
        root.style.setProperty("--look-x", x.toFixed(3));
        root.style.setProperty("--look-y", y.toFixed(3));
      });
    };
    const onLeave = () => {
      root.style.setProperty("--look-x", "0");
      root.style.setProperty("--look-y", "0");
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", onLeave);
    return () => {
      window.removeEventListener("pointermove", onMove);
      document.documentElement.removeEventListener("pointerleave", onLeave);
      if (frameRef.current) cancelAnimationFrame(frameRef.current);
    };
  }, []);

  const onTap = () => {
    const root = rootRef.current;
    if (!root) return;
    root.classList.remove(styles.tapped);
    // Restart the bounce/spin animation on every tap.
    void root.getBoundingClientRect();
    root.classList.add(styles.tapped);
  };

  const uid = variant;
  return (
    <svg
      ref={rootRef}
      className={styles.robot}
      viewBox="0 0 640 360"
      role="presentation"
      aria-hidden="true"
      focusable="false"
      data-variant={variant}
      onPointerDown={onTap}
    >
      <defs>
        <linearGradient id={`shell-${uid}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" className={styles.stopShellHi} />
          <stop offset="0.55" className={styles.stopShell} />
          <stop offset="1" className={styles.stopShellLo} />
        </linearGradient>
        <linearGradient id={`visor-${uid}`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" className={styles.stopVisorHi} />
          <stop offset="1" className={styles.stopVisorLo} />
        </linearGradient>
        <radialGradient id={`core-${uid}`} cx="0.5" cy="0.5" r="0.5">
          <stop offset="0" className={styles.stopCoreHi} />
          <stop offset="0.7" className={styles.stopCore} />
          <stop offset="1" className={styles.stopCoreLo} />
        </radialGradient>
        <radialGradient id={`halo-${uid}`} cx="0.5" cy="0.5" r="0.5">
          <stop offset="0" className={styles.stopHalo} />
          <stop offset="1" className={styles.stopHaloEdge} />
        </radialGradient>
      </defs>

      {/* halo + orbit ring with connected nodes */}
      <circle className={styles.halo} cx="320" cy="178" r="150" fill={`url(#halo-${uid})`} />
      <circle className={styles.orbit} cx="320" cy="178" r="154" />
      <g className={styles.orbitSpin}>
        <line x1="474" y1="178" x2="429" y2="287" className={styles.nodeLink} />
        <line x1="429" y1="287" x2="211" y2="287" className={styles.nodeLink} />
        <circle cx="474" cy="178" r="6" className={styles.nodeOrange} />
        <circle cx="429" cy="287" r="5" className={styles.nodeLemon} />
        <circle cx="211" cy="287" r="5" className={styles.nodeTeal} />
      </g>
      <g className={styles.orbitSpinRev}>
        <circle cx="166" cy="178" r="4.5" className={styles.nodeLemon} />
        <circle cx="320" cy="24" r="4" className={styles.nodeOrange} />
      </g>

      {/* data particles flowing toward the robot */}
      <circle className={`${styles.particle} ${styles.particleA}`} cx="86" cy="120" r="4" />
      <circle className={`${styles.particle} ${styles.particleB}`} cx="70" cy="210" r="3.5" />
      <circle className={`${styles.particle} ${styles.particleC}`} cx="104" cy="282" r="3" />
      <path d="M86 120 Q180 150 252 196" className={styles.flowLine} />
      <path d="M70 210 Q170 214 246 222" className={styles.flowLine} />

      {/* abstract side panel: chart (hero) / thinking rows (workspace) */}
      {variant === "hero" ? (
        <g className={styles.panel}>
          <rect x="452" y="150" width="146" height="122" rx="18" className={styles.panelCard} />
          <circle cx="474" cy="172" r="5" className={styles.nodeOrange} />
          <rect x="488" y="168" width="44" height="8" rx="4" className={styles.abstractBar} />
          <rect x="474" y="232" width="16" height="26" rx="4" className={`${styles.bar} ${styles.bar1}`} />
          <rect x="500" y="220" width="16" height="38" rx="4" className={`${styles.bar} ${styles.bar2}`} />
          <rect x="526" y="208" width="16" height="50" rx="4" className={`${styles.bar} ${styles.bar3}`} />
          <rect x="552" y="196" width="16" height="62" rx="4" className={`${styles.bar} ${styles.bar4}`} />
          <path d="M478 226 L512 212 L538 200 L572 184" className={styles.trend} />
          <circle cx="572" cy="184" r="4.5" className={styles.nodeLemon} />
        </g>
      ) : (
        <g className={styles.panel}>
          <rect x="452" y="150" width="146" height="122" rx="18" className={styles.panelCard} />
          <circle cx="478" cy="176" r="10" className={styles.thinkOrb} />
          <circle cx="504" cy="176" r="4" className={`${styles.thinkDot} ${styles.thinkDot1}`} />
          <circle cx="520" cy="176" r="4" className={`${styles.thinkDot} ${styles.thinkDot2}`} />
          <circle cx="536" cy="176" r="4" className={`${styles.thinkDot} ${styles.thinkDot3}`} />
          {[0, 1, 2].map((row) => (
            <g key={row} className={styles.taskRow} style={{ animationDelay: `${row * 0.5}s` }}>
              <circle cx="474" cy={208 + row * 24} r="6" className={styles.taskNode} />
              <rect x="490" y={204 + row * 24} width={86 - row * 18} height="8" rx="4" className={styles.abstractBar} />
            </g>
          ))}
        </g>
      )}

      {/* robot */}
      <g className={styles.bounce}>
        <g className={styles.body}>
          {/* articulated arms */}
          <g className={styles.armLeft}>
            <path d="M252 214 Q214 226 204 262" className={styles.limb} />
            <circle cx="252" cy="214" r="11" className={styles.joint} />
            <circle cx="204" cy="266" r="10" className={styles.hand} />
            <circle cx="204" cy="266" r="4" className={styles.handCore} />
          </g>
          <g className={styles.armRight}>
            <path d="M388 214 Q428 204 446 176" className={styles.limb} />
            <circle cx="388" cy="214" r="11" className={styles.joint} />
            <circle cx="448" cy="172" r="10" className={styles.hand} />
            <circle cx="448" cy="172" r="4" className={styles.handCore} />
          </g>

          {/* tapered torso with chest core */}
          <path
            d="M258 196 Q320 182 382 196 L372 282 Q320 296 268 282 Z"
            fill={`url(#shell-${uid})`}
            className={styles.torso}
          />
          <path d="M258 196 Q320 182 382 196 L380 214 Q320 200 260 214 Z" className={styles.torsoSheen} />
          <circle cx="320" cy="242" r="21" className={styles.coreRing} />
          <circle cx="320" cy="242" r="14" fill={`url(#core-${uid})`} className={styles.core} />
          <rect x="282" y="272" width="76" height="6" rx="3" className={styles.waistLine} />

          {/* neck + head */}
          <rect x="306" y="176" width="28" height="18" rx="6" className={styles.neck} />
          <g className={styles.head}>
            <g className={styles.antenna}>
              <path d="M320 62 Q320 44 330 34" className={styles.antennaStem} />
              <circle cx="333" cy="31" r="10" className={styles.antennaGlow} />
              <circle cx="333" cy="31" r="5.5" className={styles.antennaTip} />
            </g>
            <rect x="238" y="104" width="14" height="38" rx="7" className={styles.ear} />
            <rect x="388" y="104" width="14" height="38" rx="7" className={styles.ear} />
            <path
              d="M252 108 Q252 62 320 58 Q388 62 388 108 L384 152 Q382 184 320 186 Q258 184 256 152 Z"
              fill={`url(#shell-${uid})`}
              className={styles.skull}
            />
            <path d="M252 108 Q252 62 320 58 Q388 62 388 108 L387 122 Q320 104 253 122 Z" className={styles.skullSheen} />
            {/* dark glass visor with glowing citrus eyes */}
            <rect x="268" y="96" width="104" height="62" rx="30" fill={`url(#visor-${uid})`} className={styles.visor} />
            <path d="M280 108 Q320 96 360 108 L358 120 Q320 110 282 120 Z" className={styles.visorGloss} />
            <g className={styles.eyes}>
              <rect x="292" y="118" width="15" height="22" rx="7.5" className={styles.eye} />
              <rect x="333" y="118" width="15" height="22" rx="7.5" className={styles.eye} />
            </g>
            <rect x="306" y="146" width="28" height="5" rx="2.5" className={styles.mouth} />
          </g>
        </g>
      </g>

      {/* hover platform + reflection */}
      <ellipse className={styles.platformGlow} cx="320" cy="322" rx="104" ry="13" />
      <ellipse className={styles.platform} cx="320" cy="318" rx="88" ry="11" />
      <ellipse className={styles.platformRing} cx="320" cy="318" rx="62" ry="7" />
    </svg>
  );
}
