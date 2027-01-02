"use client";

import { useEffect, useRef, useState } from "react";
import Image from "next/image";
import styles from "./melyron-robot-video.module.css";

const VIDEO_SRC = "/images/identity/melyron-robot-idle-loop.mp4";
const POSTER_SRC = "/images/identity/melyron-robot-poster.webp";

/**
 * Melyron robot identity loop (Carbon & Citrus), replacing the former
 * inline SVG robot. Decorative: aria-hidden, muted autoplay loop.
 * Reduced-motion users (and the pre-hydration render) get the static
 * poster instead, so no motion ever starts for them and the video is
 * not downloaded.
 */
export function MelyronRobotVideo({ variant = "hero" }: { variant?: "hero" | "workspace" }) {
  const [motionOk, setMotionOk] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    let visible = true;
    const sync = () => {
      if (visible && !document.hidden) void video.play().catch(() => {});
      else video.pause();
    };
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    });
    observer.observe(video);
    document.addEventListener("visibilitychange", sync);
    return () => { observer.disconnect(); document.removeEventListener("visibilitychange", sync); };
  }, [motionOk]);

  useEffect(() => {
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setMotionOk(!motion.matches);
    update();
    motion.addEventListener("change", update);
    return () => motion.removeEventListener("change", update);
  }, []);

  if (!motionOk) {
    return (
      <Image
        className={`${styles.robot} ${styles[variant]}`}
        src={POSTER_SRC}
        width={720}
        height={720}
        alt=""
        aria-hidden="true"
        priority={variant === "hero"}
        data-variant={variant}
      />
    );
  }

  return (
    <video
      className={`${styles.robot} ${styles[variant]}`}
      src={VIDEO_SRC}
      poster={POSTER_SRC}
      width={720}
      height={720}
      autoPlay
      muted
      loop
      playsInline
      preload="auto"
      ref={(node) => { videoRef.current = node; if (node) node.playbackRate = 1.3; }}
      aria-hidden="true"
      tabIndex={-1}
      data-variant={variant}
    />
  );
}
