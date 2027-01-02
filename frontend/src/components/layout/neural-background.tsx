"use client";

import { useEffect, useRef } from "react";
import { isDesktopRuntime } from "@/lib/runtime";

type Node = { x: number; y: number; phase: number };
type Pulse = { edge: number; progress: number; speed: number; color: string };

export function NeuralBackground() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const scheme = window.matchMedia("(prefers-color-scheme: light)");
    const colors = ["#F5E24A", "#FF7A1A", "#4DD0C4"];
    let width = 0;
    let height = 0;
    let frame = 0;
    let last = 0;
    let time = 0;
    let pointerX = -1000;
    let pointerY = -1000;
    let nodes: Node[] = [];
    let edges: Array<[number, number]> = [];
    let pulses: Pulse[] = [];

    function resize() {
      if (!canvas || !context) return;
      width = window.innerWidth;
      height = window.innerHeight;
      const ratio = isDesktopRuntime() ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      nodes = [];
      edges = [];
      let previous: number[] = [];
      [5, 7, 8, 7, 5].forEach((count, layer) => {
        const current: number[] = [];
        for (let index = 0; index < count; index++) {
          current.push(nodes.length);
          nodes.push({ x: width * (0.08 + layer / 4 * 0.86), y: height * (0.1 + 0.8 * (index + 1) / (count + 1)), phase: Math.random() * Math.PI * 2 });
        }
        previous.forEach((from) => current.forEach((to) => edges.push([from, to])));
        previous = current;
      });
      pulses = Array.from({ length: 24 }, (_, index) => ({
        edge: Math.floor(Math.random() * edges.length),
        progress: Math.random(),
        speed: 0.003 + Math.random() * 0.006,
        color: colors[index % colors.length],
      }));
      draw();
    }

    function draw() {
      if (!context) return;
      const theme = document.documentElement.dataset.theme;
      const light = theme === "light" || (theme === "system" && scheme.matches);
      context.clearRect(0, 0, width, height);
      const points = nodes.map((node) => ({
        x: node.x + Math.sin(time + node.phase) * 7,
        y: node.y + Math.cos(time + node.phase) * 8,
      }));
      context.globalAlpha = light ? 0.4 : 0.65;
      context.strokeStyle = light ? "rgba(120,90,0,.10)" : "rgba(245,226,74,.08)";
      context.lineWidth = 1;
      context.beginPath();
      edges.forEach(([from, to]) => {
        context.moveTo(points[from].x, points[from].y);
        context.lineTo(points[to].x, points[to].y);
      });
      context.stroke();
      pulses.forEach((pulse) => {
        const edge = edges[pulse.edge];
        if (!edge) return;
        const from = points[edge[0]];
        const to = points[edge[1]];
        context.fillStyle = pulse.color;
        context.beginPath();
        context.arc(from.x + (to.x - from.x) * pulse.progress, from.y + (to.y - from.y) * pulse.progress, 3, 0, Math.PI * 2);
        context.fill();
      });
      points.forEach((point) => {
        const proximity = Math.max(0, 1 - Math.hypot(point.x - pointerX, point.y - pointerY) / 150);
        context.fillStyle = proximity > 0 ? "#FF7A1A" : "#F5E24A";
        context.beginPath();
        context.arc(point.x, point.y, 3 + proximity * 5, 0, Math.PI * 2);
        context.fill();
        if (proximity > 0) {
          context.strokeStyle = "#FF7A1A";
          context.beginPath();
          context.arc(point.x, point.y, 10 + proximity * 12, 0, Math.PI * 2);
          context.stroke();
        }
      });
      context.globalAlpha = 1;
    }

    function tick(now: number) {
      // Desktop WebView on CPU-only laptops: cap the ambient canvas
      // at ~12fps so it never competes with page transitions/scroll.
      if (isDesktopRuntime() && last && now - last < 80) {
        frame = requestAnimationFrame(tick);
        return;
      }
      const step = last ? Math.min((now - last) / 16.67, 3) : 1;
      last = now;
      time += 0.01 * step;
      pulses.forEach((pulse) => {
        pulse.progress += pulse.speed * step;
        if (pulse.progress >= 1) {
          pulse.progress = 0;
          pulse.edge = Math.floor(Math.random() * edges.length);
        }
      });
      draw();
      frame = requestAnimationFrame(tick);
    }
    // CR4-15: animation pauses when the window loses focus or the
    // user has been idle for a minute; activity resumes it.
    let focused = true;
    let idleTimer = 0;
    function scheduleIdlePause() {
      window.clearTimeout(idleTimer);
      idleTimer = window.setTimeout(() => {
        focused = false;
        updateMotion();
      }, 60_000);
    }
    function updateMotion() {
      cancelAnimationFrame(frame);
      last = 0;
      pointerX = pointerY = -1000;
      // Desktop: static frame only. Animated canvas under translucent
      // cards forces full-window recompositing in WebView2 (scroll lag).
      if (!isDesktopRuntime() && !motion.matches && !document.hidden && focused) {
        frame = requestAnimationFrame(tick);
      } else draw();
    }
    function onFocus() {
      focused = true;
      scheduleIdlePause();
      updateMotion();
    }
    function onBlur() {
      focused = false;
      window.clearTimeout(idleTimer);
      updateMotion();
    }
    function onActivity() {
      if (!focused) onFocus();
      else scheduleIdlePause();
    }
    function move(event: PointerEvent) {
      onActivity();
      if (motion.matches) return;
      pointerX = event.clientX;
      pointerY = event.clientY;
    }
    function leave() { pointerX = pointerY = -1000; }
    const observer = new MutationObserver(draw);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    resize();
    updateMotion();
    // Drag-resizing fires resize continuously; rebuilding the node
    // graph and reallocating the canvas per event janks the window
    // drag (worst in the desktop WebView). Debounce to one rebuild
    // after the size settles, and skip no-op resizes entirely.
    let resizeTimer = 0;
    function onResize() {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        if (window.innerWidth !== width || window.innerHeight !== height) resize();
      }, 150);
    }
    window.addEventListener("resize", onResize);
    window.addEventListener("pointermove", move, { passive: true });
    document.documentElement.addEventListener("pointerleave", leave);
    document.addEventListener("visibilitychange", updateMotion);
    window.addEventListener("focus", onFocus);
    window.addEventListener("blur", onBlur);
    window.addEventListener("keydown", onActivity, { passive: true });
    scheduleIdlePause();
    motion.addEventListener("change", updateMotion);
    scheme.addEventListener("change", draw);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("resize", onResize);
      window.clearTimeout(resizeTimer);
      window.removeEventListener("pointermove", move);
      document.documentElement.removeEventListener("pointerleave", leave);
      document.removeEventListener("visibilitychange", updateMotion);
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("blur", onBlur);
      window.removeEventListener("keydown", onActivity);
      window.clearTimeout(idleTimer);
      motion.removeEventListener("change", updateMotion);
      scheme.removeEventListener("change", draw);
    };
  }, []);

  return <div className="neural-background" aria-hidden="true">
    <span className="ambient-orb ambient-orb-lemon" />
    <span className="ambient-orb ambient-orb-orange" />
    <canvas ref={canvasRef} />
  </div>;
}
