"""Tier 1: Deterministic DOM, Geometry, Fitts Touch Target, and APCA Contrast Guard (0% flake)."""
from __future__ import annotations

import time
from typing import Any

from ..core import GateContext, ScreenSample, TierResult


def apca_lc(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    """Simplified APCA-W3 0.0.98G-4g luminance contrast (absolute Lc)."""
    def _y(c: tuple[int, int, int]) -> float:
        return (
            0.2126729 * (c[0] / 255.0) ** 2.4
            + 0.7151522 * (c[1] / 255.0) ** 2.4
            + 0.0721750 * (c[2] / 255.0) ** 2.4
        )

    yt, yb = _y(fg), _y(bg)
    if yt < 0.022:
        yt += (0.022 - yt) ** 1.414
    if yb < 0.022:
        yb += (0.022 - yb) ** 1.414
    if abs(yb - yt) < 0.0005:
        return 0.0
    if yb > yt:
        sapc = (yb ** 0.56 - yt ** 0.57) * 1.14
        return 0.0 if abs(sapc) < 0.1 else abs((sapc - 0.027) * 100.0)
    sapc = (yb ** 0.65 - yt ** 0.62) * 1.14
    return 0.0 if abs(sapc) < 0.1 else abs((sapc + 0.027) * 100.0)


TIER1_DOM_PROBE_JS = r"""
(() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const docOverflowX = Math.max(0, document.documentElement.scrollWidth - vw);

  const labelOf = (el) => {
    const id = el.id ? '#' + el.id : '';
    const cls = typeof el.className === 'string' && el.className.trim()
      ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '';
    const txt = (el.getAttribute('aria-label') || el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 28);
    return `${el.tagName.toLowerCase()}${id}${cls}${txt ? `("${txt}")` : ''}`;
  };

  const interactives = Array.from(document.querySelectorAll('button, a, input, select, textarea, [role="button"], [role="tab"]'))
    .map(el => ({ el, r: el.getBoundingClientRect(), s: getComputedStyle(el) }))
    .filter(({ r, s }) => r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'
      && parseFloat(s.opacity) > 0.05 && r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw);

  const sub44 = [], sub24 = [];
  for (const { el, r } of interactives) {
    const w = Math.round(r.width), h = Math.round(r.height);
    if (w < 44 || h < 44) sub44.push({ el: labelOf(el), w, h });
    if (w < 24 || h < 24) sub24.push({ el: labelOf(el), w, h });
  }

  const overlaps = [];
  for (let i = 0; i < interactives.length; i++) {
    for (let j = i + 1; j < interactives.length; j++) {
      const a = interactives[i], b = interactives[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const ix = Math.max(0, Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left));
      const iy = Math.max(0, Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top));
      if (ix * iy > 16) {
        overlaps.push({ a: labelOf(a.el), b: labelOf(b.el), area: Math.round(ix * iy) });
      }
    }
  }

  const parseRGB = (c) => {
    const m = c && c.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
    return m ? [+m[1], +m[2], +m[3], m[4] !== undefined ? +m[4] : 1] : null;
  };
  const apcaLc = (fg, bg) => {
    const yOf = ([r, g, b]) => 0.2126729 * Math.pow(r / 255, 2.4) + 0.7151522 * Math.pow(g / 255, 2.4) + 0.0721750 * Math.pow(b / 255, 2.4);
    let yt = yOf(fg), yb = yOf(bg);
    if (yt < 0.022) yt += Math.pow(0.022 - yt, 1.414);
    if (yb < 0.022) yb += Math.pow(0.022 - yb, 1.414);
    if (Math.abs(yb - yt) < 0.0005) return 0;
    const sapc = yb > yt ? (Math.pow(yb, 0.56) - Math.pow(yt, 0.57)) * 1.14 : (Math.pow(yb, 0.65) - Math.pow(yt, 0.62)) * 1.14;
    if (Math.abs(sapc) < 0.1) return 0;
    return Math.abs((sapc > 0 ? sapc - 0.027 : sapc + 0.027) * 100);
  };
  const effectiveBg = (el) => {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const rgb = parseRGB(getComputedStyle(cur).backgroundColor);
      if (rgb && rgb[3] > 0.5) return rgb;
      cur = cur.parentElement;
    }
    return [14, 17, 23, 1];
  };

  const lowApca = [];
  let textChecked = 0;
  for (const el of document.querySelectorAll('h1,h2,h3,p,span,button,a,label,td,th,div')) {
    const directText = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 1);
    if (!directText) continue;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || s.visibility === 'hidden' || s.display === 'none' || r.bottom < 0 || r.top > vh) continue;
    const fg = parseRGB(s.color);
    if (!fg) continue;
    const bg = effectiveBg(el);
    const lc = apcaLc(fg, bg);
    textChecked++;
    const fs = parseFloat(s.fontSize) || 14;
    const minLc = fs >= 18 ? 45 : 60;
    if (lc < minLc) {
      lowApca.push({ el: labelOf(el), fs: Math.round(fs), lc: Math.round(lc) });
    }
  }

  const clipped = [];
  for (const el of document.querySelectorAll('h1,h2,h3,button,a,span,div')) {
    const directText = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 3);
    if (!directText) continue;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || s.visibility === 'hidden' || s.display === 'none' || r.bottom < 0 || r.top > vh) continue;
    if (el.scrollWidth > el.clientWidth + 3 && s.overflowX === 'hidden' && s.textOverflow !== 'ellipsis') {
      clipped.push({ el: labelOf(el), scrollW: el.scrollWidth, clientW: el.clientWidth });
    }
  }

  return {
    viewport: `${vw}x${vh}`,
    docOverflowX,
    interactiveCount: interactives.length,
    sub44Count: sub44.length,
    sub24Count: sub24.length,
    sub44Sample: sub44.slice(0, 6),
    overlapCount: overlaps.length,
    overlaps: overlaps.slice(0, 6),
    textChecked,
    lowApcaCount: lowApca.length,
    lowApcaSample: lowApca.slice(0, 6),
    clippedCount: clipped.length,
    clippedSample: clipped.slice(0, 4),
  };
})()
"""


class Tier1DomPlugin:
    name = "tier1_dom"
    order = 10

    def run(self, sample: ScreenSample, ctx: GateContext) -> TierResult:
        t0 = time.perf_counter()
        m: dict[str, Any] = sample.dom_metrics or {}
        if not m:
            return TierResult(tier=self.name, verdict="SKIP", elapsed_ms=0.0, findings=["No DOM metrics captured"])

        findings: list[str] = []
        hard_fail = False
        warn = False

        if m.get("docOverflowX", 0) > 0:
            hard_fail = True
            findings.append(f"Horizontal document overflow: +{m['docOverflowX']}px")
        if m.get("overlapCount", 0) > 0:
            hard_fail = True
            findings.append(f"{m['overlapCount']} interactive overlap(s): {m.get('overlaps', [])[:2]}")
        if m.get("clippedCount", 0) > 0:
            hard_fail = True
            findings.append(f"{m['clippedCount']} silent clipped text node(s)")
        if m.get("sub24Count", 0) > 0:
            warn = True
            findings.append(f"{m['sub24Count']} interactive target(s) below 24px WCAG 2.2 AA floor")
        if m.get("lowApcaCount", 0) > 5:
            warn = True
            findings.append(f"{m['lowApcaCount']} text node(s) below APCA Lc threshold")

        verdict = "FAIL" if hard_fail else ("ABSTAIN" if warn else "PASS")
        return TierResult(
            tier=self.name,
            verdict=verdict,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            metrics=m,
            findings=findings,
        )
