"""Tier 1: Deterministic DOM, Geometry, Fitts Touch Target, APCA Contrast, and Zero-Emoji Guard (0% flake)."""
from __future__ import annotations

import json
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


_EMOJI_SCANNER_FN_JS = r"""
  const emojiIgnoreSelector = __EMOJI_IGNORE_SELECTOR__;
  const emojiRe = /(?:\u{1F3F4}[\u{E0020}-\u{E007E}]+\u{E007F}|\p{Regional_Indicator}{2}|[#*0-9]\uFE0F?\u20E3|(?:(?:\p{Emoji_Presentation}|(?=\p{Extended_Pictographic})[\u{1F000}-\u{1FFFF}]|\p{Extended_Pictographic}\uFE0F)(?:\uFE0F|\p{Emoji_Modifier})?(?:\u200D(?:\p{Extended_Pictographic}|\p{Emoji_Presentation})(?:\uFE0F|\p{Emoji_Modifier})?)*))/gu;

  const toCodepoints = (s) =>
    Array.from(s).map(ch => 'U+' + ch.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')).join(' ');

  const isIgnored = (el) => {
    if (!emojiIgnoreSelector || !el || el.nodeType !== 1) return false;
    try {
      return Boolean(el.closest(emojiIgnoreSelector));
    } catch (_) {
      return false;
    }
  };

  const isRenderedElement = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || tag === 'TEMPLATE') return false;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      if (cur.hidden) return false;
      const st = getComputedStyle(cur);
      if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
      cur = cur.parentElement;
    }
    const st = getComputedStyle(el);
    if (st.display === 'contents') return true;
    const r = el.getBoundingClientRect();
    return r.width > 0 || r.height > 0;
  };

  const scanUiEmojis = (labelFn) => {
    const emojiHits = [];
    let emojiCount = 0;

    const recordMatches = (text, source, elLabel) => {
      if (!text) return;
      emojiRe.lastIndex = 0;
      let m;
      while ((m = emojiRe.exec(text)) !== null) {
        emojiCount++;
        if (emojiHits.length < 8) {
          emojiHits.push({
            codepoints: toCodepoints(m[0]),
            source,
            el: elLabel,
            text: text.trim().replace(/\s+/g, ' ').slice(0, 48),
          });
        }
      }
    };

    if (document.title) {
      recordMatches(document.title, 'document.title', 'title');
    }

    if (document.body) {
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const txt = node.nodeValue || '';
        if (!txt.trim()) continue;
        const parent = node.parentElement;
        if (!parent || isIgnored(parent) || !isRenderedElement(parent)) continue;
        recordMatches(txt, 'text', labelFn(parent));
      }

      const elements = document.body.querySelectorAll('*');
      for (const el of elements) {
        if (isIgnored(el) || !isRenderedElement(el)) continue;
        const elLbl = labelFn(el);

        for (const pseudo of ['::before', '::after']) {
          const rawContent = getComputedStyle(el, pseudo).content;
          if (rawContent && rawContent !== 'none' && rawContent !== 'normal') {
            const unquoted = rawContent.replace(/^["']|["']$/g, '');
            recordMatches(unquoted, pseudo, elLbl);
          }
        }

        for (const attr of ['placeholder', 'title', 'aria-label']) {
          const val = el.getAttribute(attr);
          if (val) recordMatches(val, `attr:${attr}`, elLbl);
        }

        if (el.tagName === 'INPUT') {
          const tp = (el.getAttribute('type') || '').toLowerCase();
          if ((tp === 'button' || tp === 'submit' || tp === 'reset') && el.value) {
            recordMatches(el.value, 'attr:value', elLbl);
          }
        }
      }
    }

    return { emojiCount, emojiSample: emojiHits };
  };
"""


def build_emoji_probe_js(emoji_ignore_selector: str = "") -> str:
    """Build standalone CDP JS expression that scans rendered DOM/CSS/attrs for emojis."""
    scanner_body = _EMOJI_SCANNER_FN_JS.replace("__EMOJI_IGNORE_SELECTOR__", json.dumps(emoji_ignore_selector or ""))
    return (
        "(() => {\n"
        "  const labelOf = (el) => {\n"
        "    const id = el.id ? '#' + el.id : '';\n"
        "    const cls = typeof el.className === 'string' && el.className.trim()\n"
        "      ? '.' + el.className.trim().split(/\\s+/).slice(0, 2).join('.') : '';\n"
        "    return `${el.tagName.toLowerCase()}${id}${cls}`;\n"
        "  };\n"
        + scanner_body
        + "\n  return scanUiEmojis(labelOf);\n"
        "})()\n"
    )


def build_tier1_dom_probe_js(emoji_ignore_selector: str = "") -> str:
    """Build full Tier 1 DOM probe JS with geometry, Fitts, APCA, and zero-emoji checks."""
    scanner_body = _EMOJI_SCANNER_FN_JS.replace("__EMOJI_IGNORE_SELECTOR__", json.dumps(emoji_ignore_selector or ""))
    return _TIER1_DOM_PROBE_TEMPLATE.replace("__EMOJI_SCANNER_BLOCK__", scanner_body)


_TIER1_DOM_PROBE_TEMPLATE = r"""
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

  const isClippedOverflow = (v) => v === 'hidden' || v === 'auto' || v === 'scroll' || v === 'clip';
  const visibleClipRect = (el, r) => {
    let left = Math.max(0, r.left), top = Math.max(0, r.top);
    let right = Math.min(vw, r.right), bottom = Math.min(vh, r.bottom);
    let cur = el.parentElement;
    while (cur && cur !== document.documentElement) {
      const cs = getComputedStyle(cur);
      if (isClippedOverflow(cs.overflowX) || isClippedOverflow(cs.overflowY)) {
        const cr = cur.getBoundingClientRect();
        if (isClippedOverflow(cs.overflowX)) {
          left = Math.max(left, cr.left);
          right = Math.min(right, cr.right);
        }
        if (isClippedOverflow(cs.overflowY)) {
          top = Math.max(top, cr.top);
          bottom = Math.min(bottom, cr.bottom);
        }
        if (right <= left || bottom <= top) return null;
      }
      cur = cur.parentElement;
    }
    return (right > left && bottom > top) ? { left, top, right, bottom, width: right - left, height: bottom - top } : null;
  };

  const interactives = Array.from(document.querySelectorAll('button, a, input, select, textarea, [role="button"], [role="tab"]'))
    .map(el => {
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      const vr = (r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && parseFloat(s.opacity) > 0.05)
        ? visibleClipRect(el, r)
        : null;
      return { el, r, vr, s };
    })
    .filter(({ vr }) => vr && vr.width > 1 && vr.height > 1);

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
      const ix = Math.max(0, Math.min(a.vr.right, b.vr.right) - Math.max(a.vr.left, b.vr.left));
      const iy = Math.max(0, Math.min(a.vr.bottom, b.vr.bottom) - Math.max(a.vr.top, b.vr.top));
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

__EMOJI_SCANNER_BLOCK__
  const emojiRes = scanUiEmojis(labelOf);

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
    emojiCount: emojiRes.emojiCount,
    emojiSample: emojiRes.emojiSample,
  };
})()
"""

TIER1_DOM_PROBE_JS = build_tier1_dom_probe_js()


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
        if m.get("consoleErrorCount", 0) > ctx.config.max_console_errors:
            hard_fail = True
            err_preview = [
                f"{item.get('source', 'console')}:{str(item.get('text', ''))[:80]}"
                for item in (m.get("consoleErrors") or [])[:3]
                if isinstance(item, dict)
            ]
            detail = f": {' | '.join(err_preview)}" if err_preview else ""
            findings.append(f"{m['consoleErrorCount']} console/page error(s){detail}")
        if not ctx.config.allow_emojis and m.get("emojiCount", 0) > 0:
            hard_fail = True
            sample_preview = [
                f"{item.get('codepoints', '?')}@{item.get('source', '?')}({item.get('el', '?')})"
                for item in (m.get("emojiSample") or [])[:4]
                if isinstance(item, dict)
            ]
            detail = f": {', '.join(sample_preview)}" if sample_preview else ""
            findings.append(
                f"{m['emojiCount']} emoji(s) rendered in user-facing UI{detail} "
                "(use monochrome inline SVG icons or plain typography)"
            )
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
