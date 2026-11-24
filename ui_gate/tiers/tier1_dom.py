"""Tier 1: Deterministic DOM, Geometry, Fitts Touch Target, APCA Contrast, and Zero-Emoji Guard (0% flake)."""
from __future__ import annotations

import json
import time
from typing import Any

from ..core import GateContext, ScreenSample, TierResult
from .tier1_guardrails import RULE_SLOP, evaluate_perf_budgets, evaluate_slop_metrics
from .tier1_runtime import evaluate_runtime_invariants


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


def build_tier1_dom_probe_js(
    emoji_ignore_selector: str = "",
    *,
    min_apca_body_lc: int = 60,
    min_apca_large_lc: int = 45,
    min_modal_apca_body_lc: int = 45,
    min_modal_apca_large_lc: int = 35,
    min_modal_opacity: float = 0.90,
    min_modal_bg_alpha: float = 0.88,
    min_modal_backdrop_alpha: float = 0.35,
    vertical_clip_tolerance_px: int = 1,
    horizontal_clip_tolerance_px: int = 2,
    max_overlap_area_px: int = 16,
    viewport_width: int = 0,
    viewport_height: int = 0,
) -> str:
    """Build full Tier 1 DOM probe JS with geometry, clipping, flex-shrink, modal opacity, APCA, and zero-emoji checks."""
    scanner_body = _EMOJI_SCANNER_FN_JS.replace("__EMOJI_IGNORE_SELECTOR__", json.dumps(emoji_ignore_selector or ""))
    probe_cfg = json.dumps({
        "minApcaBodyLc": int(min_apca_body_lc),
        "minApcaLargeLc": int(min_apca_large_lc),
        "minModalApcaBodyLc": int(min_modal_apca_body_lc),
        "minModalApcaLargeLc": int(min_modal_apca_large_lc),
        "minModalOpacity": float(min_modal_opacity),
        "minModalBgAlpha": float(min_modal_bg_alpha),
        "minModalBackdropAlpha": float(min_modal_backdrop_alpha),
        "verticalClipTolerancePx": int(vertical_clip_tolerance_px),
        "horizontalClipTolerancePx": int(horizontal_clip_tolerance_px),
        "maxOverlapAreaPx": int(max_overlap_area_px),
        "viewportWidth": int(viewport_width),
        "viewportHeight": int(viewport_height),
    })
    return (
        _TIER1_DOM_PROBE_TEMPLATE
        .replace("__TIER1_PROBE_CONFIG__", probe_cfg)
        .replace("__EMOJI_SCANNER_BLOCK__", scanner_body)
    )


_TIER1_DOM_PROBE_TEMPLATE = r"""
(() => {
  const CFG = __TIER1_PROBE_CONFIG__;
  const vpMetaContent = (document.querySelector('meta[name="viewport" i]')?.getAttribute('content') || '').toLowerCase();
  const hasDeviceWidthMeta = vpMetaContent.includes('width=device-width');
  const rawVw = window.innerWidth;
  const rawVh = window.innerHeight;
  const vw = (CFG.viewportWidth > 0 && hasDeviceWidthMeta) ? Math.min(rawVw, CFG.viewportWidth) : rawVw;
  const vh = (CFG.viewportHeight > 0 && hasDeviceWidthMeta) ? Math.min(rawVh, CFG.viewportHeight) : rawVh;
  const docOverflowX = Math.max(0, document.documentElement.scrollWidth - vw, rawVw - vw);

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

  const isVisuallyHidden = (el, s, r) => {
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && depth < 6) {
      const cls = typeof cur.className === 'string' ? cur.className : '';
      if (/\b(sr-only|visually-hidden|screen-reader-text|screen-reader-only)\b/i.test(cls)) return true;
      const cs = cur === el ? s : getComputedStyle(cur);
      const cr = cur === el ? r : cur.getBoundingClientRect();
      if (cs.clip === 'rect(0px, 0px, 0px, 0px)' || cs.clip === 'rect(0, 0, 0, 0)') return true;
      if ((cs.clipPath || '').includes('inset(50%')) return true;
      if (cr.width <= 1 && cr.height <= 1 && (cs.overflow === 'hidden' || cs.overflowX === 'hidden' || cs.overflowY === 'hidden')) return true;
      cur = cur.parentElement;
      depth++;
    }
    return false;
  };

  const isIntentionalEllipsisOrClamp = (el, s) => {
    const fs = parseFloat(s.fontSize) || 14;
    if (s.textOverflow === 'ellipsis' && (s.whiteSpace === 'nowrap' || s.whiteSpace === 'pre')) {
      const overhang = el.scrollHeight - el.clientHeight;
      if (el.clientHeight >= Math.floor(fs * 1.05) && overhang <= Math.max(4, Math.ceil(fs * 0.35))) {
        return true;
      }
    }
    const clampRaw = (
      (typeof s.getPropertyValue === 'function' ? (s.getPropertyValue('-webkit-line-clamp') || s.getPropertyValue('line-clamp')) : '') ||
      s.webkitLineClamp ||
      s.lineClamp ||
      ''
    ).trim();
    const clampVal = parseInt(clampRaw, 10);
    if (clampVal > 0 && el.clientHeight >= Math.floor(fs * 1.05)) {
      return true;
    }
    return false;
  };

  const interactives = Array.from(document.querySelectorAll('button, a, input, select, textarea, [role="button"], [role="tab"]'))
    .map(el => {
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      const vr = (r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && parseFloat(s.opacity) > 0.05 && !isVisuallyHidden(el, s, r))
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

  const activeDialogLayers = Array.from(
    document.querySelectorAll('[role="dialog"], dialog[open], .modal, .drawer, [aria-modal="true"]')
  ).filter((el) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 20 && r.height > 20 && s.display !== 'none' && s.visibility !== 'hidden' && parseFloat(s.opacity) > 0.01;
  });
  const dialogLayerOf = (el) => {
    let best = null;
    for (const dlg of activeDialogLayers) {
      if (dlg === el || dlg.contains(el)) {
        if (!best || best.contains(dlg)) best = dlg;
      }
    }
    return best;
  };

  // Hit-test-aware occlusion guard: two interactive elements only count as a
  // real overlap when BOTH are exposed/unoccluded at their own centers. Elements
  // hidden behind an opaque drawer/modal/backdrop scrim are transparent to the
  // pair check because elementFromPoint at their center resolves to the
  // overlay/scrim instead of the element itself. Layer is determined by the
  // nearest positioned/fixed/sticky ancestor carrying a z-index (e.g. a drawer
  // panel or floating popover); a center hit by the partner element is only
  // accepted as "exposed" when both elements share the same top-most layer
  // (same surface — e.g. a pull-tab overlapping an unoccluded button beneath
  // it). A center hit by a partner living in a different layer (drawer vs
  // page) does NOT count as exposure: the partner covers the underlying control
  // but the control is visually hidden behind the overlay.
  const layerRootOf = (el) => {
    let cur = el.parentElement;
    while (cur && cur !== document.body && cur !== document.documentElement) {
      const cs = getComputedStyle(cur);
      if ((cs.position === 'fixed' || cs.position === 'absolute' || cs.position === 'sticky') && cs.zIndex !== 'auto') {
        return cur;
      }
      cur = cur.parentElement;
    }
    return null;
  };
  const hitAtCenter = (vr) => {
    const cx = vr.left + vr.width / 2;
    const cy = vr.top + vr.height / 2;
    let hit = null;
    try { hit = document.elementFromPoint(cx, cy); } catch (_) { hit = null; }
    return hit;
  };
  const exposedAt = (it, other, sameLayer) => {
    const hit = hitAtCenter(it.vr);
    if (!hit) return false;
    if (hit === it.el || it.el.contains(hit)) return true;
    if (sameLayer && (hit === other.el || other.el.contains(hit))) return true;
    return false;
  };

  const overlaps = [];
  for (let i = 0; i < interactives.length; i++) {
    for (let j = i + 1; j < interactives.length; j++) {
      const a = interactives[i], b = interactives[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      if (dialogLayerOf(a.el) !== dialogLayerOf(b.el)) continue;
      const ix = Math.max(0, Math.min(a.vr.right, b.vr.right) - Math.max(a.vr.left, b.vr.left));
      const iy = Math.max(0, Math.min(a.vr.bottom, b.vr.bottom) - Math.max(a.vr.top, b.vr.top));
      if (ix * iy > CFG.maxOverlapAreaPx) {
        const sameLayer = layerRootOf(a.el) === layerRootOf(b.el);
        if (!exposedAt(a, b, sameLayer) || !exposedAt(b, a, sameLayer)) continue;
        overlaps.push({ a: labelOf(a.el), b: labelOf(b.el), area: Math.round(ix * iy) });
      }
    }
  }

  const parseRGB = (c) => {
    if (!c || c === 'transparent') return [0, 0, 0, 0];
    const m = c.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (!m) return null;
    let alpha = 1;
    if (m[4] !== undefined) {
      alpha = m[4].endsWith('%') ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
    }
    return [Math.round(+m[1]), Math.round(+m[2]), Math.round(+m[3]), Number.isNaN(alpha) ? 1 : alpha];
  };
  const compositeOver = (fg, bg) => {
    const a = Math.max(0, Math.min(1, fg[3]));
    return [
      Math.round(fg[0] * a + bg[0] * (1 - a)),
      Math.round(fg[1] * a + bg[1] * (1 - a)),
      Math.round(fg[2] * a + bg[2] * (1 - a)),
      1,
    ];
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
  const effectiveCssOpacity = (el) => {
    let op = 1;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const v = parseFloat(getComputedStyle(cur).opacity);
      if (!Number.isNaN(v)) op *= v;
      cur = cur.parentElement;
    }
    return op;
  };
  const effectiveBg = (el) => {
    const layers = [];
    let cur = el;
    let base = [14, 17, 23, 1];
    while (cur && cur.nodeType === 1) {
      const rgb = parseRGB(getComputedStyle(cur).backgroundColor);
      if (rgb && rgb[3] > 0.01) {
        if (rgb[3] >= 0.99) {
          base = [rgb[0], rgb[1], rgb[2], 1];
          break;
        }
        layers.push(rgb);
      }
      cur = cur.parentElement;
    }
    let out = base;
    for (let i = layers.length - 1; i >= 0; i--) {
      out = compositeOver(layers[i], out);
    }
    return out;
  };

  const lowApca = [];
  let textChecked = 0;
  for (const el of document.querySelectorAll('h1,h2,h3,p,span,button,a,label,td,th,div')) {
    const directText = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 1);
    if (!directText) continue;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || s.visibility === 'hidden' || s.display === 'none' || r.bottom < 0 || r.top > vh) continue;
    if (isVisuallyHidden(el, s, r)) continue;
    const fgRaw = parseRGB(s.color);
    if (!fgRaw) continue;
    const bg = effectiveBg(el);
    const fg = compositeOver([fgRaw[0], fgRaw[1], fgRaw[2], fgRaw[3] * effectiveCssOpacity(el)], bg);
    const lc = apcaLc(fg, bg);
    textChecked++;
    const fs = parseFloat(s.fontSize) || 14;
    const minLc = fs >= 18 ? CFG.minApcaLargeLc : CFG.minApcaBodyLc;
    if (lc < minLc) {
      lowApca.push({ el: labelOf(el), fs: Math.round(fs), lc: Math.round(lc) });
    }
  }

  const hTol = CFG.horizontalClipTolerancePx;
  const clipped = [];
  for (const el of document.querySelectorAll('h1,h2,h3,h4,h5,h6,p,button,a,span,div,label,li,td,th,[role="button"],[role="tab"]')) {
    const directText = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 1);
    if (!directText) continue;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || s.visibility === 'hidden' || s.display === 'none' || parseFloat(s.opacity) <= 0.01 || r.bottom < 0 || r.top > vh) continue;
    if (isVisuallyHidden(el, s, r) || !visibleClipRect(el, r)) continue;
    if (el.scrollWidth > el.clientWidth + hTol && (s.overflowX === 'hidden' || s.overflowX === 'clip') && s.textOverflow !== 'ellipsis') {
      clipped.push({
        el: labelOf(el),
        scrollW: Math.round(el.scrollWidth),
        clientW: Math.round(el.clientWidth),
        deltaW: Math.round(el.scrollWidth - el.clientWidth),
        overflowX: s.overflowX,
      });
    }
  }

  // Deterministic vertical/horizontal text/box clipping, flex-shrink collapse, and horizontal overflow offender detection
  const vTol = CFG.verticalClipTolerancePx;
  const SKIP_TAGS = new Set([
    'SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG', 'PATH', 'G', 'CIRCLE', 'RECT',
    'LINE', 'POLYGON', 'POLYLINE', 'DEFS', 'USE', 'IMG', 'VIDEO', 'AUDIO', 'CANVAS',
    'IFRAME', 'BR', 'HR', 'INPUT', 'SELECT', 'TEXTAREA', 'OPTION', 'OPTGROUP',
    'SOURCE', 'TRACK', 'LINK', 'META',
  ]);
  const INTERACTIVE_TAGS = new Set(['BUTTON', 'A', 'SUMMARY']);
  const isInteractiveEl = (el) => {
    if (INTERACTIVE_TAGS.has(el.tagName)) return true;
    const role = (el.getAttribute('role') || '').toLowerCase();
    return role === 'button' || role === 'tab' || role === 'menuitem';
  };
  const hasHorizontalClippingAncestor = (el) => {
    let cur = el.parentElement;
    while (cur && cur !== document.documentElement) {
      const ox = getComputedStyle(cur).overflowX;
      if (ox === 'hidden' || ox === 'clip' || ox === 'auto' || ox === 'scroll' || ox === 'overlay') {
        return true;
      }
      cur = cur.parentElement;
    }
    return false;
  };
  const verticalClipped = [];
  const flexShrinkCollapsed = [];
  const overflowCandidates = [];
  if (document.body) {
    for (const el of document.body.querySelectorAll('*')) {
      if (SKIP_TAGS.has(el.tagName)) continue;
      if (el.closest('svg')) continue;
      const r = el.getBoundingClientRect();
      if (r.width <= 1 || r.height <= 1) continue;
      const s = getComputedStyle(el);
      if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) <= 0.01) continue;
      if (isVisuallyHidden(el, s, r)) continue;

      if (docOverflowX > 0 && (r.right > vw + 1 || r.left < -1) && !hasHorizontalClippingAncestor(el)) {
        const overflowPx = Math.round(Math.max(r.right - vw, -r.left));
        if (overflowPx > 1) {
          overflowCandidates.push({
            node: el,
            el: labelOf(el),
            right: Math.round(r.right),
            left: Math.round(r.left),
            overflowPx,
            width: Math.round(r.width),
            vw,
          });
        }
      }

      if (r.bottom <= 0 || r.top >= vh || r.right <= 0 || r.left >= vw) continue;
      if (!visibleClipRect(el, r)) continue;
      const visTxt = (el.innerText || '').trim();
      if (!visTxt) continue;
      if (el.getAttribute('aria-hidden') === 'true' && visTxt.length <= 3) continue;

      const ch = el.clientHeight;
      const sh = el.scrollHeight;
      const oy = s.overflowY;
      const parent = el.parentElement;
      const ps = parent ? getComputedStyle(parent) : null;
      const inFlex = Boolean(ps && (ps.display === 'flex' || ps.display === 'inline-flex'));
      const flexShrinkVal = parseFloat(s.flexShrink);

      if (ch > 0 && sh > ch + vTol && oy !== 'auto' && oy !== 'scroll' && oy !== 'overlay' && !isIntentionalEllipsisOrClamp(el, s)) {
        const isHiddenVertical = oy === 'hidden' || oy === 'clip';
        if (isHiddenVertical) {
          verticalClipped.push({
            el: labelOf(el),
            scrollH: Math.round(sh),
            clientH: Math.round(ch),
            deltaH: Math.round(sh - ch),
            overflowY: oy,
          });
        }

        const shrinkableY = inFlex && (flexShrinkVal > 0 || s.minHeight === '0px');
        if (shrinkableY) {
          let causedByFloatingChild = false;
          if (!isHiddenVertical) {
            for (const child of el.children) {
              const cs = getComputedStyle(child);
              if (cs.position !== 'absolute' && cs.position !== 'fixed') continue;
              if (cs.display === 'none' || cs.visibility === 'hidden') continue;
              const cr = child.getBoundingClientRect();
              if (cr.width > 0 && cr.height > 0 && cr.bottom > r.bottom + vTol) {
                causedByFloatingChild = true;
                break;
              }
            }
          }
          if (!causedByFloatingChild) {
            flexShrinkCollapsed.push({
              el: labelOf(el),
              axis: 'y',
              scrollH: Math.round(sh),
              clientH: Math.round(ch),
              deltaH: Math.round(sh - ch),
              flexShrink: Number.isNaN(flexShrinkVal) ? 0 : flexShrinkVal,
              minHeight: s.minHeight,
              parentDir: ps.flexDirection,
              overflowY: oy,
            });
          }
        }
      }

      // Horizontal flex-shrink collapse on flex-row direct-text / interactive elements (without intentional ellipsis)
      const cw = el.clientWidth;
      const sw = el.scrollWidth;
      const ox = s.overflowX;
      const isRowFlex = inFlex && (ps.flexDirection === 'row' || ps.flexDirection === 'row-reverse');
      const shrinkableX = isRowFlex && (flexShrinkVal > 0 || s.minWidth === '0px');
      if (
        shrinkableX &&
        cw > 0 &&
        sw > cw + hTol &&
        ox !== 'auto' &&
        ox !== 'scroll' &&
        ox !== 'overlay' &&
        s.textOverflow !== 'ellipsis'
      ) {
        const hasDirectText = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 1);
        if (hasDirectText || isInteractiveEl(el)) {
          flexShrinkCollapsed.push({
            el: labelOf(el),
            axis: 'x',
            scrollW: Math.round(sw),
            clientW: Math.round(cw),
            deltaW: Math.round(sw - cw),
            flexShrink: Number.isNaN(flexShrinkVal) ? 0 : flexShrinkVal,
            minWidth: s.minWidth,
            parentDir: ps.flexDirection,
            overflowX: ox,
          });
        }
      }
    }
  }

  // Prefer leaf/innermost horizontal overflow offenders so container wrappers don't mask the real element
  const overflowOffenders = overflowCandidates
    .filter((cand) => !overflowCandidates.some((other) => other.node !== cand.node && cand.node.contains(other.node) && other.overflowPx >= cand.overflowPx - 2))
    .sort((a, b) => b.overflowPx - a.overflowPx)
    .map(({ node, ...rest }) => rest);

  // Deterministic modal/drawer surface opacity, obscuring backdrop, and modal APCA contrast checks
  const dialogSelector = '[role="dialog"], dialog[open], .modal, .drawer, [aria-modal="true"]';
  const dialogCandidates = Array.from(document.querySelectorAll(dialogSelector)).filter((el) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return (
      r.width > 20 &&
      r.height > 20 &&
      s.display !== 'none' &&
      s.visibility !== 'hidden' &&
      parseFloat(s.opacity) > 0.01 &&
      r.bottom > 0 &&
      r.top < vh &&
      r.right > 0 &&
      r.left < vw
    );
  });

  const candidateSet = new Set(dialogCandidates);
  const modalEntries = [];
  const consumedWrappers = new Set();

  for (const el of dialogCandidates) {
    // If this candidate is a wrapper around another matched dialog/drawer candidate, pair them later from the inner element.
    const hasInnerCandidate = dialogCandidates.some((other) => other !== el && el.contains(other));
    if (hasInnerCandidate) {
      consumedWrappers.add(el);
      continue;
    }
    let wrapper = null;
    let cur = el.parentElement;
    while (cur && cur !== document.body) {
      if (candidateSet.has(cur)) {
        wrapper = cur;
        break;
      }
      cur = cur.parentElement;
    }

    let surface = el;
    if (!wrapper) {
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      const coversViewport = s.position === 'fixed' && r.width >= vw * 0.9 && r.height >= vh * 0.9;
      if (coversViewport) {
        const visKids = Array.from(el.children).filter((kid) => {
          if (SKIP_TAGS.has(kid.tagName)) return false;
          const kr = kid.getBoundingClientRect();
          const ks = getComputedStyle(kid);
          return kr.width > 20 && kr.height > 20 && ks.display !== 'none' && ks.visibility !== 'hidden';
        });
        if (visKids.length === 1) {
          wrapper = el;
          surface = visKids[0];
        }
      }
    }
    modalEntries.push({ root: wrapper || el, wrapper, surface });
  }

  const hasObscuringStyle = (st) => {
    if (!st) return false;
    const bg = parseRGB(st.backgroundColor);
    const alpha = bg ? bg[3] : 0;
    const bf = (st.backdropFilter || st.webkitBackdropFilter || '').trim();
    const hasBlur = /blur\(\s*[1-9]\d*(?:\.\d+)?px\s*\)/i.test(bf);
    return alpha >= CFG.minModalBackdropAlpha || (hasBlur && alpha >= 0.20);
  };

  const findObscuringBackdrop = (entry) => {
    const { root, wrapper, surface } = entry;
    if (wrapper) {
      const wr = wrapper.getBoundingClientRect();
      if (wr.width >= vw * 0.85 && wr.height >= vh * 0.85 && hasObscuringStyle(getComputedStyle(wrapper))) {
        return true;
      }
    }
    // Check native <dialog open>::backdrop
    if (surface.tagName === 'DIALOG' || root.tagName === 'DIALOG') {
      const dlg = surface.tagName === 'DIALOG' ? surface : root;
      try {
        const bdStyle = getComputedStyle(dlg, '::backdrop');
        if (hasObscuringStyle(bdStyle)) return true;
      } catch (_) {}
    }
    // Check fixed fullscreen ancestors
    let anc = surface.parentElement;
    while (anc && anc !== document.body && anc !== document.documentElement) {
      const ar = anc.getBoundingClientRect();
      const as = getComputedStyle(anc);
      if (as.position === 'fixed' && ar.width >= vw * 0.85 && ar.height >= vh * 0.85 && hasObscuringStyle(as)) {
        return true;
      }
      anc = anc.parentElement;
    }
    // Check fixed fullscreen sibling/overlay backdrops anywhere in body
    if (document.body) {
      for (const cand of document.body.querySelectorAll('.modal-backdrop, .backdrop, .drawer-backdrop, .overlay, [data-backdrop], [class*="backdrop"], [class*="overlay"]')) {
        if (cand === surface || surface.contains(cand)) continue;
        const cr = cand.getBoundingClientRect();
        const cs = getComputedStyle(cand);
        if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) <= 0.01) continue;
        if (cs.position === 'fixed' && cr.width >= vw * 0.85 && cr.height >= vh * 0.85 && hasObscuringStyle(cs)) {
          return true;
        }
      }
    }
    return false;
  };

  const modalIssues = [];
  const modalLowApca = [];
  const modalChecked = [];

  for (const entry of modalEntries) {
    const { root, wrapper, surface } = entry;
    const sr = surface.getBoundingClientRect();
    const ss = getComputedStyle(surface);
    const effOpacity = effectiveCssOpacity(surface);
    const surfRgb = parseRGB(ss.backgroundColor);
    let surfBgAlpha = surfRgb ? surfRgb[3] : 0;

    // Support opaque CSS gradient/image surfaces where backgroundColor stays transparent
    if (surfBgAlpha === 0 && ss.backgroundImage && ss.backgroundImage !== 'none') {
      const hasOpaqueStop = /rgb\(\s*\d+/.test(ss.backgroundImage) || /url\(/.test(ss.backgroundImage);
      if (hasOpaqueStop) surfBgAlpha = 1;
    }
    // Fullscreen modal shell delegating its solid fill to its fullscreen wrapper backdrop
    if (wrapper && surfBgAlpha < 0.05) {
      const wr = wrapper.getBoundingClientRect();
      if (sr.width >= wr.width * 0.9 && sr.height >= wr.height * 0.9) {
        const wrRgb = parseRGB(getComputedStyle(wrapper).backgroundColor);
        if (wrRgb) surfBgAlpha = Math.max(surfBgAlpha, wrRgb[3]);
      }
    }

    const rootCls = typeof root.className === 'string' ? root.className : '';
    const surfCls = typeof surface.className === 'string' ? surface.className : '';
    const isModal = (
      root.getAttribute('aria-modal') === 'true' ||
      surface.getAttribute('aria-modal') === 'true' ||
      root.tagName === 'DIALOG' ||
      surface.tagName === 'DIALOG' ||
      /\b(modal|drawer)\b/i.test(rootCls + ' ' + surfCls)
    );
    const coversViewportSolid = sr.width >= vw * 0.92 && sr.height >= vh * 0.92 && surfBgAlpha >= CFG.minModalBgAlpha && effOpacity >= CFG.minModalOpacity;
    const hasBackdrop = !isModal || coversViewportSolid || findObscuringBackdrop(entry);

    const reasons = [];
    if (effOpacity < CFG.minModalOpacity) {
      reasons.push(`opacity=${effOpacity.toFixed(2)}<${CFG.minModalOpacity}`);
    }
    if (surfBgAlpha < CFG.minModalBgAlpha) {
      reasons.push(`bgAlpha=${surfBgAlpha.toFixed(2)}<${CFG.minModalBgAlpha}`);
    }
    if (!hasBackdrop) {
      reasons.push('missing_obscuring_backdrop');
    }

    const modalInfo = {
      el: labelOf(surface),
      opacity: Number(effOpacity.toFixed(2)),
      bgAlpha: Number(surfBgAlpha.toFixed(2)),
      hasBackdrop,
      isModal,
    };
    modalChecked.push(modalInfo);
    if (reasons.length > 0) {
      modalIssues.push({ ...modalInfo, reasons });
    }

    // Check APCA contrast on visible text nodes inside active modal/drawer surface
    for (const el of surface.querySelectorAll('h1,h2,h3,h4,p,span,button,a,label,td,th,div,li,kbd')) {
      const directText = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 1);
      if (!directText) continue;
      if (el.getAttribute('aria-hidden') === 'true' || el.disabled || el.getAttribute('aria-disabled') === 'true') continue;
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      if (r.width === 0 || r.height === 0 || s.visibility === 'hidden' || s.display === 'none' || r.bottom < 0 || r.top > vh) continue;
      if (isVisuallyHidden(el, s, r) || !visibleClipRect(el, r)) continue;
      const fgRaw = parseRGB(s.color);
      if (!fgRaw) continue;
      const bg = effectiveBg(el);
      const fg = compositeOver([fgRaw[0], fgRaw[1], fgRaw[2], fgRaw[3] * effectiveCssOpacity(el)], bg);
      const lc = apcaLc(fg, bg);
      const fs = parseFloat(s.fontSize) || 14;
      const minLc = fs >= 18 ? CFG.minModalApcaLargeLc : CFG.minModalApcaBodyLc;
      if (lc < minLc) {
        modalLowApca.push({ modal: labelOf(surface), el: labelOf(el), fs: Math.round(fs), lc: Math.round(lc), minLc });
      }
    }
  }

__EMOJI_SCANNER_BLOCK__
  const emojiRes = scanUiEmojis(labelOf);

  return {
    viewport: `${vw}x${vh}`,
    docOverflowX,
    overflowCount: overflowOffenders.length,
    overflowSample: overflowOffenders.slice(0, 6),
    interactiveCount: interactives.length,
    sub44Count: sub44.length,
    sub24Count: sub24.length,
    sub44Sample: sub44.slice(0, 6),
    sub24Sample: sub24.slice(0, 6),
    overlapCount: overlaps.length,
    overlaps: overlaps.slice(0, 6),
    textChecked,
    lowApcaCount: lowApca.length,
    lowApcaSample: lowApca.slice(0, 6),
    clippedCount: clipped.length,
    clippedSample: clipped.slice(0, 6),
    verticalClippedCount: verticalClipped.length,
    verticalClippedSample: verticalClipped.slice(0, 6),
    flexShrinkCount: flexShrinkCollapsed.length,
    flexShrinkSample: flexShrinkCollapsed.slice(0, 6),
    modalCount: modalChecked.length,
    modalIssueCount: modalIssues.length,
    modalIssueSample: modalIssues.slice(0, 6),
    modalLowApcaCount: modalLowApca.length,
    modalLowApcaSample: modalLowApca.slice(0, 6),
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

        if m.get("stateActionError"):
            hard_fail = True
            findings.append(f"Interactive state action failed: {m['stateActionError']}")
        if m.get("docOverflowX", 0) > 0:
            hard_fail = True
            ovf_preview = [
                f"{item.get('el', '?')}(+{item.get('overflowPx', '?')}px,right={item.get('right', '?')}>{item.get('vw', '?')}px)"
                for item in (m.get("overflowSample") or [])[:3]
                if isinstance(item, dict)
            ]
            ovf_detail = f": {', '.join(ovf_preview)}" if ovf_preview else ""
            findings.append(f"Horizontal document overflow: +{m['docOverflowX']}px{ovf_detail}")
        if m.get("overlapCount", 0) > 0:
            hard_fail = True
            findings.append(f"{m['overlapCount']} interactive overlap(s): {m.get('overlaps', [])[:2]}")
        if m.get("clippedCount", 0) > 0:
            hard_fail = True
            clip_preview = [
                f"{item.get('el', '?')}({item.get('scrollW', '?')}>{item.get('clientW', '?')}px)"
                for item in (m.get("clippedSample") or [])[:3]
                if isinstance(item, dict)
            ]
            clip_detail = f": {', '.join(clip_preview)}" if clip_preview else ""
            findings.append(f"{m['clippedCount']} silent clipped text node(s){clip_detail}")
        if m.get("verticalClippedCount", 0) > 0:
            hard_fail = True
            preview = [
                f"{item.get('el', '?')}({item.get('scrollH', '?')}>{item.get('clientH', '?')}px,{item.get('overflowY', '?')})"
                for item in (m.get("verticalClippedSample") or [])[:3]
                if isinstance(item, dict)
            ]
            detail = f": {', '.join(preview)}" if preview else ""
            findings.append(f"{m['verticalClippedCount']} vertically clipped element(s){detail}")
        if m.get("flexShrinkCount", 0) > 0:
            hard_fail = True
            preview = []
            for item in (m.get("flexShrinkSample") or [])[:3]:
                if not isinstance(item, dict):
                    continue
                if item.get("axis") == "x" or ("scrollW" in item and "scrollH" not in item):
                    preview.append(
                        f"{item.get('el', '?')}({item.get('scrollW', '?')}>{item.get('clientW', '?')}px,axis=x,shrink={item.get('flexShrink', '?')})"
                    )
                else:
                    preview.append(
                        f"{item.get('el', '?')}({item.get('scrollH', '?')}>{item.get('clientH', '?')}px,shrink={item.get('flexShrink', '?')})"
                    )
            detail = f": {', '.join(preview)}" if preview else ""
            findings.append(f"{m['flexShrinkCount']} flex-shrink collapsed element(s){detail}")
        if m.get("modalIssueCount", 0) > 0:
            hard_fail = True
            preview = [
                f"{item.get('el', '?')}[{','.join(item.get('reasons') or [])}]"
                for item in (m.get("modalIssueSample") or [])[:3]
                if isinstance(item, dict)
            ]
            detail = f": {', '.join(preview)}" if preview else ""
            findings.append(f"{m['modalIssueCount']} modal/drawer surface/backdrop bleed-through issue(s){detail}")
        if m.get("modalLowApcaCount", 0) > 0:
            hard_fail = True
            preview = [
                f"{item.get('el', '?')}(Lc={item.get('lc', '?')}<{item.get('minLc', '?')})"
                for item in (m.get("modalLowApcaSample") or [])[:3]
                if isinstance(item, dict)
            ]
            detail = f": {', '.join(preview)}" if preview else ""
            findings.append(f"{m['modalLowApcaCount']} low-APCA text node(s) inside active modal/drawer{detail}")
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
            s24_preview = [
                f"{item.get('el', '?')}({item.get('w', '?')}x{item.get('h', '?')}px)"
                for item in (m.get("sub24Sample") or [])[:3]
                if isinstance(item, dict)
            ]
            s24_detail = f": {', '.join(s24_preview)}" if s24_preview else ""
            findings.append(f"{m['sub24Count']} interactive target(s) below 24px WCAG 2.2 AA floor{s24_detail}")
        if m.get("lowApcaCount", 0) > 5:
            warn = True
            findings.append(f"{m['lowApcaCount']} text node(s) below APCA Lc threshold")

        perf_fail, perf_findings, perf_rules = evaluate_perf_budgets(
            m,
            max_cls=ctx.config.max_cls,
            max_cls_delta=ctx.config.max_cls_delta,
            max_load_ms=ctx.config.max_load_ms,
            max_fcp_ms=ctx.config.max_fcp_ms,
            max_action_ms=ctx.config.max_action_ms,
        )
        if perf_fail:
            hard_fail = True
        if perf_findings:
            findings.extend(perf_findings)

        slop_fail, slop_findings, slop_verdict = evaluate_slop_metrics(
            m,
            enabled=ctx.config.slop_check,
            max_slop_flags=ctx.config.max_slop_flags,
        )
        if slop_fail:
            hard_fail = True
        if slop_findings:
            findings.extend(slop_findings)

        guardrail_rules = {**perf_rules, RULE_SLOP: slop_verdict}
        if any(v != "SKIP" for v in guardrail_rules.values()):
            m = {**m, "guardrailRules": guardrail_rules}

        rt_fail, rt_findings, rt_rules = evaluate_runtime_invariants(
            m,
            max_dom_churn=ctx.config.max_dom_churn,
            scroll_tolerance_px=ctx.config.scroll_tolerance_px,
        )
        if rt_fail:
            hard_fail = True
        if rt_findings:
            findings.extend(rt_findings)
        if any(v != "SKIP" for v in rt_rules.values()):
            m = {**m, "runtimeRules": rt_rules}

        verdict = "FAIL" if hard_fail else ("ABSTAIN" if warn else "PASS")
        return TierResult(
            tier=self.name,
            verdict=verdict,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            metrics=m,
            findings=findings,
        )
