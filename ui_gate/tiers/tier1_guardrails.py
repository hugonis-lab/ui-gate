"""Tier 1 deterministic merge guardrails: CDP latency, CLS, 5-state coverage, and generic-AI-slop checks.

Zero LLM calls, zero flake. Exposes four canonical Tier-1 rule IDs:
  - UI-T1-LATENCY: Navigation load, FCP, and interactive state action latency budgets.
  - UI-T1-CLS: Cumulative Layout Shift total and per-state transition delta budgets.
  - UI-T1-FIVE-STATE: 5-state resilience coverage (empty, loading, streaming, error, dense)
    or custom required-state sweep completeness across every audited viewport.
  - UI-T1-SLOP: Deterministic DOM/CSS/copy generic-AI-slop detector (AI marketing clichés,
    placeholder/JSON chrome leaks, gradient-clip text, neon glow shadows, glassmorphism soup,
    nested bordered boxitis, decorative pill walls, layout-thrashing animations, and typography chaos).
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

RULE_LATENCY = "UI-T1-LATENCY"
RULE_CLS = "UI-T1-CLS"
RULE_FIVE_STATE = "UI-T1-FIVE-STATE"
RULE_SLOP = "UI-T1-SLOP"

ALL_MERGE_GUARDRAIL_RULES: tuple[str, ...] = (
    RULE_LATENCY,
    RULE_CLS,
    RULE_FIVE_STATE,
    RULE_SLOP,
)

CANONICAL_FIVE_STATES: tuple[str, ...] = (
    "empty",
    "loading",
    "streaming",
    "error",
    "dense",
)

_UI_STATE_ALIASES: dict[str, tuple[str, ...]] = {
    "empty": ("empty", "zero", "blank", "first-run", "firstrun", "no-data", "nodata", "initial-empty"),
    "loading": ("loading", "skeleton", "pending", "spinner", "boot", "hydrating", "fetching"),
    "streaming": ("streaming", "stream", "partial", "in-progress", "inprogress", "generating", "live-stream"),
    "error": ("error", "failed", "failure", "fault", "offline", "degraded", "crash"),
    "dense": ("dense", "populated", "ideal", "extreme", "full", "heavy", "many", "overflow", "stress"),
}

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in _UI_STATE_ALIASES.items()
    for alias in aliases
}


def normalize_ui_state(raw: str | None) -> str | None:
    """Resolve a state name/label/tag to one of the 5 canonical UI states if matched, else None."""
    if not raw:
        return None
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(raw).strip().lower()).strip("-")
    if not cleaned:
        return None
    if cleaned in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[cleaned]
    tokens = [tok for tok in cleaned.split("-") if tok]
    for i in range(len(tokens)):
        if tokens[i] in _ALIAS_TO_CANONICAL:
            return _ALIAS_TO_CANONICAL[tokens[i]]
        if i + 1 < len(tokens):
            pair = f"{tokens[i]}-{tokens[i + 1]}"
            if pair in _ALIAS_TO_CANONICAL:
                return _ALIAS_TO_CANONICAL[pair]
    return None


def parse_required_states(
    spec: str | Iterable[str] | None = None,
    *,
    require_five_states: bool = False,
) -> tuple[str, ...]:
    """Parse required state names (or canonical 5-state set when require_five_states=True)."""
    ordered: list[str] = []

    def _add(item: str) -> None:
        tok = re.sub(r"[^a-z0-9]+", "-", item.strip().lower()).strip("-")
        if not tok:
            return
        if tok in ("5-state", "five-state", "five-states", "5-states", "canonical-5"):
            for st in CANONICAL_FIVE_STATES:
                if st not in ordered:
                    ordered.append(st)
            return
        mapped = _ALIAS_TO_CANONICAL.get(tok, tok)
        if mapped not in ordered:
            ordered.append(mapped)

    if require_five_states:
        for st in CANONICAL_FIVE_STATES:
            ordered.append(st)

    if spec is None:
        return tuple(ordered)
    if isinstance(spec, str):
        for part in spec.split(","):
            if part.strip():
                _add(part)
    else:
        for part in spec:
            if str(part or "").strip():
                _add(str(part))
    return tuple(ordered)


# Installed via CDP Page.addScriptToEvaluateOnNewDocument so CLS, FCP, LCP, and
# Long Tasks are captured deterministically from the very first frame.
PERF_INIT_INSTRUMENTATION_JS = r"""
(() => {
  if (window.__uiGatePerfInstalled) return;
  window.__uiGatePerfInstalled = true;
  const state = {
    cls: 0,
    clsEntries: [],
    fcpMs: null,
    lcpMs: null,
    longTaskCount: 0,
    maxLongTaskMs: 0,
    lastRealInputMs: -1,
    lastHarnessInputMs: -1,
    suppressCls: false,
  };
  window.__uiGatePerf = state;

  const markRealInput = () => {
    try { state.lastRealInputMs = performance.now(); } catch (_) {}
  };
  for (const evType of ['pointerdown', 'mousedown', 'touchstart', 'keydown']) {
    window.addEventListener(evType, markRealInput, { capture: true, passive: true });
  }

  const shortLabel = (el) => {
    if (!el || el.nodeType !== 1) return '';
    const id = el.id ? '#' + el.id : '';
    const cls = typeof el.className === 'string' && el.className.trim()
      ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '';
    return `${el.tagName.toLowerCase()}${id}${cls}`;
  };

  const ingestClsEntries = (entries) => {
    for (const entry of entries || []) {
      if (state.suppressCls) continue;
      const entryTs = Number(entry.startTime || 0);
      const recentRealInput =
        entry.hadRecentInput &&
        state.lastRealInputMs >= 0 &&
        (entryTs - state.lastRealInputMs) <= 600;
      const recentHarnessInput =
        state.lastHarnessInputMs >= 0 &&
        (entryTs - state.lastHarnessInputMs) <= 500;
      if (!recentRealInput && !recentHarnessInput) {
        const val = Number(entry.value || 0);
        state.cls += val;
        const srcs = [];
        if (Array.isArray(entry.sources)) {
          for (const src of entry.sources.slice(0, 3)) {
            const lbl = shortLabel(src && src.node);
            if (lbl) srcs.push(lbl);
          }
        }
        if (state.clsEntries.length < 16) {
          state.clsEntries.push({
            t: Math.round(entry.startTime || 0),
            value: Number(val.toFixed(6)),
            sources: srcs,
          });
        }
      }
    }
  };

  let clsPoRef = null;
  try {
    const clsPo = new PerformanceObserver((list) => {
      ingestClsEntries(list.getEntries());
    });
    clsPo.observe({ type: 'layout-shift', buffered: true });
    clsPoRef = clsPo;
  } catch (_) {}

  window.__uiGatePerfFlush = () => {
    try {
      if (clsPoRef && typeof clsPoRef.takeRecords === 'function') {
        ingestClsEntries(clsPoRef.takeRecords());
      }
    } catch (_) {}
  };

  try {
    const paintPo = new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        if (entry.name === 'first-contentful-paint' && state.fcpMs === null) {
          state.fcpMs = Number((entry.startTime || 0).toFixed(1));
        }
      }
    });
    paintPo.observe({ type: 'paint', buffered: true });
  } catch (_) {}

  try {
    const lcpPo = new PerformanceObserver((list) => {
      const entries = list.getEntries();
      if (entries.length) {
        const last = entries[entries.length - 1];
        state.lcpMs = Number((last.startTime || 0).toFixed(1));
      }
    });
    lcpPo.observe({ type: 'largest-contentful-paint', buffered: true });
  } catch (_) {}

  try {
    const ltPo = new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        const dur = Number(entry.duration || 0);
        state.longTaskCount++;
        if (dur > state.maxLongTaskMs) {
          state.maxLongTaskMs = Number(dur.toFixed(1));
        }
      }
    });
    ltPo.observe({ type: 'longtask', buffered: true });
  } catch (_) {}
})();
"""


READ_PERF_METRICS_JS = r"""
(() => {
  try {
    if (typeof window.__uiGatePerfFlush === 'function') {
      window.__uiGatePerfFlush();
    }
  } catch (_) {}
  const st = window.__uiGatePerf || {
    cls: 0,
    clsEntries: [],
    fcpMs: null,
    lcpMs: null,
    longTaskCount: 0,
    maxLongTaskMs: 0,
  };
  let fcpMs = st.fcpMs;
  if (fcpMs === null) {
    try {
      const paints = performance.getEntriesByType('paint') || [];
      for (const p of paints) {
        if (p.name === 'first-contentful-paint') {
          fcpMs = Number((p.startTime || 0).toFixed(1));
          break;
        }
      }
    } catch (_) {}
  }
  let domContentLoadedMs = null;
  let loadEventMs = null;
  let ttfbMs = null;
  try {
    const navs = performance.getEntriesByType('navigation') || [];
    if (navs.length) {
      const nav = navs[0];
      const base = Number(nav.startTime || 0);
      if (nav.domContentLoadedEventEnd > 0) {
        domContentLoadedMs = Number(Math.max(0, nav.domContentLoadedEventEnd - base).toFixed(1));
      }
      if (nav.loadEventEnd > 0) {
        loadEventMs = Number(Math.max(0, nav.loadEventEnd - base).toFixed(1));
      }
      if (nav.responseStart > 0) {
        ttfbMs = Number(Math.max(0, nav.responseStart - base).toFixed(1));
      }
    }
  } catch (_) {}
  return {
    clsTotal: Number(Number(st.cls || 0).toFixed(6)),
    clsEntries: (st.clsEntries || []).slice(-8),
    fcpMs,
    lcpMs: st.lcpMs,
    domContentLoadedMs,
    loadEventMs,
    ttfbMs,
    longTaskCount: Number(st.longTaskCount || 0),
    maxLongTaskMs: Number(st.maxLongTaskMs || 0),
  };
})()
"""


def build_slop_probe_js(
    slop_ignore_selector: str = "",
    *,
    max_gradient_text: int = 0,
    max_neon_glows: int = 0,
    max_glass_surfaces: int = 3,
    max_nested_boxes: int = 4,
    max_badge_cluster: int = 6,
    max_font_families: int = 3,
    max_non_composited_animations: int = 0,
    min_body_line_height_ratio: float = 1.15,
) -> str:
    """Build deterministic CDP JS expression detecting generic AI visual/copy slop patterns."""
    cfg_json = json.dumps({
        "ignoreSelector": slop_ignore_selector or "",
        "maxGradientText": int(max_gradient_text),
        "maxNeonGlows": int(max_neon_glows),
        "maxGlassSurfaces": int(max_glass_surfaces),
        "maxNestedBoxes": int(max_nested_boxes),
        "maxBadgeCluster": int(max_badge_cluster),
        "maxFontFamilies": int(max_font_families),
        "maxNonCompositedAnimations": int(max_non_composited_animations),
        "minBodyLineHeightRatio": float(min_body_line_height_ratio),
    })
    return _SLOP_PROBE_TEMPLATE.replace("__SLOP_PROBE_CONFIG__", cfg_json)


_SLOP_PROBE_TEMPLATE = r"""
(() => {
  const CFG = __SLOP_PROBE_CONFIG__;
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;

  const labelOf = (el) => {
    if (!el || el.nodeType !== 1) return 'document';
    const id = el.id ? '#' + el.id : '';
    const cls = typeof el.className === 'string' && el.className.trim()
      ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '';
    return `${el.tagName.toLowerCase()}${id}${cls}`;
  };

  const isIgnored = (el) => {
    if (!el || el.nodeType !== 1) return false;
    try {
      if (el.closest('[data-ui-gate-ignore-slop]')) return true;
      if (CFG.ignoreSelector && el.closest(CFG.ignoreSelector)) return true;
    } catch (_) {}
    return false;
  };

  const isVisuallyHidden = (el, s, r) => {
    const cls = typeof el.className === 'string' ? el.className : '';
    if (/\b(sr-only|visually-hidden|screen-reader-text|screen-reader-only)\b/i.test(cls)) return true;
    if (s.clip === 'rect(0px, 0px, 0px, 0px)' || s.clip === 'rect(0, 0, 0, 0)') return true;
    if ((s.clipPath || '').includes('inset(50%')) return true;
    if (r.width <= 1 && r.height <= 1 && (s.overflow === 'hidden' || s.overflowX === 'hidden' || s.overflowY === 'hidden')) return true;
    return false;
  };

  const isRendered = (el, s, r) => {
    if (!el || el.nodeType !== 1) return false;
    if (r.width <= 0 || r.height <= 0) return false;
    if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity) <= 0.01) return false;
    if (isVisuallyHidden(el, s, r)) return false;
    return true;
  };

  const parseColorRgba = (raw) => {
    if (!raw || raw === 'transparent') return [0, 0, 0, 0];
    const m = raw.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)/i);
    if (!m) return null;
    let a = 1;
    if (m[4] !== undefined) {
      a = m[4].endsWith('%') ? parseFloat(m[4]) / 100 : parseFloat(m[4]);
    }
    return [Math.round(+m[1]), Math.round(+m[2]), Math.round(+m[3]), Number.isNaN(a) ? 1 : a];
  };

  const isVisibleBorderedBox = (el, s, r) => {
    if (r.width < 80 || r.height < 36) return false;
    const tag = el.tagName;
    if (
      tag === 'BODY' || tag === 'HTML' || tag === 'INPUT' || tag === 'TEXTAREA' ||
      tag === 'SELECT' || tag === 'BUTTON' || tag === 'TABLE' || tag === 'THEAD' ||
      tag === 'TBODY' || tag === 'TR' || tag === 'TD' || tag === 'TH' || tag === 'SVG'
    ) {
      return false;
    }
    const sides = [
      [parseFloat(s.borderTopWidth) || 0, s.borderTopStyle, parseColorRgba(s.borderTopColor)],
      [parseFloat(s.borderRightWidth) || 0, s.borderRightStyle, parseColorRgba(s.borderRightColor)],
      [parseFloat(s.borderBottomWidth) || 0, s.borderBottomStyle, parseColorRgba(s.borderBottomColor)],
      [parseFloat(s.borderLeftWidth) || 0, s.borderLeftStyle, parseColorRgba(s.borderLeftColor)],
    ];
    return sides.every(([w, st, rgba]) => w >= 1 && st !== 'none' && st !== 'hidden' && rgba && rgba[3] >= 0.08);
  };

  const hasNeonGlowShadow = (shadowStr) => {
    if (!shadowStr || shadowStr === 'none') return null;
    // Match computed CSS box-shadow segments with rgb/rgba color + lengths
    const colorRe = /rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)\s+(-?[\d.]+)px\s+(-?[\d.]+)px(?:\s+([\d.]+)px)?(?:\s+(-?[\d.]+)px)?/gi;
    let m;
    while ((m = colorRe.exec(shadowStr)) !== null) {
      const r = +m[1], g = +m[2], b = +m[3];
      const a = m[4] === undefined ? 1 : (m[4].endsWith('%') ? parseFloat(m[4]) / 100 : parseFloat(m[4]));
      const blur = parseFloat(m[7] || '0') || 0;
      const chroma = Math.max(r, g, b) - Math.min(r, g, b);
      if (blur >= 20 && a >= 0.25 && chroma >= 60) {
        return { r: Math.round(r), g: Math.round(g), b: Math.round(b), a: Number(a.toFixed(2)), blur: Math.round(blur), chroma: Math.round(chroma) };
      }
    }
    return null;
  };

  const isDialogOrBackdrop = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const role = (el.getAttribute('role') || '').toLowerCase();
    if (role === 'dialog' || el.tagName === 'DIALOG' || el.getAttribute('aria-modal') === 'true') return true;
    const cls = typeof el.className === 'string' ? el.className : '';
    if (/\b(modal|drawer|backdrop|scrim|overlay)\b/i.test(cls)) return true;
    return Boolean(el.closest('[role="dialog"], dialog[open], [aria-modal="true"]'));
  };

  const AI_SLOP_COPY_RE = /\b(delve into|unlock the power|supercharge your|elevate your|revolutionize your|seamlessly integrate|next-gen ai|ai-powered workspace|harness the power|game-changing|transform your workflow|unleash your|effortlessly manage|all-in-one ai|cutting-edge ai|streamline your workflow|reimagine the way)\b/i;
  const PLACEHOLDER_COPY_RE = /(?:\blorem ipsum\b|\[(?:insert [^\]]{2,40}|placeholder|todo:[^\]]*)\]|\{\{[a-zA-Z0-9_.\-\s]{2,40}\}\})/i;
  const RAW_JSON_DUMP_RE = /^\s*\{\s*"[^"]{1,40}"\s*:\s*[^}]{1,120},\s*"[^"]{1,40}"\s*:/;
  const NON_COMPOSITED_PROPS = new Set([
    'top', 'left', 'right', 'bottom', 'width', 'height',
    'margin', 'marginTop', 'marginRight', 'marginBottom', 'marginLeft',
    'padding', 'paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft',
  ]);
  const SKIP_TAGS = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'SVG', 'PATH', 'G', 'DEFS', 'LINK', 'META', 'BR', 'HR']);
  const BADGE_TAGS = new Set(['SPAN', 'DIV', 'SMALL', 'STRONG', 'EM', 'LABEL', 'P']);
  const BODY_TEXT_TAGS = new Set(['P', 'LI', 'BLOCKQUOTE']);

  const flags = [];
  const counts = {
    ai_slop_copy: 0,
    gradient_text: 0,
    neon_glow: 0,
    glass_soup: 0,
    nested_box_slop: 0,
    badge_cluster_soup: 0,
    non_composited_animation: 0,
    typography_chaos: 0,
  };
  const pushFlag = (kind, elLabel, detail) => {
    counts[kind] = (counts[kind] || 0) + 1;
    if (flags.length < 24) {
      flags.push({ kind, el: elLabel, detail });
    }
  };

  const gradientTextEls = [];
  const neonGlowEls = [];
  const glassSurfaceEls = [];
  const fontFamilies = new Set();
  let namedMonoPresent = false;
  const badgeParents = new Map();
  let maxNestedBoxDepth = 0;
  let deepestBoxLabel = '';

  const boxDepthMemo = new WeakMap();
  const computeBoxDepth = (el) => {
    if (!el || el.nodeType !== 1 || el === document.body || el === document.documentElement) return 0;
    if (boxDepthMemo.has(el)) return boxDepthMemo.get(el);
    const parentDepth = computeBoxDepth(el.parentElement);
    const s = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const isBox = isRendered(el, s, r) && isVisibleBorderedBox(el, s, r);
    const depth = parentDepth + (isBox ? 1 : 0);
    boxDepthMemo.set(el, depth);
    return depth;
  };

  if (document.body) {
    const allEls = document.body.querySelectorAll('*');
    for (const el of allEls) {
      if (SKIP_TAGS.has(el.tagName) || el.closest('svg')) continue;
      if (isIgnored(el)) continue;
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      if (!isRendered(el, s, r)) continue;
      const inViewport = r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw;
      const lbl = labelOf(el);

      // 1. Direct visible text checks (AI slop copy, placeholder/JSON leaks, font families, crushed line-height)
      const directChunks = [];
      for (const node of el.childNodes) {
        if (node.nodeType === 3) {
          const t = (node.nodeValue || '').trim();
          if (t) directChunks.push(t);
        }
      }
      if (directChunks.length > 0) {
        const joined = directChunks.join(' ').replace(/\s+/g, ' ').trim();
        const inCodeBlock = Boolean(el.closest('pre, code, kbd, samp, textarea, input'));

        // Font family inventory on visible non-icon text (>= 3 alphanumeric chars)
        if (inViewport && /[A-Za-z0-9]{3}/.test(joined)) {
          const stackParts = (s.fontFamily || '').split(',').map((p) => p.trim().replace(/^["']|["']$/g, '').toLowerCase()).filter(Boolean);
          const primaryFont = stackParts[0] || '';
          if (primaryFont) {
            if (primaryFont === '-apple-system' || primaryFont === 'blinkmacsystemfont' || primaryFont === 'system-ui' || primaryFont === 'ui-sans-serif' || primaryFont === 'sans-serif') {
              fontFamilies.add('system-sans');
            } else if (primaryFont === 'ui-monospace' || primaryFont === 'sfmono-regular' || primaryFont === 'monospace') {
              fontFamilies.add('system-mono');
            } else if (primaryFont === 'ui-serif' || primaryFont === 'serif') {
              fontFamilies.add('system-serif');
            } else {
              fontFamilies.add(primaryFont);
              if (stackParts.includes('monospace') || stackParts.includes('ui-monospace')) {
                namedMonoPresent = true;
              }
            }
          }
        }

        if (!inCodeBlock) {
          const aiHit = joined.match(AI_SLOP_COPY_RE);
          if (aiHit) {
            pushFlag('ai_slop_copy', lbl, `generic AI cliché "${aiHit[0]}" in "${joined.slice(0, 60)}"`);
          }
          const phHit = joined.match(PLACEHOLDER_COPY_RE);
          if (phHit) {
            pushFlag('ai_slop_copy', lbl, `placeholder/template stub "${phHit[0]}"`);
          }
          if (joined.includes('[object Object]')) {
            pushFlag('ai_slop_copy', lbl, 'raw "[object Object]" leak in UI text');
          } else if (joined === 'undefined' || joined === 'NaN') {
            pushFlag('ai_slop_copy', lbl, `raw "${joined}" runtime leak in UI text`);
          } else if (joined.length >= 48 && RAW_JSON_DUMP_RE.test(joined)) {
            pushFlag('ai_slop_copy', lbl, `raw JSON chrome dump "${joined.slice(0, 56)}..."`);
          }
        }

        // Crushed line-height on multi-line body copy
        if (inViewport && BODY_TEXT_TAGS.has(el.tagName) && joined.length >= 60) {
          const fs = parseFloat(s.fontSize) || 14;
          const lh = parseFloat(s.lineHeight);
          if (!Number.isNaN(lh) && fs > 0 && r.height > fs * 1.8) {
            const ratio = lh / fs;
            if (ratio < CFG.minBodyLineHeightRatio) {
              pushFlag('typography_chaos', lbl, `crushed body line-height ratio ${ratio.toFixed(2)} < ${CFG.minBodyLineHeightRatio}`);
            }
          }
        }
      }

      // 2. Gradient-clipped text (classic rainbow AI heading slop)
      const bgClip = (s.backgroundClip || s.webkitBackgroundClip || '').toLowerCase();
      const bgImg = (s.backgroundImage || '').toLowerCase();
      if (bgClip.includes('text') && bgImg.includes('gradient(') && (el.textContent || '').trim().length > 0) {
        gradientTextEls.push({ el: lbl, bg: bgImg.slice(0, 72) });
      }

      // 3. Large saturated neon glow box-shadow (skip focused element ring)
      if (el !== document.activeElement) {
        const glow = hasNeonGlowShadow(s.boxShadow);
        if (glow) {
          neonGlowEls.push({ el: lbl, ...glow });
        }
      }

      // 4. Non-modal glassmorphism soup (backdrop-filter: blur(...) scattered across cards)
      const bf = (s.backdropFilter || s.webkitBackdropFilter || '').trim();
      const blurMatch = bf.match(/blur\(\s*([\d.]+)px\s*\)/i);
      if (blurMatch && parseFloat(blurMatch[1]) >= 4 && !isDialogOrBackdrop(el) && r.width >= 60 && r.height >= 28) {
        glassSurfaceEls.push({ el: lbl, blurPx: parseFloat(blurMatch[1]) });
      }

      // 5. Card-in-card-in-card nested bordered boxitis
      if (isVisibleBorderedBox(el, s, r)) {
        const depth = computeBoxDepth(el);
        if (depth > maxNestedBoxDepth) {
          maxNestedBoxDepth = depth;
          deepestBoxLabel = lbl;
        }
      }

      // 6. Decorative pill/badge wall clustering (non-interactive pill badges inside one parent)
      if (
        inViewport &&
        BADGE_TAGS.has(el.tagName) &&
        !el.closest('button, a, table, tbody') &&
        r.height >= 14 && r.height <= 32 &&
        r.width >= 16 && r.width <= 220 &&
        (el.textContent || '').trim().length >= 1 &&
        (el.textContent || '').trim().length <= 32
      ) {
        const br = parseFloat(s.borderTopLeftRadius) || 0;
        const bgRgba = parseColorRgba(s.backgroundColor);
        const bw = parseFloat(s.borderTopWidth) || 0;
        const hasPillChrome = (bgRgba && bgRgba[3] >= 0.08) || (bw >= 1 && s.borderTopStyle !== 'none');
        if (hasPillChrome && br >= r.height * 0.45 && el.parentElement) {
          const p = el.parentElement;
          const prev = badgeParents.get(p) || { total: 0, decorative: 0 };
          prev.total += 1;
          const pillTxt = (el.textContent || '').trim();
          if (!/\d/.test(pillTxt)) {
            prev.decorative += 1;
          }
          badgeParents.set(p, prev);
        }
      }
    }
  }

  if (gradientTextEls.length > CFG.maxGradientText) {
    for (const item of gradientTextEls.slice(0, 4)) {
      pushFlag('gradient_text', item.el, `gradient-clipped text (${gradientTextEls.length} > ${CFG.maxGradientText})`);
    }
  }
  if (neonGlowEls.length > CFG.maxNeonGlows) {
    for (const item of neonGlowEls.slice(0, 4)) {
      pushFlag('neon_glow', item.el, `saturated neon glow shadow blur=${item.blur}px chroma=${item.chroma} (${neonGlowEls.length} > ${CFG.maxNeonGlows})`);
    }
  }
  if (glassSurfaceEls.length > CFG.maxGlassSurfaces) {
    pushFlag(
      'glass_soup',
      glassSurfaceEls[0].el,
      `${glassSurfaceEls.length} non-modal backdrop-blur surfaces exceeded budget ${CFG.maxGlassSurfaces}`,
    );
  }
  if (maxNestedBoxDepth > CFG.maxNestedBoxes) {
    pushFlag(
      'nested_box_slop',
      deepestBoxLabel || 'div',
      `${maxNestedBoxDepth} nested bordered card boxes exceeded budget ${CFG.maxNestedBoxes}`,
    );
  }
  for (const [parent, info] of badgeParents.entries()) {
    if (info.decorative >= CFG.maxBadgeCluster || info.total >= CFG.maxBadgeCluster + 4) {
      pushFlag(
        'badge_cluster_soup',
        labelOf(parent),
        `${info.decorative} decorative (${info.total} total) pill badges clustered in one container (limit < ${CFG.maxBadgeCluster})`,
      );
    }
  }
  if (namedMonoPresent && fontFamilies.has('system-mono')) {
    fontFamilies.delete('system-mono');
  }
  if (fontFamilies.size > CFG.maxFontFamilies) {
    pushFlag(
      'typography_chaos',
      'document',
      `${fontFamilies.size} distinct visible font families exceeded budget ${CFG.maxFontFamilies} (${Array.from(fontFamilies).slice(0, 5).join(', ')})`,
    );
  }

  // 7. Non-composited layout-thrashing animations via Web Animations API
  const nonCompositedAnims = [];
  if (typeof document.getAnimations === 'function') {
    try {
      for (const anim of document.getAnimations()) {
        if (!anim || anim.playState !== 'running') continue;
        // Skip transient one-shot CSSTransitions (e.g. progress bar width updates) to stay 0% flake;
        // flag deterministic @keyframes / continuous Web Animations mutating layout geometry.
        if ((typeof CSSTransition === 'function' && anim instanceof CSSTransition) || 'transitionProperty' in anim) continue;
        const eff = anim.effect;
        if (!eff || typeof eff.getKeyframes !== 'function') continue;
        const tgt = eff.target;
        if (tgt && isIgnored(tgt)) continue;
        const kfs = eff.getKeyframes() || [];
        const badProps = new Set();
        for (const kf of kfs) {
          for (const k of Object.keys(kf || {})) {
            if (NON_COMPOSITED_PROPS.has(k)) {
              badProps.add(k);
            }
          }
        }
        if (badProps.size > 0) {
          nonCompositedAnims.push({
            el: labelOf(tgt),
            props: Array.from(badProps).sort(),
          });
        }
      }
    } catch (_) {}
  }
  if (nonCompositedAnims.length > CFG.maxNonCompositedAnimations) {
    for (const item of nonCompositedAnims.slice(0, 4)) {
      pushFlag('non_composited_animation', item.el, `layout-thrashing animation on [${item.props.join(', ')}]`);
    }
  }

  const totalFlags = Object.values(counts).reduce((a, b) => a + b, 0);
  return {
    slopChecked: true,
    slopFlagCount: totalFlags,
    slopCounts: counts,
    slopFlags: flags,
    gradientTextCount: gradientTextEls.length,
    neonGlowCount: neonGlowEls.length,
    glassSurfaceCount: glassSurfaceEls.length,
    maxNestedBoxDepth,
    fontFamilyCount: fontFamilies.size,
    nonCompositedAnimationCount: nonCompositedAnims.length,
  };
})()
"""


def evaluate_perf_budgets(
    dom_metrics: dict[str, Any],
    *,
    max_cls: float = 0.10,
    max_cls_delta: float = 0.05,
    max_load_ms: float = 5000.0,
    max_fcp_ms: float = 1800.0,
    max_action_ms: float = 1000.0,
) -> tuple[bool, list[str], dict[str, str]]:
    """Evaluate deterministic CDP latency & CLS budgets. Returns (hard_fail, findings, rule_verdicts)."""
    hard_fail = False
    findings: list[str] = []
    state_lbl = str(dom_metrics.get("stateName") or "").strip()
    state_prefix = f"State '{state_lbl}' " if state_lbl else ""

    # --- UI-T1-CLS ---
    has_cls = "clsTotal" in dom_metrics or "clsDelta" in dom_metrics
    cls_verdict = "SKIP"
    if has_cls:
        cls_fail = False
        cls_total = float(dom_metrics.get("clsTotal") or 0.0)
        cls_delta = float(dom_metrics.get("clsDelta") or 0.0)
        eff_max_delta = dom_metrics.get("stateMaxClsDelta")
        delta_budget = float(eff_max_delta) if eff_max_delta is not None else float(max_cls_delta)

        sources: list[str] = []
        for entry in (dom_metrics.get("clsEntries") or [])[-4:]:
            if isinstance(entry, dict):
                for s in entry.get("sources") or []:
                    if s and s not in sources:
                        sources.append(str(s))
        src_note = f" (sources: {', '.join(sources[:3])})" if sources else ""

        if max_cls >= 0 and "clsTotal" in dom_metrics and cls_total > max_cls:
            cls_fail = True
            findings.append(
                f"[{RULE_CLS}] {state_prefix}total CLS {cls_total:.4f} exceeded budget {max_cls:.4f}{src_note}"
            )
        if delta_budget >= 0 and "clsDelta" in dom_metrics and cls_delta > delta_budget:
            cls_fail = True
            findings.append(
                f"[{RULE_CLS}] {state_prefix}CLS delta {cls_delta:.4f} exceeded budget {delta_budget:.4f}{src_note}"
            )
        cls_verdict = "FAIL" if cls_fail else "PASS"
        if cls_fail:
            hard_fail = True

    # --- UI-T1-LATENCY ---
    has_latency = any(
        dom_metrics.get(k) is not None
        for k in ("navLatencyMs", "loadEventMs", "fcpMs", "stateActionMs")
    )
    lat_verdict = "SKIP"
    if has_latency:
        lat_fail = False
        load_ms_raw = dom_metrics.get("loadEventMs")
        if load_ms_raw is None or float(load_ms_raw) <= 0:
            load_ms_raw = dom_metrics.get("navLatencyMs")
        if max_load_ms > 0 and load_ms_raw is not None:
            load_ms = float(load_ms_raw)
            if load_ms > max_load_ms:
                lat_fail = True
                findings.append(
                    f"[{RULE_LATENCY}] {state_prefix}page load latency {load_ms:.1f}ms exceeded budget {max_load_ms:.0f}ms"
                )

        fcp_raw = dom_metrics.get("fcpMs")
        if max_fcp_ms > 0 and fcp_raw is not None:
            fcp_ms = float(fcp_raw)
            if fcp_ms > max_fcp_ms:
                lat_fail = True
                findings.append(
                    f"[{RULE_LATENCY}] {state_prefix}First Contentful Paint {fcp_ms:.1f}ms exceeded budget {max_fcp_ms:.0f}ms"
                )

        action_raw = dom_metrics.get("stateActionMs")
        state_budget_raw = dom_metrics.get("stateBudgetMs")
        action_budget = float(state_budget_raw) if state_budget_raw is not None else float(max_action_ms)
        if action_budget > 0 and action_raw is not None:
            action_ms = float(action_raw)
            if action_ms > action_budget:
                lat_fail = True
                findings.append(
                    f"[{RULE_LATENCY}] {state_prefix}interaction latency {action_ms:.1f}ms exceeded budget {action_budget:.0f}ms"
                )

        lat_verdict = "FAIL" if lat_fail else "PASS"
        if lat_fail:
            hard_fail = True

    return hard_fail, findings, {RULE_CLS: cls_verdict, RULE_LATENCY: lat_verdict}


def evaluate_slop_metrics(
    dom_metrics: dict[str, Any],
    *,
    enabled: bool = True,
    max_slop_flags: int = 0,
) -> tuple[bool, list[str], str]:
    """Evaluate captured deterministic slop metrics. Returns (hard_fail, findings, rule_verdict)."""
    if not enabled:
        return False, [], "SKIP"
    if not dom_metrics.get("slopChecked") and "slopFlagCount" not in dom_metrics:
        return False, [], "SKIP"

    flag_count = int(dom_metrics.get("slopFlagCount", 0) or 0)
    raw_flags = list(dom_metrics.get("slopFlags") or [])
    effective_count = max(flag_count, len(raw_flags))
    if effective_count <= max_slop_flags:
        return False, [], "PASS"

    state_lbl = str(dom_metrics.get("stateName") or "").strip()
    state_prefix = f"State '{state_lbl}' " if state_lbl else ""
    preview_parts: list[str] = []
    for item in raw_flags[:4]:
        if isinstance(item, dict):
            kind = item.get("kind", "slop")
            el = item.get("el", "?")
            detail = item.get("detail", "")
            preview_parts.append(f"{kind}@{el}({detail})" if detail else f"{kind}@{el}")
    detail_txt = ": " + "; ".join(preview_parts) if preview_parts else ""
    finding = (
        f"[{RULE_SLOP}] {state_prefix}{effective_count} generic-AI-slop pattern(s) flagged "
        f"(limit={max_slop_flags}){detail_txt}"
    )
    return True, [finding], "FAIL"


def _sample_state_keys(sample: Any) -> set[str]:
    """Extract all raw and canonical state identifiers matched by a ScreenSample."""
    keys: set[str] = set()
    m = getattr(sample, "dom_metrics", None) or {}
    candidates = [
        m.get("uiState"),
        m.get("stateName"),
        getattr(sample, "label", ""),
        getattr(sample, "slug", ""),
    ]
    for raw in candidates:
        if not raw:
            continue
        s = str(raw).strip()
        slug = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
        if slug:
            keys.add(slug)
        norm = normalize_ui_state(s)
        if norm:
            keys.add(norm)
    return keys


def evaluate_state_coverage(
    samples: list[Any],
    required_states: Iterable[str],
) -> dict[str, Any]:
    """Verify every required UI state (e.g. 5-state sweep) was captured and passed on every viewport."""
    req = tuple(parse_required_states(required_states))
    if not req:
        return {
            "required": [],
            "covered": [],
            "missing": [],
            "failed": [],
            "by_viewport": {},
            "verdict": "SKIP",
            "findings": [],
        }

    vp_samples: dict[str, list[Any]] = {}
    for s in samples:
        vp = getattr(s, "viewport", None)
        if isinstance(vp, (tuple, list)) and len(vp) == 2:
            vp_key = f"{vp[0]}x{vp[1]}"
        else:
            vp_key = str(vp or "default")
        vp_samples.setdefault(vp_key, []).append(s)

    if not vp_samples:
        finding = f"[{RULE_FIVE_STATE}] 0 viewport samples captured; missing required states: {', '.join(req)}"
        return {
            "required": list(req),
            "covered": [],
            "missing": list(req),
            "failed": [],
            "by_viewport": {},
            "verdict": "FAIL",
            "findings": [finding],
        }

    by_viewport: dict[str, dict[str, Any]] = {}
    all_missing: list[str] = []
    all_failed: list[str] = []
    findings: list[str] = []

    for vp_key, s_list in vp_samples.items():
        covered_vp: list[str] = []
        missing_vp: list[str] = []
        failed_vp: list[dict[str, Any]] = []

        for req_state in req:
            matched = [s for s in s_list if req_state in _sample_state_keys(s)]
            if not matched:
                missing_vp.append(req_state)
                if req_state not in all_missing:
                    all_missing.append(req_state)
                continue
            covered_vp.append(req_state)
            for s in matched:
                t1 = (getattr(s, "tier_results", None) or {}).get("tier1_dom")
                verdict = getattr(t1, "verdict", "PASS") if t1 is not None else "PASS"
                if verdict == "FAIL":
                    breaches = list(getattr(t1, "findings", []) or [])
                    failed_vp.append({
                        "state": req_state,
                        "slug": getattr(s, "slug", ""),
                        "breaches": breaches[:4],
                    })
                    if req_state not in all_failed:
                        all_failed.append(req_state)
                    breach_txt = "; ".join(breaches[:3]) if breaches else "tier1_dom failed"
                    findings.append(
                        f"[{RULE_FIVE_STATE}] State '{req_state}' ({vp_key}) breached budget: {breach_txt}"
                    )

        if missing_vp:
            findings.append(
                f"[{RULE_FIVE_STATE}] Missing required state coverage on {vp_key}: {', '.join(missing_vp)}"
            )
        by_viewport[vp_key] = {
            "covered": covered_vp,
            "missing": missing_vp,
            "failed": failed_vp,
        }

    covered_all = [st for st in req if st not in all_missing]
    verdict = "FAIL" if (all_missing or all_failed) else "PASS"
    return {
        "required": list(req),
        "covered": covered_all,
        "missing": all_missing,
        "failed": all_failed,
        "by_viewport": by_viewport,
        "verdict": verdict,
        "findings": findings,
    }


def evaluate_flow_state_coverage(
    steps: list[Any],
    required_states: Iterable[str],
) -> dict[str, Any]:
    """Verify every required UI state was visited and passed across a UX flow run."""
    req = tuple(parse_required_states(required_states))
    if not req:
        return {
            "required": [],
            "covered": [],
            "missing": [],
            "failed": [],
            "verdict": "SKIP",
            "findings": [],
        }

    covered: list[str] = []
    missing: list[str] = []
    failed: list[str] = []
    findings: list[str] = []

    for req_state in req:
        matched = []
        for st in steps:
            keys: set[str] = set()
            for raw in (getattr(st, "ui_state", ""), getattr(st, "state_name", ""), getattr(st, "label", "")):
                if not raw:
                    continue
                slug = re.sub(r"[^a-z0-9]+", "-", str(raw).strip().lower()).strip("-")
                if slug:
                    keys.add(slug)
                norm = normalize_ui_state(str(raw))
                if norm:
                    keys.add(norm)
            if req_state in keys:
                matched.append(st)
        if not matched:
            missing.append(req_state)
            continue
        covered.append(req_state)
        bad_steps = [st for st in matched if getattr(st, "status", "PASS") != "PASS"]
        if bad_steps:
            failed.append(req_state)
            detail = "; ".join(
                f"step {st.index}: {st.detail or 'failed'}" for st in bad_steps[:3]
            )
            findings.append(f"[{RULE_FIVE_STATE}] Flow state '{req_state}' breached budget: {detail}")

    if missing:
        findings.append(f"[{RULE_FIVE_STATE}] Flow missing required state coverage: {', '.join(missing)}")

    return {
        "required": list(req),
        "covered": covered,
        "missing": missing,
        "failed": failed,
        "verdict": "FAIL" if (missing or failed) else "PASS",
        "findings": findings,
    }
