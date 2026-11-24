"""Tier 1 deterministic runtime invariants (0% LLM, CDP-based).

Implements three browser-runtime invariants evaluated over live or synthetic
poll/telemetry cycles in headless Chromium:
  - UI-T1-SCROLL-STABILITY: Scrollable containers/modals, <details> open state,
    activeElement/selectionStart focus, and active window.getSelection() stay
    intact across poll ticks.
  - UI-T1-DOM-CHURN: MutationObserver over an unchanged poll cycle asserts zero
    childList node removals/insertions.
  - UI-T1-EVENT-IDEMPOTENCY: Single synthetic paste/click dispatch + listener
    leak audit asserting exactly 1 handler/attachment fires.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

RULE_SCROLL_STABILITY = "UI-T1-SCROLL-STABILITY"
RULE_DOM_CHURN = "UI-T1-DOM-CHURN"
RULE_EVENT_IDEMPOTENCY = "UI-T1-EVENT-IDEMPOTENCY"

ALL_RUNTIME_RULES: tuple[str, ...] = (
    RULE_SCROLL_STABILITY,
    RULE_DOM_CHURN,
    RULE_EVENT_IDEMPOTENCY,
)

_RULE_ALIASES: dict[str, str] = {
    "scroll": RULE_SCROLL_STABILITY,
    "scroll-stability": RULE_SCROLL_STABILITY,
    "scroll_stability": RULE_SCROLL_STABILITY,
    "ui-t1-scroll-stability": RULE_SCROLL_STABILITY,
    "churn": RULE_DOM_CHURN,
    "dom-churn": RULE_DOM_CHURN,
    "dom_churn": RULE_DOM_CHURN,
    "ui-t1-dom-churn": RULE_DOM_CHURN,
    "idempotency": RULE_EVENT_IDEMPOTENCY,
    "event-idempotency": RULE_EVENT_IDEMPOTENCY,
    "event_idempotency": RULE_EVENT_IDEMPOTENCY,
    "ui-t1-event-idempotency": RULE_EVENT_IDEMPOTENCY,
}


def parse_runtime_rules(spec: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse 'all', 'none', comma-separated aliases, or list of canonical rule IDs."""
    if spec is None:
        return ()
    tokens: list[str] = []
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            return ()
        for part in raw.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    else:
        for item in spec:
            tok = str(item or "").strip().lower()
            if tok:
                tokens.append(tok)

    if not tokens:
        return ()
    if any(t in ("none", "off", "false", "0") for t in tokens):
        return ()
    if any(t in ("all", "true", "1", "*") for t in tokens):
        return ALL_RUNTIME_RULES

    resolved: list[str] = []
    for tok in tokens:
        canonical = _RULE_ALIASES.get(tok)
        if canonical is None:
            raise ValueError(
                f"Unknown Tier-1 runtime check {tok!r}; expected 'all', 'none', or "
                f"any of: {', '.join(ALL_RUNTIME_RULES)}"
            )
        if canonical not in resolved:
            resolved.append(canonical)
    return tuple(resolved)


@dataclass(frozen=True)
class RuntimeChecksConfig:
    """Generic configuration for Tier-1 CDP runtime stability invariants."""

    rules: tuple[str, ...] = ()
    # UI-T1-SCROLL-STABILITY
    scroll_tolerance_px: float = 2.0
    scroll_target_px: int = 300
    poll_ticks: int = 2
    poll_tick_ms: int = 350
    poll_trigger_expr: str = ""
    poll_trigger_click: str = ""
    # UI-T1-DOM-CHURN
    dom_churn_ticks: int = 1
    dom_churn_root: str = ""
    dom_churn_ignore_selector: str = ""
    max_dom_churn: int = 0
    # UI-T1-EVENT-IDEMPOTENCY
    paste_selector: str = ""
    attachment_selector: str = ""
    paste_cleanup_expr: str = ""
    paste_settle_ms: int = 200
    require_paste_handler: bool = False
    click_selector: str = ""
    click_effect_expr: str = ""
    click_settle_ms: int = 60
    require_click_handler: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.rules)

    def has_rule(self, rule_id: str) -> bool:
        return rule_id in self.rules

    @classmethod
    def from_gate_config(cls, cfg: Any) -> "RuntimeChecksConfig":
        return cls(
            rules=parse_runtime_rules(getattr(cfg, "runtime_checks", "")),
            scroll_tolerance_px=float(getattr(cfg, "scroll_tolerance_px", 2.0)),
            scroll_target_px=int(getattr(cfg, "scroll_target_px", 300)),
            poll_ticks=max(1, int(getattr(cfg, "poll_ticks", 2))),
            poll_tick_ms=max(20, int(getattr(cfg, "poll_tick_ms", 350))),
            poll_trigger_expr=str(getattr(cfg, "poll_trigger_expr", "") or "").strip(),
            dom_churn_ignore_selector=str(getattr(cfg, "dom_churn_ignore_selector", "") or "").strip(),
            max_dom_churn=max(0, int(getattr(cfg, "max_dom_churn", 0))),
            paste_selector=str(getattr(cfg, "idempotency_paste_selector", "") or "").strip(),
            attachment_selector=str(getattr(cfg, "idempotency_attachment_selector", "") or "").strip(),
            click_selector=str(getattr(cfg, "idempotency_click_selector", "") or "").strip(),
        )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        base: "RuntimeChecksConfig | None" = None,
    ) -> "RuntimeChecksConfig":
        b = base or cls()
        if not data or not isinstance(data, dict):
            return b

        if "enabled" in data and not bool(data["enabled"]):
            rules: tuple[str, ...] = ()
        elif "rules" in data:
            rules = parse_runtime_rules(data["rules"])
        elif data.get("enabled") is True and not b.rules:
            rules = ALL_RUNTIME_RULES
        else:
            rules = b.rules

        # Support optional nested sub-objects for readability alongside flat keys
        scroll_obj = data.get("scroll_stability") if isinstance(data.get("scroll_stability"), dict) else {}
        churn_obj = data.get("dom_churn") if isinstance(data.get("dom_churn"), dict) else {}
        idemp_obj = data.get("event_idempotency") if isinstance(data.get("event_idempotency"), dict) else {}

        # Allow per-rule boolean toggles in nested or flat form
        rule_set = list(rules)
        for key, canonical in (
            ("scroll_stability", RULE_SCROLL_STABILITY),
            ("dom_churn", RULE_DOM_CHURN),
            ("event_idempotency", RULE_EVENT_IDEMPOTENCY),
        ):
            val = data.get(key)
            if isinstance(val, bool):
                if val and canonical not in rule_set:
                    rule_set.append(canonical)
                elif not val and canonical in rule_set:
                    rule_set.remove(canonical)
            elif isinstance(val, dict) and "enabled" in val:
                if bool(val["enabled"]) and canonical not in rule_set:
                    rule_set.append(canonical)
                elif not bool(val["enabled"]) and canonical in rule_set:
                    rule_set.remove(canonical)

        def _pick(flat_key: str, nested: dict[str, Any], nested_key: str, default: Any) -> Any:
            if flat_key in data and data[flat_key] is not None:
                return data[flat_key]
            if nested_key in nested and nested[nested_key] is not None:
                return nested[nested_key]
            return default

        return cls(
            rules=tuple(rule_set),
            scroll_tolerance_px=float(_pick("scroll_tolerance_px", scroll_obj, "tolerance_px", b.scroll_tolerance_px)),
            scroll_target_px=int(_pick("scroll_target_px", scroll_obj, "target_px", b.scroll_target_px)),
            poll_ticks=max(1, int(_pick("poll_ticks", scroll_obj, "poll_ticks", b.poll_ticks))),
            poll_tick_ms=max(20, int(_pick("poll_tick_ms", scroll_obj, "poll_tick_ms", b.poll_tick_ms))),
            poll_trigger_expr=str(_pick("poll_trigger_expr", scroll_obj, "trigger_expr", b.poll_trigger_expr) or "").strip(),
            poll_trigger_click=str(_pick("poll_trigger_click", scroll_obj, "trigger_click", b.poll_trigger_click) or "").strip(),
            dom_churn_ticks=max(1, int(_pick("dom_churn_ticks", churn_obj, "ticks", b.dom_churn_ticks))),
            dom_churn_root=str(_pick("dom_churn_root", churn_obj, "root", b.dom_churn_root) or "").strip(),
            dom_churn_ignore_selector=str(
                _pick("dom_churn_ignore_selector", churn_obj, "ignore_selector", b.dom_churn_ignore_selector) or ""
            ).strip(),
            max_dom_churn=max(0, int(_pick("max_dom_churn", churn_obj, "max_churn", b.max_dom_churn))),
            paste_selector=str(_pick("paste_selector", idemp_obj, "paste_selector", b.paste_selector) or "").strip(),
            attachment_selector=str(
                _pick("attachment_selector", idemp_obj, "attachment_selector", b.attachment_selector) or ""
            ).strip(),
            paste_cleanup_expr=str(_pick("paste_cleanup_expr", idemp_obj, "paste_cleanup_expr", b.paste_cleanup_expr) or "").strip(),
            paste_settle_ms=max(20, int(_pick("paste_settle_ms", idemp_obj, "paste_settle_ms", b.paste_settle_ms))),
            require_paste_handler=bool(
                _pick("require_paste_handler", idemp_obj, "require_paste_handler", b.require_paste_handler)
            ),
            click_selector=str(_pick("click_selector", idemp_obj, "click_selector", b.click_selector) or "").strip(),
            click_effect_expr=str(_pick("click_effect_expr", idemp_obj, "click_effect_expr", b.click_effect_expr) or "").strip(),
            click_settle_ms=max(10, int(_pick("click_settle_ms", idemp_obj, "click_settle_ms", b.click_settle_ms))),
            require_click_handler=bool(
                _pick("require_click_handler", idemp_obj, "require_click_handler", b.require_click_handler)
            ),
        )


# Installed before document scripts via CDP Page.addScriptToEvaluateOnNewDocument.
# Tracks paste/click addEventListener registrations and invocation counts during
# synthetic event idempotency probes without altering normal browser behavior.
RUNTIME_INIT_INSTRUMENTATION_JS = r"""
(() => {
  if (window.__uiGateEventSpyInstalled) return;
  window.__uiGateEventSpyInstalled = true;

  const TRACKED_TYPES = new Set(['paste', 'click']);
  const origAdd = EventTarget.prototype.addEventListener;
  const origRemove = EventTarget.prototype.removeEventListener;
  const targetStore = new WeakMap();
  const trackedTargets = new Set();
  const targetRefs = typeof WeakRef === 'function' ? [] : null;

  const normalizeCapture = (options) => {
    if (typeof options === 'boolean') return options;
    if (options && typeof options === 'object') return Boolean(options.capture);
    return false;
  };

  const fnSignature = (listener) => {
    try {
      if (typeof listener === 'function') {
        return Function.prototype.toString.call(listener).replace(/\s+/g, ' ').trim().slice(0, 240);
      }
      if (listener && typeof listener === 'object' && typeof listener.handleEvent === 'function') {
        return 'obj:' + Function.prototype.toString.call(listener.handleEvent).replace(/\s+/g, ' ').trim().slice(0, 240);
      }
    } catch (_) {}
    return 'unknown';
  };

  const targetLabel = (t) => {
    if (t === window) return 'window';
    if (t === document) return 'document';
    if (t && t.nodeType === 1) {
      const id = t.id ? '#' + t.id : '';
      const cls = typeof t.className === 'string' && t.className.trim()
        ? '.' + t.className.trim().split(/\s+/).slice(0, 2).join('.') : '';
      return `${t.tagName.toLowerCase()}${id}${cls}`;
    }
    return String(t);
  };

  let activeProbe = null;

  const ensureList = (target) => {
    let list = targetStore.get(target);
    if (!list) {
      list = [];
      targetStore.set(target, list);
      if (targetRefs) {
        targetRefs.push(new WeakRef(target));
      } else {
        trackedTargets.add(target);
      }
    }
    return list;
  };

  const removeRecord = (target, type, listener, capture) => {
    const list = targetStore.get(target);
    if (!list) return null;
    for (let i = 0; i < list.length; i++) {
      const rec = list[i];
      if (rec.type === type && rec.listener === listener && rec.capture === capture) {
        list.splice(i, 1);
        return rec;
      }
    }
    return null;
  };

  EventTarget.prototype.addEventListener = function(type, listener, options) {
    if (!TRACKED_TYPES.has(type) || !listener || (typeof listener !== 'function' && typeof listener !== 'object')) {
      return origAdd.call(this, type, listener, options);
    }
    const capture = normalizeCapture(options);
    const once = Boolean(options && typeof options === 'object' && options.once);
    const signal = (options && typeof options === 'object' && options.signal) ? options.signal : null;
    if (signal && signal.aborted) {
      return origAdd.call(this, type, listener, options);
    }
    const list = ensureList(this);
    // Match DOM spec: duplicate (type, listener, capture) on the same EventTarget is ignored.
    for (const existing of list) {
      if (existing.type === type && existing.listener === listener && existing.capture === capture) {
        return origAdd.call(this, type, existing.wrapped, options);
      }
    }
    const targetRef = this;
    const sig = fnSignature(listener);
    const rec = { type, listener, capture, once, sig, wrapped: null };
    const wrapped = function(ev) {
      if (once) {
        removeRecord(targetRef, type, listener, capture);
      }
      if (activeProbe && activeProbe.type === type && ev && ev[activeProbe.marker] === true) {
        activeProbe.totalInvocations++;
        const lbl = targetLabel(targetRef);
        activeProbe.firedTargets.push({ target: lbl, isExactTarget: targetRef === activeProbe.expectedTarget, sig: sig.slice(0, 80) });
        if (targetRef === activeProbe.expectedTarget) {
          activeProbe.sameTargetInvocations++;
        }
        const key = `${lbl}||${sig}`;
        activeProbe.sigCounts[key] = (activeProbe.sigCounts[key] || 0) + 1;
      }
      if (typeof listener === 'function') {
        return listener.call(this, ev);
      }
      if (typeof listener.handleEvent === 'function') {
        return listener.handleEvent(ev);
      }
    };
    rec.wrapped = wrapped;
    list.push(rec);
    if (signal && typeof signal.addEventListener === 'function') {
      origAdd.call(signal, 'abort', () => {
        removeRecord(targetRef, type, listener, capture);
      }, { once: true });
    }
    return origAdd.call(this, type, wrapped, options);
  };

  EventTarget.prototype.removeEventListener = function(type, listener, options) {
    if (!TRACKED_TYPES.has(type) || !listener) {
      return origRemove.call(this, type, listener, options);
    }
    const capture = normalizeCapture(options);
    const rec = removeRecord(this, type, listener, capture);
    if (rec && rec.wrapped) {
      return origRemove.call(this, type, rec.wrapped, options);
    }
    return origRemove.call(this, type, listener, options);
  };

  const iterLiveTargets = () => {
    const out = [];
    if (targetRefs) {
      for (let i = targetRefs.length - 1; i >= 0; i--) {
        const obj = targetRefs[i].deref();
        if (!obj) {
          targetRefs.splice(i, 1);
          continue;
        }
        out.push(obj);
      }
    } else {
      for (const obj of trackedTargets) out.push(obj);
    }
    return out;
  };

  window.__uiGateEventSpy = {
    beginProbe(type, expectedTarget) {
      const marker = '__uiGateProbe_' + Math.random().toString(36).slice(2);
      activeProbe = {
        type,
        expectedTarget,
        marker,
        totalInvocations: 0,
        sameTargetInvocations: 0,
        firedTargets: [],
        sigCounts: Object.create(null),
      };
      return marker;
    },
    endProbe() {
      const p = activeProbe;
      activeProbe = null;
      if (!p) {
        return { totalInvocations: 0, sameTargetInvocations: 0, duplicateSignatureFires: 0, firedTargets: [] };
      }
      let duplicateSignatureFires = 0;
      for (const k of Object.keys(p.sigCounts)) {
        if (p.sigCounts[k] > 1) {
          duplicateSignatureFires += (p.sigCounts[k] - 1);
        }
      }
      return {
        totalInvocations: p.totalInvocations,
        sameTargetInvocations: p.sameTargetInvocations,
        duplicateSignatureFires,
        firedTargets: p.firedTargets.slice(0, 12),
      };
    },
    findDuplicateBindings() {
      const dupes = [];
      for (const target of iterLiveTargets()) {
        if (target && target.nodeType === 1 && !target.isConnected) continue;
        const list = targetStore.get(target);
        if (!list || list.length < 2) continue;
        const counts = Object.create(null);
        for (const rec of list) {
          const k = `${rec.type}||${rec.capture ? 1 : 0}||${rec.sig}`;
          counts[k] = (counts[k] || 0) + 1;
        }
        for (const k of Object.keys(counts)) {
          if (counts[k] > 1) {
            const parts = k.split('||');
            dupes.push({
              target: targetLabel(target),
              eventType: parts[0],
              count: counts[k],
              sig: (parts[2] || '').slice(0, 96),
            });
          }
        }
      }
      return dupes;
    },
  };
})();
"""


_SHARED_RUNTIME_HELPERS_JS = r"""
  const sleep = (ms) => new Promise((r) => setTimeout(r, Math.max(0, ms)));
  const nextFrames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

  const labelOf = (el) => {
    if (!el) return 'null';
    if (el === window) return 'window';
    if (el === document) return 'document';
    if (el.nodeType !== 1) return el.nodeName || String(el);
    const id = el.id ? '#' + el.id : '';
    const cls = typeof el.className === 'string' && el.className.trim()
      ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '';
    return `${el.tagName.toLowerCase()}${id}${cls}`;
  };

  const isRenderedElement = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const tag = el.tagName;
    if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT' || tag === 'TEMPLATE') return false;
    let cur = el;
    while (cur && cur.nodeType === 1) {
      if (cur.hidden) return false;
      const st = getComputedStyle(cur);
      if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) <= 0.01) return false;
      cur = cur.parentElement;
    }
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };

  const runPollTick = async (tickIndex, phaseName, triggerClick, triggerExpr, tickMs) => {
    if (triggerClick) {
      const btn = document.querySelector(triggerClick);
      if (btn && typeof btn.click === 'function') {
        btn.click();
      }
    } else if (triggerExpr) {
      const res = (0, eval)(triggerExpr);
      if (res && typeof res.then === 'function') {
        await res;
      }
    } else {
      window.dispatchEvent(new CustomEvent('ui-gate:telemetry-tick', {
        detail: { phase: phaseName, tick: tickIndex },
      }));
    }
    await sleep(tickMs);
    await nextFrames();
  };
"""


def build_dom_churn_probe_js(cfg: RuntimeChecksConfig) -> str:
    """Build async CDP JS expression for UI-T1-DOM-CHURN."""
    probe_cfg = json.dumps({
        "ticks": int(cfg.dom_churn_ticks),
        "tickMs": int(cfg.poll_tick_ms),
        "triggerClick": cfg.poll_trigger_click,
        "triggerExpr": cfg.poll_trigger_expr,
        "rootSelector": cfg.dom_churn_root,
        "ignoreSelector": cfg.dom_churn_ignore_selector,
        "maxChurn": int(cfg.max_dom_churn),
    })
    return (
        "(async () => {\n"
        f"  const CFG = {probe_cfg};\n"
        + _SHARED_RUNTIME_HELPERS_JS
        + r"""
  await nextFrames();
  const root = (CFG.rootSelector ? document.querySelector(CFG.rootSelector) : null) || document.body;
  if (!root) {
    return {
      rule: 'UI-T1-DOM-CHURN',
      verdict: 'PASS',
      checked: false,
      addedNodes: 0,
      removedNodes: 0,
      elementAddedNodes: 0,
      elementRemovedNodes: 0,
      textAddedNodes: 0,
      textRemovedNodes: 0,
      totalChurn: 0,
      mutationRecords: 0,
      samples: [],
    };
  }

  const isIgnoredTarget = (node) => {
    const el = node && node.nodeType === 1 ? node : node?.parentElement;
    if (!el || el.nodeType !== 1) return false;
    try {
      if (el.closest('[data-ui-gate-ignore-churn]')) return true;
      if (CFG.ignoreSelector && el.closest(CFG.ignoreSelector)) return true;
    } catch (_) {}
    return false;
  };

  let addedNodes = 0;
  let removedNodes = 0;
  let elementAddedNodes = 0;
  let elementRemovedNodes = 0;
  let textAddedNodes = 0;
  let textRemovedNodes = 0;
  let mutationRecords = 0;
  const samples = [];

  const observer = new MutationObserver((records) => {
    for (const m of records) {
      if (m.type !== 'childList') continue;
      if (isIgnoredTarget(m.target)) continue;
      const added = Array.from(m.addedNodes || []).filter((n) => !isIgnoredTarget(n));
      const removed = Array.from(m.removedNodes || []).filter((n) => !isIgnoredTarget(n));
      if (added.length === 0 && removed.length === 0) continue;
      mutationRecords++;
      addedNodes += added.length;
      removedNodes += removed.length;
      for (const n of added) {
        if (n.nodeType === 1) elementAddedNodes++;
        else if (n.nodeType === 3) textAddedNodes++;
      }
      for (const n of removed) {
        if (n.nodeType === 1) elementRemovedNodes++;
        else if (n.nodeType === 3) textRemovedNodes++;
      }
      if (samples.length < 8) {
        samples.push({
          target: labelOf(m.target),
          added: added.length,
          removed: removed.length,
          addedTags: added.slice(0, 4).map((n) => (n.nodeType === 1 ? labelOf(n) : '#text')),
          removedTags: removed.slice(0, 4).map((n) => (n.nodeType === 1 ? labelOf(n) : '#text')),
        });
      }
    }
  });

  observer.observe(root, { childList: true, subtree: true });
  try {
    for (let i = 0; i < CFG.ticks; i++) {
      await runPollTick(i + 1, 'dom-churn', CFG.triggerClick, CFG.triggerExpr, CFG.tickMs);
    }
  } finally {
    observer.disconnect();
  }

  const totalChurn = addedNodes + removedNodes;
  const failed = addedNodes > CFG.maxChurn || removedNodes > CFG.maxChurn;
  return {
    rule: 'UI-T1-DOM-CHURN',
    verdict: failed ? 'FAIL' : 'PASS',
    checked: true,
    root: labelOf(root),
    ticksWaited: CFG.ticks,
    maxAllowed: CFG.maxChurn,
    addedNodes,
    removedNodes,
    elementAddedNodes,
    elementRemovedNodes,
    textAddedNodes,
    textRemovedNodes,
    totalChurn,
    mutationRecords,
    samples,
  };
})()
"""
    )


def build_scroll_stability_probe_js(cfg: RuntimeChecksConfig) -> str:
    """Build async CDP JS expression for UI-T1-SCROLL-STABILITY."""
    probe_cfg = json.dumps({
        "tolerancePx": float(cfg.scroll_tolerance_px),
        "targetPx": int(cfg.scroll_target_px),
        "pollTicks": int(cfg.poll_ticks),
        "tickMs": int(cfg.poll_tick_ms),
        "triggerClick": cfg.poll_trigger_click,
        "triggerExpr": cfg.poll_trigger_expr,
    })
    return (
        "(async () => {\n"
        f"  const CFG = {probe_cfg};\n"
        + _SHARED_RUNTIME_HELPERS_JS
        + r"""
  await nextFrames();

  const cssPathOf = (el) => {
    if (!el || el.nodeType !== 1) return '';
    if (el.id) return '#' + CSS.escape(el.id);
    const parts = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && cur !== document.body && depth < 6) {
      let part = cur.tagName.toLowerCase();
      if (cur.id) {
        parts.unshift('#' + CSS.escape(cur.id));
        break;
      }
      const parent = cur.parentElement;
      if (parent) {
        const siblings = Array.from(parent.children).filter((c) => c.tagName === cur.tagName);
        if (siblings.length > 1) {
          part += `:nth-of-type(${siblings.indexOf(cur) + 1})`;
        }
      }
      parts.unshift(part);
      cur = parent;
      depth++;
    }
    return parts.join(' > ');
  };

  const findScrollableReplacement = (rec) => {
    if (rec.isDocScroller) return document.scrollingElement || document.documentElement;
    if (rec.ref && rec.ref.isConnected) return rec.ref;
    if (rec.scrollKey) {
      const byKey = document.querySelector(`[data-scroll-key="${CSS.escape(rec.scrollKey)}"]`);
      if (byKey) return byKey;
    }
    if (rec.id) {
      const byId = document.getElementById(rec.id);
      if (byId) return byId;
    }
    if (rec.path) {
      try {
        const byPath = document.querySelector(rec.path);
        if (byPath) return byPath;
      } catch (_) {}
    }
    return null;
  };

  const findDetailsReplacement = (rec) => {
    if (rec.ref && rec.ref.isConnected) return rec.ref;
    if (rec.detailKey) {
      const byKey = document.querySelector(`details[data-detail-key="${CSS.escape(rec.detailKey)}"]`);
      if (byKey) return byKey;
    }
    if (rec.dataId) {
      const byDataId = document.querySelector(`details[data-id="${CSS.escape(rec.dataId)}"]`);
      if (byDataId) return byDataId;
    }
    if (rec.id) {
      const byId = document.getElementById(rec.id);
      if (byId && byId.tagName === 'DETAILS') return byId;
    }
    if (rec.summaryText) {
      for (const d of document.querySelectorAll('details')) {
        const s = (d.querySelector('summary')?.textContent || '').trim();
        if (s && s === rec.summaryText) return d;
      }
    }
    return null;
  };

  const findFocusReplacement = (rec) => {
    if (rec.ref && rec.ref.isConnected) return rec.ref;
    if (rec.id) {
      const byId = document.getElementById(rec.id);
      if (byId) return byId;
    }
    if (rec.path) {
      try {
        const byPath = document.querySelector(rec.path);
        if (byPath) return byPath;
      } catch (_) {}
    }
    return null;
  };

  // Discover active modal/dialog surfaces (if open, prioritize inputs/text inside them as well)
  const activeDialogs = Array.from(
    document.querySelectorAll('[role="dialog"], dialog[open], .modal, .drawer, [aria-modal="true"]')
  ).filter((el) => isRenderedElement(el));

  // 1. Discover every visible scrollable container/modal
  const scrollCandidates = [];
  const seenScroll = new Set();
  const tryAddScrollable = (el, isDocScroller = false) => {
    if (!el || seenScroll.has(el)) return;
    if (!isDocScroller && !isRenderedElement(el)) return;
    const cs = getComputedStyle(el);
    const oy = cs.overflowY;
    const maxScroll = Math.max(0, Math.round(el.scrollHeight - el.clientHeight));
    if (maxScroll <= 2) return;
    if (!isDocScroller && oy !== 'auto' && oy !== 'scroll' && oy !== 'overlay') return;
    seenScroll.add(el);
    scrollCandidates.push({
      ref: el,
      isDocScroller,
      id: el.id || '',
      scrollKey: el.getAttribute?.('data-scroll-key') || '',
      path: isDocScroller ? 'html' : cssPathOf(el),
      label: isDocScroller ? 'document.scrollingElement' : labelOf(el),
      origScrollTop: el.scrollTop,
      maxScroll,
      targetScroll: Math.min(CFG.targetPx, maxScroll),
      beforeScrollTop: 0,
    });
  };

  const docEl = document.scrollingElement || document.documentElement;
  if (docEl) {
    const docOy = getComputedStyle(document.body || docEl).overflowY;
    const htmlOy = getComputedStyle(document.documentElement).overflowY;
    if (docOy !== 'hidden' && htmlOy !== 'hidden') {
      tryAddScrollable(docEl, true);
    }
  }
  if (document.body) {
    for (const el of document.body.querySelectorAll('*')) {
      if (el === docEl) continue;
      tryAddScrollable(el, false);
    }
  }

  // 2. Discover visible <details> elements
  const detailsRecords = [];
  if (document.body) {
    for (const d of document.body.querySelectorAll('details')) {
      if (!isRenderedElement(d)) continue;
      detailsRecords.push({
        ref: d,
        id: d.id || '',
        detailKey: d.getAttribute('data-detail-key') || '',
        dataId: d.getAttribute('data-id') || '',
        summaryText: (d.querySelector('summary')?.textContent || '').trim().slice(0, 80),
        label: labelOf(d),
        origOpen: Boolean(d.open),
        beforeOpen: false,
      });
    }
  }

  // 3. Discover best visible editable input (preferring one inside an active modal)
  const INPUT_SEL = 'textarea:not([disabled]):not([readonly]), input:not([disabled]):not([readonly]):not([type="hidden"]):not([type="checkbox"]):not([type="radio"]):not([type="button"]):not([type="submit"]):not([type="reset"]):not([type="file"]):not([type="range"]):not([type="color"])';
  let focusEl = null;
  for (const dlg of activeDialogs) {
    const cand = Array.from(dlg.querySelectorAll(INPUT_SEL)).find((el) => isRenderedElement(el));
    if (cand) { focusEl = cand; break; }
  }
  if (!focusEl && document.body) {
    focusEl = Array.from(document.body.querySelectorAll(INPUT_SEL)).find((el) => isRenderedElement(el)) || null;
  }

  // 4. Discover a visible selectable text node (preferring active modal or scrollable container)
  const SKIP_SEL_TAGS = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'INPUT', 'TEXTAREA', 'SELECT', 'OPTION', 'BUTTON', 'SVG']);
  const findSelectableTextNode = (roots) => {
    for (const root of roots) {
      if (!root) continue;
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const txt = node.nodeValue || '';
        const trimmed = txt.trim();
        if (trimmed.length < 4) continue;
        const parent = node.parentElement;
        if (!parent || SKIP_SEL_TAGS.has(parent.tagName) || parent.closest('button, input, textarea, select, svg')) continue;
        if (!isRenderedElement(parent)) continue;
        const cs = getComputedStyle(parent);
        if (cs.userSelect === 'none' || cs.webkitUserSelect === 'none') continue;
        const startIdx = txt.indexOf(trimmed[0]);
        const endIdx = Math.min(txt.length, startIdx + Math.min(12, trimmed.length));
        if (endIdx - startIdx >= 3) {
          return { node, parent, startIdx, endIdx, label: labelOf(parent) };
        }
      }
    }
    return null;
  };

  const selRoots = [
    ...activeDialogs,
    ...scrollCandidates.filter((s) => !s.isDocScroller).map((s) => s.ref),
    document.body,
  ];
  const textTarget = findSelectableTextNode(selRoots);

  const origActive = document.activeElement;
  const origSelStart = (() => {
    try { return (focusEl && typeof focusEl.selectionStart === 'number') ? focusEl.selectionStart : null; }
    catch (_) { return null; }
  })();
  const origSelEnd = (() => {
    try { return (focusEl && typeof focusEl.selectionEnd === 'number') ? focusEl.selectionEnd : null; }
    catch (_) { return null; }
  })();

  const scrollViolations = [];
  const detailsViolations = [];
  const focusViolations = [];
  const selectionViolations = [];
  let maxScrollDeltaPx = 0;
  let focusChecked = false;
  let selectionChecked = false;

  const checkScrollAndDetails = (phaseTag) => {
    for (const rec of scrollCandidates) {
      if (rec.beforeScrollTop <= 0) continue;
      const live = findScrollableReplacement(rec);
      const detached = !rec.ref.isConnected;
      const afterScrollTop = live ? live.scrollTop : 0;
      const delta = Math.abs(afterScrollTop - rec.beforeScrollTop);
      if (delta > maxScrollDeltaPx) maxScrollDeltaPx = Number(delta.toFixed(2));
      if (delta > CFG.tolerancePx) {
        scrollViolations.push({
          el: rec.label,
          phase: phaseTag,
          beforeScrollTop: Number(rec.beforeScrollTop.toFixed(1)),
          afterScrollTop: Number(afterScrollTop.toFixed(1)),
          deltaPx: Number(delta.toFixed(1)),
          detached,
        });
      }
    }
    for (const rec of detailsRecords) {
      if (!rec.beforeOpen) continue;
      const live = findDetailsReplacement(rec);
      const afterOpen = Boolean(live && live.open);
      if (!afterOpen) {
        detailsViolations.push({
          el: rec.label,
          detailKey: rec.detailKey || rec.dataId || rec.id || '',
          summary: rec.summaryText,
          phase: phaseTag,
          detached: !rec.ref.isConnected,
        });
      }
    }
  };

  try {
    // Open <details> first so expanding them reveals full scrollable height before scrolling.
    // Record baselines synchronously so fast setInterval polls cannot clobber state before baseline capture.
    for (const rec of detailsRecords) {
      if (!rec.ref.open) {
        rec.ref.open = true;
      }
      rec.beforeOpen = Boolean(rec.ref.isConnected && rec.ref.open);
    }

    // Scroll every scrollable container/modal down to min(300, maxScroll)
    for (const rec of scrollCandidates) {
      const liveMax = Math.max(0, Math.round(rec.ref.scrollHeight - rec.ref.clientHeight));
      rec.targetScroll = Math.min(CFG.targetPx, liveMax);
      if (rec.targetScroll > 0) {
        rec.ref.scrollTop = rec.targetScroll;
      }
      rec.beforeScrollTop = rec.ref.scrollTop;
    }

    // Focus input (if present) and capture activeElement + selectionStart synchronously
    let focusRec = null;
    if (focusEl && focusEl.isConnected) {
      focusEl.focus({ preventScroll: true });
      let beforeSelectionStart = null;
      try {
        if (typeof focusEl.selectionStart === 'number') {
          const val = String(focusEl.value || '');
          if (val.length >= 2) {
            const caretPos = Math.min(val.length - 1, Math.max(1, Math.floor(val.length / 2)));
            focusEl.setSelectionRange(caretPos, caretPos);
          }
          beforeSelectionStart = focusEl.selectionStart;
        }
      } catch (_) {
        beforeSelectionStart = null;
      }
      const beforeFocused = document.activeElement === focusEl;
      if (beforeFocused) {
        focusChecked = true;
        focusRec = {
          ref: focusEl,
          id: focusEl.id || '',
          path: cssPathOf(focusEl),
          label: labelOf(focusEl),
          beforeSelectionStart,
        };
      }
    }

    // Yield one task turn after baselines are locked so queued native <details> toggle
    // listeners can register open keys before synthetic poll triggers execute.
    await sleep(0);

    // If there is NO focused input, we can test window.getSelection() in the same 2-tick pass.
    // Otherwise run window.getSelection() in Phase 2 because Chromium clears document selection on focus().
    let beforeSelectionText = '';
    const applyTextSelection = () => {
      const target = textTarget && textTarget.node.isConnected
        ? textTarget
        : findSelectableTextNode(selRoots);
      if (!target) return '';
      try {
        const range = document.createRange();
        range.setStart(target.node, target.startIdx);
        range.setEnd(target.node, target.endIdx);
        const sel = window.getSelection();
        if (!sel) return '';
        sel.removeAllRanges();
        sel.addRange(range);
        const txt = sel.toString();
        return (!sel.isCollapsed && txt.trim().length > 0) ? txt : '';
      } catch (_) {
        return '';
      }
    };

    if (!focusRec && textTarget) {
      beforeSelectionText = applyTextSelection();
      if (beforeSelectionText) selectionChecked = true;
    }

    // Phase 1: Wait across pollTicks live/synthetic telemetry ticks
    for (let i = 0; i < CFG.pollTicks; i++) {
      await runPollTick(i + 1, 'scroll-stability', CFG.triggerClick, CFG.triggerExpr, CFG.tickMs);
    }

    checkScrollAndDetails('phase1');

    if (focusRec) {
      const liveFocus = findFocusReplacement(focusRec);
      const stillActive = Boolean(liveFocus && document.activeElement === liveFocus);
      if (!stillActive) {
        focusViolations.push({
          el: focusRec.label,
          reason: 'active_element_dropped',
          activeAfter: labelOf(document.activeElement),
          detached: !focusRec.ref.isConnected,
        });
      } else if (focusRec.beforeSelectionStart !== null) {
        let afterSelStart = null;
        try {
          afterSelStart = typeof liveFocus.selectionStart === 'number' ? liveFocus.selectionStart : null;
        } catch (_) {
          afterSelStart = null;
        }
        if (afterSelStart !== focusRec.beforeSelectionStart) {
          focusViolations.push({
            el: focusRec.label,
            reason: 'selection_start_dropped',
            beforeSelectionStart: focusRec.beforeSelectionStart,
            afterSelectionStart: afterSelStart,
          });
        }
      }
    }

    if (!focusRec && beforeSelectionText) {
      const sel = window.getSelection();
      const afterText = sel ? sel.toString() : '';
      const wiped = !sel || sel.isCollapsed || sel.rangeCount === 0 || afterText !== beforeSelectionText;
      if (wiped) {
        selectionViolations.push({
          el: textTarget ? textTarget.label : 'document',
          beforeText: beforeSelectionText.slice(0, 32),
          afterText: afterText.slice(0, 32),
          reason: 'window_selection_wiped',
        });
      }
    }

    // Phase 2: Dedicated window.getSelection() preservation check when an input was also focused in Phase 1
    if (focusRec && textTarget) {
      const phase2BeforeText = applyTextSelection();
      if (phase2BeforeText) {
        selectionChecked = true;
        for (let i = 0; i < CFG.pollTicks; i++) {
          await runPollTick(i + 1, 'scroll-stability-selection', CFG.triggerClick, CFG.triggerExpr, CFG.tickMs);
        }
        const sel = window.getSelection();
        const afterText = sel ? sel.toString() : '';
        const wiped = !sel || sel.isCollapsed || sel.rangeCount === 0 || afterText !== phase2BeforeText;
        if (wiped) {
          selectionViolations.push({
            el: textTarget.label,
            beforeText: phase2BeforeText.slice(0, 32),
            afterText: afterText.slice(0, 32),
            reason: 'window_selection_wiped',
          });
        }
      }
    }
  } finally {
    // Restore page state cleanly so subsequent state sweeps remain unaffected
    try { window.getSelection()?.removeAllRanges(); } catch (_) {}
    for (const rec of detailsRecords) {
      try {
        const live = findDetailsReplacement(rec);
        if (live) live.open = rec.origOpen;
      } catch (_) {}
    }
    for (const rec of scrollCandidates) {
      try {
        const live = findScrollableReplacement(rec);
        if (live) live.scrollTop = rec.origScrollTop;
      } catch (_) {}
    }
    try {
      if (focusEl && focusEl.isConnected && origSelStart !== null && origSelEnd !== null) {
        focusEl.setSelectionRange(origSelStart, origSelEnd);
      }
      if (origActive && origActive !== document.body && origActive.isConnected && typeof origActive.focus === 'function') {
        origActive.focus({ preventScroll: true });
      } else if (document.activeElement && document.activeElement !== document.body && typeof document.activeElement.blur === 'function') {
        document.activeElement.blur();
      }
    } catch (_) {}
    await nextFrames();
  }

  const totalViolations =
    scrollViolations.length +
    detailsViolations.length +
    focusViolations.length +
    selectionViolations.length;

  return {
    rule: 'UI-T1-SCROLL-STABILITY',
    verdict: totalViolations > 0 ? 'FAIL' : 'PASS',
    checked: true,
    ticksWaited: CFG.pollTicks,
    tolerancePx: CFG.tolerancePx,
    scrollablesChecked: scrollCandidates.filter((s) => s.beforeScrollTop > 0).length,
    detailsChecked: detailsRecords.filter((d) => d.beforeOpen).length,
    focusChecked,
    selectionChecked,
    maxScrollDeltaPx,
    scrollViolationCount: scrollViolations.length,
    scrollViolations: scrollViolations.slice(0, 8),
    detailsClosedCount: detailsViolations.length,
    detailsViolations: detailsViolations.slice(0, 8),
    focusDropCount: focusViolations.length,
    focusViolations: focusViolations.slice(0, 4),
    selectionWipedCount: selectionViolations.length,
    selectionViolations: selectionViolations.slice(0, 4),
    violationCount: totalViolations,
  };
})()
"""
    )


def build_event_idempotency_probe_js(cfg: RuntimeChecksConfig) -> str:
    """Build async CDP JS expression for UI-T1-EVENT-IDEMPOTENCY."""
    probe_cfg = json.dumps({
        "pasteSelector": cfg.paste_selector,
        "attachmentSelector": cfg.attachment_selector,
        "pasteCleanupExpr": cfg.paste_cleanup_expr,
        "pasteSettleMs": int(cfg.paste_settle_ms),
        "requirePasteHandler": bool(cfg.require_paste_handler),
        "clickSelector": cfg.click_selector,
        "clickEffectExpr": cfg.click_effect_expr,
        "clickSettleMs": int(cfg.click_settle_ms),
        "requireClickHandler": bool(cfg.require_click_handler),
    })
    return (
        "(async () => {\n"
        f"  const CFG = {probe_cfg};\n"
        + _SHARED_RUNTIME_HELPERS_JS
        + r"""
  await nextFrames();
  const spy = window.__uiGateEventSpy || null;
  const violations = [];

  // 1. Audit connected DOM elements / document / window for duplicate identical click/paste listener bindings
  const duplicateBindings = spy ? spy.findDuplicateBindings() : [];
  for (const d of duplicateBindings.slice(0, 8)) {
    violations.push({
      kind: 'duplicate_listener_binding',
      target: d.target,
      eventType: d.eventType,
      count: d.count,
      sig: d.sig,
    });
  }

  // 2. Single synthetic paste probe (1x1 valid PNG in DataTransfer -> populates both items and files)
  const DEFAULT_ATTACH_SEL = '[data-attachment], [data-attachments] > *, .attach-thumb, .attach-item, .attachment-chip, .attachment-item, .attachment-preview';
  const attachSel = CFG.attachmentSelector || DEFAULT_ATTACH_SEL;
  const queryTopAttachments = () => {
    const raw = Array.from(document.querySelectorAll(attachSel));
    return raw.filter((n) => !raw.some((other) => other !== n && other.contains(n)));
  };

  const findPasteTarget = () => {
    if (CFG.pasteSelector) {
      const el = document.querySelector(CFG.pasteSelector);
      return (el && isRenderedElement(el)) ? el : null;
    }
    const candidates = document.querySelectorAll(
      'textarea:not([disabled]):not([readonly]), [contenteditable="true"], input[type="text"]:not([disabled]):not([readonly]), input:not([type]):not([disabled]):not([readonly])'
    );
    for (const el of candidates) {
      if (isRenderedElement(el)) return el;
    }
    return null;
  };

  const pasteResult = {
    checked: false,
    target: '',
    handlersFired: 0,
    sameTargetHandlersFired: 0,
    duplicateSignatureFires: 0,
    attachmentsBefore: 0,
    attachmentsAfter: 0,
    attachmentsAdded: 0,
    cleanedUp: false,
    violations: [],
  };

  const pasteTarget = findPasteTarget();
  if (CFG.pasteSelector && !pasteTarget && CFG.requirePasteHandler) {
    const v = { kind: 'paste_target_missing', selector: CFG.pasteSelector };
    pasteResult.violations.push(v);
    violations.push(v);
  } else if (pasteTarget) {
    pasteResult.checked = true;
    pasteResult.target = labelOf(pasteTarget);

    const beforeNodes = new Set(queryTopAttachments());
    pasteResult.attachmentsBefore = beforeNodes.size;

    const origActive = document.activeElement;
    let marker = null;
    try {
      pasteTarget.focus({ preventScroll: true });
      await nextFrames();

      const pngBytes = new Uint8Array([
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
        0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137, 0, 0,
        0, 13, 73, 68, 65, 84, 120, 156, 99, 96, 0, 0, 0, 2, 0, 1, 226,
        33, 188, 51, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
      ]);
      const file = new File([pngBytes], 'ui-gate-idempotency-probe.png', { type: 'image/png' });
      const dt = new DataTransfer();
      dt.items.add(file);

      const ev = new ClipboardEvent('paste', {
        bubbles: true,
        cancelable: true,
        clipboardData: dt,
      });

      if (spy) {
        marker = spy.beginProbe('paste', pasteTarget);
        ev[marker] = true;
      }

      pasteTarget.dispatchEvent(ev);
      await sleep(CFG.pasteSettleMs);
      await nextFrames();

      const spyRes = spy ? spy.endProbe() : {
        totalInvocations: 0,
        sameTargetInvocations: 0,
        duplicateSignatureFires: 0,
        firedTargets: [],
      };
      marker = null;

      const afterNodes = queryTopAttachments();
      const newNodes = afterNodes.filter((n) => !beforeNodes.has(n));
      pasteResult.attachmentsAfter = afterNodes.length;
      pasteResult.attachmentsAdded = Math.max(0, afterNodes.length - beforeNodes.size);
      pasteResult.handlersFired = spyRes.totalInvocations;
      pasteResult.sameTargetHandlersFired = spyRes.sameTargetInvocations;
      pasteResult.duplicateSignatureFires = spyRes.duplicateSignatureFires;

      const pasteActive = (
        CFG.requirePasteHandler ||
        pasteResult.handlersFired > 0 ||
        pasteResult.attachmentsAdded > 0
      );

      if (pasteActive) {
        if (pasteResult.duplicateSignatureFires > 0) {
          const v = {
            kind: 'duplicate_paste_handler_signature',
            target: pasteResult.target,
            handlersFired: pasteResult.handlersFired,
            duplicateSignatureFires: pasteResult.duplicateSignatureFires,
          };
          pasteResult.violations.push(v);
          violations.push(v);
        }
        if (pasteResult.handlersFired > 1) {
          const v = {
            kind: 'paste_multiple_handlers_fired',
            target: pasteResult.target,
            expected: 1,
            actual: pasteResult.handlersFired,
            firedTargets: spyRes.firedTargets,
          };
          pasteResult.violations.push(v);
          violations.push(v);
        }
        if (pasteResult.attachmentsAdded > 1) {
          const v = {
            kind: 'paste_multiple_attachments',
            target: pasteResult.target,
            expected: 1,
            actual: pasteResult.attachmentsAdded,
          };
          pasteResult.violations.push(v);
          violations.push(v);
        }
        if (CFG.requirePasteHandler) {
          if (pasteResult.handlersFired !== 1 && pasteResult.handlersFired === 0) {
            const v = {
              kind: 'paste_handler_not_fired',
              target: pasteResult.target,
              expected: 1,
              actual: 0,
            };
            pasteResult.violations.push(v);
            violations.push(v);
          }
          if (CFG.attachmentSelector && pasteResult.attachmentsAdded !== 1) {
            const v = {
              kind: 'paste_attachment_count_mismatch',
              target: pasteResult.target,
              expected: 1,
              actual: pasteResult.attachmentsAdded,
            };
            pasteResult.violations.push(v);
            violations.push(v);
          }
        }
      }

      // Clean up synthetic pasted attachments so page stays clean
      if (CFG.pasteCleanupExpr) {
        try {
          const res = (0, eval)(CFG.pasteCleanupExpr);
          if (res && typeof res.then === 'function') await res;
          pasteResult.cleanedUp = true;
        } catch (_) {}
      } else if (newNodes.length > 0) {
        // Click remove buttons from last to first to preserve array indices
        for (let i = newNodes.length - 1; i >= 0; i--) {
          const node = newNodes[i];
          if (!node || !node.isConnected) continue;
          const rmBtn = node.querySelector(
            'button[data-rm-img], button[data-remove], button[aria-label*="remove" i], button[aria-label*="delete" i], button.remove, button.close, button'
          );
          if (rmBtn && typeof rmBtn.click === 'function') {
            rmBtn.click();
            pasteResult.cleanedUp = true;
          }
        }
        await nextFrames();
      }
    } finally {
      if (marker && spy) spy.endProbe();
      try {
        if (origActive && origActive !== document.body && origActive.isConnected && typeof origActive.focus === 'function') {
          origActive.focus({ preventScroll: true });
        } else if (document.activeElement && document.activeElement !== document.body && typeof document.activeElement.blur === 'function') {
          document.activeElement.blur();
        }
      } catch (_) {}
      await nextFrames();
    }
  }

  // 3. Single synthetic click probe (explicit click_selector or opt-in [data-ui-gate-idempotency-click])
  const clickResult = {
    checked: false,
    target: '',
    handlersFired: 0,
    sameTargetHandlersFired: 0,
    duplicateSignatureFires: 0,
    effectBefore: null,
    effectAfter: null,
    effectDelta: null,
    violations: [],
  };

  const clickSel = CFG.clickSelector || '[data-ui-gate-idempotency-click]';
  const clickTarget = (() => {
    const el = document.querySelector(clickSel);
    return (el && isRenderedElement(el)) ? el : null;
  })();

  if (CFG.clickSelector && !clickTarget && CFG.requireClickHandler) {
    const v = { kind: 'click_target_missing', selector: CFG.clickSelector };
    clickResult.violations.push(v);
    violations.push(v);
  } else if (clickTarget) {
    clickResult.checked = true;
    clickResult.target = labelOf(clickTarget);
    let marker = null;
    try {
      if (CFG.clickEffectExpr) {
        clickResult.effectBefore = (0, eval)(CFG.clickEffectExpr);
      }
      const ev = new MouseEvent('click', { bubbles: true, cancelable: true, view: window });
      if (spy) {
        marker = spy.beginProbe('click', clickTarget);
        ev[marker] = true;
      }
      clickTarget.dispatchEvent(ev);
      await sleep(CFG.clickSettleMs);
      await nextFrames();

      const spyRes = spy ? spy.endProbe() : {
        totalInvocations: 0,
        sameTargetInvocations: 0,
        duplicateSignatureFires: 0,
        firedTargets: [],
      };
      marker = null;

      clickResult.handlersFired = spyRes.totalInvocations;
      clickResult.sameTargetHandlersFired = spyRes.sameTargetInvocations;
      clickResult.duplicateSignatureFires = spyRes.duplicateSignatureFires;

      if (CFG.clickEffectExpr) {
        clickResult.effectAfter = (0, eval)(CFG.clickEffectExpr);
        if (typeof clickResult.effectBefore === 'number' && typeof clickResult.effectAfter === 'number') {
          clickResult.effectDelta = clickResult.effectAfter - clickResult.effectBefore;
        }
      }

      if (clickResult.duplicateSignatureFires > 0) {
        const v = {
          kind: 'duplicate_click_handler_signature',
          target: clickResult.target,
          handlersFired: clickResult.handlersFired,
          duplicateSignatureFires: clickResult.duplicateSignatureFires,
        };
        clickResult.violations.push(v);
        violations.push(v);
      }
      if (clickResult.handlersFired !== 1) {
        const v = {
          kind: 'click_handler_count_mismatch',
          target: clickResult.target,
          expected: 1,
          actual: clickResult.handlersFired,
          firedTargets: spyRes.firedTargets,
        };
        clickResult.violations.push(v);
        violations.push(v);
      }
      if (clickResult.effectDelta !== null && clickResult.effectDelta !== 1) {
        const v = {
          kind: 'click_effect_delta_mismatch',
          target: clickResult.target,
          expected: 1,
          actual: clickResult.effectDelta,
        };
        clickResult.violations.push(v);
        violations.push(v);
      }
    } finally {
      if (marker && spy) spy.endProbe();
    }
  }

  return {
    rule: 'UI-T1-EVENT-IDEMPOTENCY',
    verdict: violations.length > 0 ? 'FAIL' : 'PASS',
    checked: true,
    duplicateBindingCount: duplicateBindings.length,
    duplicateBindings: duplicateBindings.slice(0, 8),
    paste: pasteResult,
    click: clickResult,
    violationCount: violations.length,
    violations: violations.slice(0, 12),
  };
})()
"""
    )


def summarize_runtime_metrics(runtime_results: dict[str, Any]) -> dict[str, Any]:
    """Flatten structured runtime invariant results into top-level Tier-1 DOM metric keys."""
    out: dict[str, Any] = {
        "runtimeInvariants": runtime_results,
        "runtimeRules": {
            rule: str((runtime_results.get(rule) or {}).get("verdict") or "SKIP")
            for rule in ALL_RUNTIME_RULES
        },
    }

    scroll = runtime_results.get(RULE_SCROLL_STABILITY)
    if isinstance(scroll, dict):
        out["scrollStabilityChecked"] = bool(scroll.get("checked", True))
        out["scrollStabilityViolationCount"] = int(scroll.get("violationCount", 0) or 0)
        out["maxScrollDeltaPx"] = float(scroll.get("maxScrollDeltaPx", 0.0) or 0.0)
        out["detailsClosedCount"] = int(scroll.get("detailsClosedCount", 0) or 0)
        out["focusDropCount"] = int(scroll.get("focusDropCount", 0) or 0)
        out["selectionWipedCount"] = int(scroll.get("selectionWipedCount", 0) or 0)

    churn = runtime_results.get(RULE_DOM_CHURN)
    if isinstance(churn, dict):
        out["domChurnChecked"] = bool(churn.get("checked", True))
        out["domChurnAddedNodes"] = int(churn.get("addedNodes", 0) or 0)
        out["domChurnRemovedNodes"] = int(churn.get("removedNodes", 0) or 0)
        out["domChurnTotal"] = int(churn.get("totalChurn", 0) or 0)

    idemp = runtime_results.get(RULE_EVENT_IDEMPOTENCY)
    if isinstance(idemp, dict):
        paste = idemp.get("paste") or {}
        click = idemp.get("click") or {}
        out["eventIdempotencyChecked"] = bool(idemp.get("checked", True))
        out["eventIdempotencyViolationCount"] = int(idemp.get("violationCount", 0) or 0)
        out["duplicateListenerBindingCount"] = int(idemp.get("duplicateBindingCount", 0) or 0)
        out["pasteHandlersFired"] = int(paste.get("handlersFired", 0) or 0)
        out["pasteAttachmentsAdded"] = int(paste.get("attachmentsAdded", 0) or 0)
        out["clickHandlersFired"] = int(click.get("handlersFired", 0) or 0)

    return out


def evaluate_runtime_invariants(
    dom_metrics: dict[str, Any],
    *,
    max_dom_churn: int = 0,
    scroll_tolerance_px: float = 2.0,
) -> tuple[bool, list[str], dict[str, str]]:
    """Evaluate captured Tier-1 runtime invariants and return (hard_fail, findings, rule_verdicts)."""
    hard_fail = False
    findings: list[str] = []
    rt = dom_metrics.get("runtimeInvariants")
    rt_map: dict[str, Any] = rt if isinstance(rt, dict) else {}
    rule_verdicts: dict[str, str] = {}

    # 1. UI-T1-SCROLL-STABILITY
    scroll = rt_map.get(RULE_SCROLL_STABILITY)
    if isinstance(scroll, dict):
        scroll_viols = list(scroll.get("scrollViolations") or [])
        details_viols = list(scroll.get("detailsViolations") or [])
        focus_viols = list(scroll.get("focusViolations") or [])
        sel_viols = list(scroll.get("selectionViolations") or [])
        v_count = int(scroll.get("violationCount", 0) or 0)
        max_delta = float(scroll.get("maxScrollDeltaPx", 0.0) or 0.0)
        tol = float(scroll.get("tolerancePx", scroll_tolerance_px) or scroll_tolerance_px)
        failed = (
            v_count > 0
            or bool(scroll_viols)
            or bool(details_viols)
            or bool(focus_viols)
            or bool(sel_viols)
            or max_delta > tol
            or str(scroll.get("verdict") or "").upper() == "FAIL"
        )
        rule_verdicts[RULE_SCROLL_STABILITY] = "FAIL" if failed else "PASS"
        if failed:
            hard_fail = True
            parts: list[str] = []
            if scroll_viols or max_delta > tol:
                preview = ", ".join(
                    f"{v.get('el', '?')}({v.get('beforeScrollTop', '?')}->{v.get('afterScrollTop', '?')}px,Δ={v.get('deltaPx', '?')}px)"
                    for v in scroll_viols[:3]
                    if isinstance(v, dict)
                )
                parts.append(f"scroll drift >{tol:g}px ({preview or f'maxΔ={max_delta:.1f}px'})")
            if details_viols:
                preview = ", ".join(
                    str(v.get("el") or v.get("summary") or "details")
                    for v in details_viols[:3]
                    if isinstance(v, dict)
                )
                parts.append(f"{len(details_viols)} open <details> closed ({preview})")
            if focus_viols:
                preview = ", ".join(
                    f"{v.get('el', '?')}:{v.get('reason', 'dropped')}"
                    for v in focus_viols[:2]
                    if isinstance(v, dict)
                )
                parts.append(f"focus/caret lost ({preview})")
            if sel_viols:
                parts.append(f"active window.getSelection() wiped ({len(sel_viols)})")
            findings.append(f"[{RULE_SCROLL_STABILITY}] " + "; ".join(parts or ["runtime stability invariant failed"]))
    elif (
        int(dom_metrics.get("scrollStabilityViolationCount", 0) or 0) > 0
        or int(dom_metrics.get("detailsClosedCount", 0) or 0) > 0
        or int(dom_metrics.get("focusDropCount", 0) or 0) > 0
        or int(dom_metrics.get("selectionWipedCount", 0) or 0) > 0
    ):
        hard_fail = True
        rule_verdicts[RULE_SCROLL_STABILITY] = "FAIL"
        findings.append(
            f"[{RULE_SCROLL_STABILITY}] stability violations="
            f"{dom_metrics.get('scrollStabilityViolationCount', 0)} "
            f"(maxScrollDeltaPx={dom_metrics.get('maxScrollDeltaPx', 0)}, "
            f"detailsClosed={dom_metrics.get('detailsClosedCount', 0)}, "
            f"focusDropped={dom_metrics.get('focusDropCount', 0)}, "
            f"selectionWiped={dom_metrics.get('selectionWipedCount', 0)})"
        )
    else:
        rule_verdicts[RULE_SCROLL_STABILITY] = "SKIP"

    # 2. UI-T1-DOM-CHURN
    churn = rt_map.get(RULE_DOM_CHURN)
    if isinstance(churn, dict):
        added = int(churn.get("addedNodes", 0) or 0)
        removed = int(churn.get("removedNodes", 0) or 0)
        allowed = int(churn.get("maxAllowed", max_dom_churn) if churn.get("maxAllowed") is not None else max_dom_churn)
        failed = added > allowed or removed > allowed or str(churn.get("verdict") or "").upper() == "FAIL"
        rule_verdicts[RULE_DOM_CHURN] = "FAIL" if failed else "PASS"
        if failed:
            hard_fail = True
            preview = ", ".join(
                f"{s.get('target', '?')}(+{s.get('added', 0)}/-{s.get('removed', 0)})"
                for s in (churn.get("samples") or [])[:3]
                if isinstance(s, dict)
            )
            detail = f": {preview}" if preview else ""
            findings.append(
                f"[{RULE_DOM_CHURN}] unchanged poll cycle mutated DOM childList "
                f"(+{added} inserted, -{removed} removed; limit={allowed}){detail}"
            )
    elif (
        int(dom_metrics.get("domChurnAddedNodes", 0) or 0) > max_dom_churn
        or int(dom_metrics.get("domChurnRemovedNodes", 0) or 0) > max_dom_churn
    ):
        hard_fail = True
        rule_verdicts[RULE_DOM_CHURN] = "FAIL"
        findings.append(
            f"[{RULE_DOM_CHURN}] unchanged poll cycle mutated DOM childList "
            f"(+{dom_metrics.get('domChurnAddedNodes', 0)}/-{dom_metrics.get('domChurnRemovedNodes', 0)})"
        )
    else:
        rule_verdicts[RULE_DOM_CHURN] = "SKIP"

    # 3. UI-T1-EVENT-IDEMPOTENCY
    idemp = rt_map.get(RULE_EVENT_IDEMPOTENCY)
    if isinstance(idemp, dict):
        viols = list(idemp.get("violations") or [])
        v_count = int(idemp.get("violationCount", 0) or 0)
        dupe_bindings = int(idemp.get("duplicateBindingCount", 0) or 0)
        failed = (
            v_count > 0
            or bool(viols)
            or dupe_bindings > 0
            or str(idemp.get("verdict") or "").upper() == "FAIL"
        )
        rule_verdicts[RULE_EVENT_IDEMPOTENCY] = "FAIL" if failed else "PASS"
        if failed:
            hard_fail = True
            preview_parts: list[str] = []
            for v in viols[:4]:
                if not isinstance(v, dict):
                    continue
                kind = v.get("kind", "violation")
                tgt = v.get("target") or v.get("selector") or "?"
                if "actual" in v:
                    preview_parts.append(f"{kind}@{tgt}(expected={v.get('expected', 1)},actual={v.get('actual')})")
                elif "count" in v:
                    preview_parts.append(f"{kind}@{tgt}({v.get('eventType', '?')}x{v.get('count')})")
                else:
                    preview_parts.append(f"{kind}@{tgt}")
            detail = ": " + ", ".join(preview_parts) if preview_parts else ""
            findings.append(
                f"[{RULE_EVENT_IDEMPOTENCY}] event idempotency violation(s) "
                f"(count={max(v_count, len(viols), dupe_bindings)}){detail}"
            )
    elif (
        int(dom_metrics.get("eventIdempotencyViolationCount", 0) or 0) > 0
        or int(dom_metrics.get("duplicateListenerBindingCount", 0) or 0) > 0
    ):
        hard_fail = True
        rule_verdicts[RULE_EVENT_IDEMPOTENCY] = "FAIL"
        findings.append(
            f"[{RULE_EVENT_IDEMPOTENCY}] event idempotency violation(s) "
            f"(violations={dom_metrics.get('eventIdempotencyViolationCount', 0)}, "
            f"duplicateBindings={dom_metrics.get('duplicateListenerBindingCount', 0)})"
        )
    else:
        rule_verdicts[RULE_EVENT_IDEMPOTENCY] = "SKIP"

    return hard_fail, findings, rule_verdicts
