"""Small browser-side effects: mouse parallax and the sliding navigation indicator.

Both are progressive enhancements. They switch themselves off for touch devices, narrow
screens and ``prefers-reduced-motion``, and the page works without them.
"""

import streamlit as st

SCRIPT = r"""
(function () {
  if (window.__marginaliaFx) return;
  window.__marginaliaFx = true;
  var root = document.documentElement;
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  var coarse = window.matchMedia('(hover: none), (pointer: coarse)');
  var narrow = window.matchMedia('(max-width: 900px)');
  var enabled = function () { return !reduce.matches && !coarse.matches && !narrow.matches; };

  function reset() { root.style.setProperty('--sx', 0); root.style.setProperty('--sy', 0); }
  var frame = 0, nx = 0, ny = 0;
  window.addEventListener('mousemove', function (e) {
    if (!enabled()) return;
    nx = (e.clientX / window.innerWidth - 0.5) * 2;
    ny = (e.clientY / window.innerHeight - 0.5) * 2;
    if (frame) return;
    frame = requestAnimationFrame(function () {
      frame = 0;
      root.style.setProperty('--sx', nx.toFixed(3));
      root.style.setProperty('--sy', ny.toFixed(3));
    });
  }, { passive: true });
  document.addEventListener('mouseleave', reset);
  [reduce, coarse, narrow].forEach(function (m) { m.addEventListener('change', reset); });

  var timer = 0;
  function placeIndicator() {
    var group = document.querySelector('.st-key-topbar [data-testid="stButtonGroup"]');
    if (!group) return;
    var active = group.querySelector('button[aria-checked="true"]');
    var bar = group.querySelector('.nav-indicator');
    if (!bar) {
      bar = document.createElement('span');
      bar.className = 'nav-indicator';
      bar.setAttribute('aria-hidden', 'true');
      group.appendChild(bar);
    }
    if (!active) { bar.style.opacity = 0; return; }
    var g = group.getBoundingClientRect(), a = active.getBoundingClientRect();
    bar.style.opacity = 1;
    bar.style.width = a.width + 'px';
    bar.style.height = a.height + 'px';
    bar.style.transform = 'translate(' + (a.left - g.left - group.clientLeft + group.scrollLeft) + 'px,' +
                          (a.top - g.top - group.clientTop) + 'px)';
    root.classList.add('fx-nav');
  }
  // Streamlit scrolls chat apps to the bottom as content renders. While the empty state (hero) is
  // showing, keep the page at the top, until the person scrolls, taps or types.
  var userMoved = false;
  ['wheel', 'touchstart', 'keydown', 'mousedown'].forEach(function (name) {
    window.addEventListener(name, function () { userMoved = true; }, { passive: true, capture: true });
  });
  setInterval(function () {
    if (!document.querySelector('.hero')) { userMoved = false; return; }
    if (userMoved) return;
    var scroller = document.querySelector('[data-testid="stAppScrollToBottomContainer"]');
    if (scroller && scroller.scrollTop > 0) scroller.scrollTop = 0;
  }, 100);
  function schedule() { clearTimeout(timer); timer = setTimeout(placeIndicator, 60); }
  new MutationObserver(schedule).observe(document.body, {
    subtree: true, childList: true, attributes: true, attributeFilter: ['aria-checked']
  });
  window.addEventListener('resize', schedule);
  schedule();
})();
"""


def inject_effects() -> None:
    st.html(f"<script>{SCRIPT}</script>", unsafe_allow_javascript=True)
