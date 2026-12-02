// Keeps the admin session open while the person is really using the page
(function () {
  var active = false;
  ["mousemove", "mousedown", "keydown", "wheel", "scroll", "touchstart"].forEach(function (e) {
    window.addEventListener(e, function () { active = true; }, { passive: true, capture: true });
  });
  setInterval(function () {
    if (!active || document.hidden) return;
    active = false;
    fetch("/admin/part/keepalive", { credentials: "same-origin", cache: "no-store" }).catch(function () {});
  }, 30000);
})();
