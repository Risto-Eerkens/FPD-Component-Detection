// Notifications: the panel hangs under the bell
(function () {
  function box() { return document.getElementById("notifbox"); }
  function close() { var b = box(); if (b) b.innerHTML = ""; }
  document.addEventListener("htmx:beforeRequest", function (e) {
    var b = box();
    if (e.target.classList && e.target.classList.contains("bell") && b && b.firstElementChild) { e.preventDefault(); close(); }
  });
  document.addEventListener("click", function (e) {
    var b = box();
    if (b && b.firstElementChild && !b.contains(e.target) && !(e.target.closest && e.target.closest("#notifbell"))) close();
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
})();
