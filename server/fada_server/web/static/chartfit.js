// Keeps the axis labels of the bar charts at a fixed screen size: the SVG scales with the card width (viewBox),
(function () {
  function fit() {
    document.querySelectorAll("svg.chart").forEach(function (s) {
      var vb = s.viewBox && s.viewBox.baseVal, w = s.clientWidth;
      if (vb && vb.width && w) s.style.setProperty("--k", vb.width / w);
    });
  }
  window.addEventListener("load", fit);
  window.addEventListener("resize", fit);
  document.addEventListener("htmx:afterSettle", fit);
  fit();
})();
