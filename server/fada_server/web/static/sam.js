// Edit profile, SAM card
(function () {
  function sync() {
    var hw = document.getElementById("sam-gpu"), model = document.getElementById("sam-model");
    if (!hw || !model) return;
    var opt = hw.options[hw.selectedIndex], nofit = (opt.getAttribute("data-nofit") || "").split(","), est = {};
    (opt.getAttribute("data-est") || "").split(",").forEach(function (p) { var kv = p.split(":"); if (kv[0] && kv[1]) est[kv[0]] = kv[1]; });
    Array.prototype.forEach.call(model.options, function (o) {
      if (!o.value) return;
      var bad = nofit.indexOf(o.value) >= 0;
      o.disabled = bad;
      o.textContent = o.getAttribute("data-name") + (bad ? " - does not fit in this GPU" : est[o.value] ? " - about " + est[o.value] + " s per photo" : "");
      if (bad && o.selected) model.value = "";
    });
  }
  document.addEventListener("change", function (e) { if (e.target && e.target.id === "sam-gpu") sync(); });
  document.addEventListener("htmx:afterSwap", sync);
  sync();
})();
