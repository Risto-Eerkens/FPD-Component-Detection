// Users page
(function () {
  var role = document.getElementById("n-role"), box = document.getElementById("n-temp-box"), temp = document.getElementById("n-temp"), btn = document.getElementById("n-create");
  if (!role || !box) return;
  function sync() {
    var st = role.value === "station";
    box.hidden = st; temp.required = !st; temp.disabled = st;
    if (btn) btn.textContent = st ? "Add station" : "Create";
  }
  role.addEventListener("change", sync); sync();
})();
// "Download token file": the file is made here from the page, the server keeps no copy
(function () {
  var b = document.getElementById("tok-file");
  if (!b) return;
  b.addEventListener("click", function () {
    var a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([b.getAttribute("data-file")], { type: "application/octet-stream" }));
    a.download = b.getAttribute("data-name"); document.body.appendChild(a); a.click(); a.remove();
    b.textContent = "Downloaded";
  });
})();
// "Generate" in a notification
(function () {
  var nid = document.querySelector('#frmNew input[name="nid"], form[action="/admin/users/create"] input[name="nid"]'), name = document.getElementById("n-name");
  if (!nid || !name) return;
  name.scrollIntoView({ block: "center" }); name.focus(); name.select();
})();
