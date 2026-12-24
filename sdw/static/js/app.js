(function () {
  "use strict";

  // CSP forbids inline style attributes, so bar widths / marker positions are
  // declared as data-* attributes and applied here through the CSSOM.
  function applyData(root) {
    (root || document).querySelectorAll("[data-width]").forEach(function (el) {
      el.style.width = Math.max(0, Math.min(100, parseFloat(el.dataset.width) || 0)) + "%";
    });
    (root || document).querySelectorAll("[data-left]").forEach(function (el) {
      el.style.left = Math.max(0, Math.min(100, parseFloat(el.dataset.left) || 0)) + "%";
    });
  }
  applyData();

  // Confirmation prompts for destructive forms.
  document.querySelectorAll("form[data-confirm]").forEach(function (f) {
    f.addEventListener("submit", function (e) {
      if (!window.confirm(f.dataset.confirm)) e.preventDefault();
    });
  });

  // ---- scan form: General / Custom toggle and per-category select-all ----
  var modeInputs = document.querySelectorAll("input[name=mode]");
  var panel = document.getElementById("custom-panel");
  function syncMode() {
    var custom = document.querySelector("input[name=mode]:checked");
    var isCustom = custom && custom.value === "CUSTOM";
    if (panel) panel.hidden = !isCustom;
    document.querySelectorAll(".mode").forEach(function (m) {
      var inp = m.querySelector("input");
      m.classList.toggle("sel", !!(inp && inp.checked));
    });
  }
  modeInputs.forEach(function (i) { i.addEventListener("change", syncMode); });
  syncMode();

  // Corpus vs live scan: show only the relevant source panel.
  var typeInputs = document.querySelectorAll("input[name=scan_type]");
  var livePanel = document.getElementById("live-panel");
  var scopeCard = document.getElementById("scope-card");
  function syncType() {
    var t = document.querySelector("input[name=scan_type]:checked");
    var live = t && t.value === "live";
    if (livePanel) livePanel.hidden = !live;
    if (scopeCard) scopeCard.hidden = !!live;
    document.querySelectorAll(".mode").forEach(function (m) {
      var inp = m.querySelector("input");
      if (inp && inp.name === "scan_type") m.classList.toggle("sel", inp.checked);
    });
  }
  typeInputs.forEach(function (i) { i.addEventListener("change", syncType); });
  syncType();

  document.querySelectorAll("[data-cat-toggle]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var cat = btn.dataset.catToggle;
      var boxes = document.querySelectorAll('input[data-cat="' + cat + '"]');
      var all = Array.prototype.every.call(boxes, function (b) { return b.checked; });
      boxes.forEach(function (b) { b.checked = !all; });
    });
  });

  // ---- live scan progress ------------------------------------------------
  var box = document.getElementById("progress-box");
  if (box) {
    var url = box.dataset.url;
    var bar = document.getElementById("pbar");
    var txt = document.getElementById("ptext");
    var ranksEl = document.getElementById("pranks");
    var errEl = document.getElementById("perr");
    var timer = null;

    function render(d) {
      var pct = d.percent || 0;
      bar.style.width = pct + "%";
      txt.textContent = (d.done || 0) + " / " + (d.total || 0) +
        " candidates  -  " + pct.toFixed(1) + "%  -  " + (d.elapsed_s || 0) + " s" +
        (d.phase && !d.total ? "  -  " + d.phase : "");
      if (d.ranks && d.ranks.length) {
        ranksEl.innerHTML = "";
        d.ranks.forEach(function (r) {
          var row = document.createElement("div");
          row.className = "row";
          var p = r.total ? (100 * r.done / r.total) : 0;
          row.innerHTML = '<span class="mono w64">rank ' + r.rank +
            '</span><div class="bar flex1"><i></i></div>' +
            '<span class="small muted w150">' + r.done + "/" + r.total +
            " " + (r.phase || "") + "</span>";
          row.querySelector("i").style.width = p + "%";
          ranksEl.appendChild(row);
        });
      }
    }
    function tick() {
      fetch(url, { headers: { Accept: "application/json" }, credentials: "same-origin" })
        .then(function (r) { return r.json(); })
        .then(function (d) {
          render(d);
          if (d.status === "COMPLETE") { clearInterval(timer); window.location.reload(); }
          else if (d.status === "FAILED") {
            clearInterval(timer);
            errEl.hidden = false;
            errEl.textContent = "The scan failed: " + (d.error || "unknown error");
          }
        })
        .catch(function () { /* transient; keep polling */ });
    }
    timer = setInterval(tick, 700);
    tick();
  }
})();
