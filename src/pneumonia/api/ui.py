"""The browser page served at "/": pick a chest X-ray, see the prediction and the GradCAM heatmap.

It is one self-contained HTML string (no external fonts, scripts or CDNs), so the uploaded image
never leaves your machine. All text coming from the server is inserted with `textContent`, never
as HTML.
"""

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pneumonia detection from chest X-rays</title>
<style>
  :root {
    --bg: #f6f7f9; --card: #ffffff; --text: #1c2430; --muted: #5d6b7e; --line: #dde2ea;
    --accent: #2457c5; --ok: #1d7a46; --ok-bg: #e5f5ec; --warn: #b3261e; --warn-bg: #fdebea;
    --note-bg: #fff6df; --note-line: #ecd48a; --track: #e6eaf0;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #12171f; --card: #1a212c; --text: #e6ebf2; --muted: #9aa8bb; --line: #2c3645;
      --accent: #7aa2ff; --ok: #5fd08d; --ok-bg: #16301f; --warn: #ff8a80; --warn-bg: #3a1c1a;
      --note-bg: #332b12; --note-line: #6b5a1d; --track: #2a3342;
    }
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 960px; margin: 0 auto; padding: 28px 18px 48px; }
  h1 { font-size: 1.6rem; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 18px; }
  .note { background: var(--note-bg); border: 1px solid var(--note-line); border-radius: 10px;
          padding: 10px 14px; margin-bottom: 18px; font-size: .95rem; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px; }
  .drop { display: block; text-align: center; border: 2px dashed var(--line); border-radius: 12px;
          padding: 34px 16px; cursor: pointer; background: var(--card); }
  .drop:hover, .drop.over, .drop:focus-within { border-color: var(--accent); }
  .drop strong { color: var(--accent); }
  .drop small { display: block; color: var(--muted); margin-top: 6px; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
  #status { margin: 14px 2px; min-height: 1.5em; color: var(--muted); }
  #status.error { color: var(--warn); font-weight: 600; }
  .results { display: none; gap: 16px; }
  .results.show { display: grid; }
  .images { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 640px) { .images { grid-template-columns: 1fr; } }
  figure { margin: 0; }
  figcaption { font-weight: 600; margin-bottom: 8px; }
  .frame { aspect-ratio: 1 / 1; background: var(--track); border-radius: 8px; overflow: hidden;
           display: grid; place-items: center; }
  .frame img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .frame span { color: var(--muted); font-size: .9rem; padding: 8px; text-align: center; }
  .legend { margin-top: 10px; font-size: .85rem; color: var(--muted); }
  .legend .bar { height: 10px; border-radius: 5px; margin: 4px 0;
    background: linear-gradient(90deg, #00007f, #0000ff, #00ffff, #ffff00, #ff0000, #7f0000); }
  .legend .ends { display: flex; justify-content: space-between; }
  .verdict { display: inline-block; font-weight: 700; padding: 4px 12px; border-radius: 999px; }
  .verdict.normal { background: var(--ok-bg); color: var(--ok); }
  .verdict.pneumonia { background: var(--warn-bg); color: var(--warn); }
  .meter { position: relative; height: 14px; background: var(--track); border-radius: 7px; margin: 14px 0 4px; }
  .meter .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 7px; background: var(--accent); }
  .meter .tick { position: absolute; top: -5px; bottom: -5px; width: 2px; background: var(--text); }
  .scale { display: flex; justify-content: space-between; font-size: .8rem; color: var(--muted); }
  dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 14px; margin: 14px 0 0; }
  dt { color: var(--muted); } dd { margin: 0; font-variant-numeric: tabular-nums; }
  .how { color: var(--muted); font-size: .9rem; margin-top: 14px; }
  footer { color: var(--muted); font-size: .85rem; margin-top: 24px; }
  a { color: var(--accent); }
</style>
</head>
<body>
<main>
  <h1>Pneumonia detection from chest X-rays</h1>
  <p class="sub">Upload a chest X-ray to see the model's prediction and where it looked.</p>
  <div class="note" role="note"><strong>Research prototype, not a medical device.</strong>
    Do not use it to diagnose or treat patients. Results must be reviewed by a qualified clinician.</div>

  <label class="drop" id="drop">
    <input class="sr" id="file" type="file" accept="image/png,image/jpeg">
    <strong>Choose an X-ray</strong> or drag it here
    <small>JPEG or PNG. The image is sent only to this local service.</small>
  </label>
  <div id="status" role="status" aria-live="polite"></div>

  <section class="results" id="results" aria-label="Results">
    <div class="card images">
      <figure>
        <figcaption>Your image</figcaption>
        <div class="frame"><img id="orig" alt="The uploaded chest X-ray"></div>
      </figure>
      <figure>
        <figcaption>Where the model looked (Grad-CAM)</figcaption>
        <div class="frame"><img id="heat" alt="Grad-CAM heatmap over the X-ray" hidden><span id="heatNote">Computing heatmap…</span></div>
        <div class="legend">
          <div class="bar" aria-hidden="true"></div>
          <div class="ends"><span>less influence</span><span>more influence</span></div>
          Relative to this image only. It is <em>not</em> a probability.
        </div>
      </figure>
    </div>

    <div class="card" aria-live="polite">
      <span class="verdict" id="verdict"></span>
      <div class="meter" aria-hidden="true"><div class="fill" id="fill"></div><div class="tick" id="tick"></div></div>
      <div class="scale" aria-hidden="true"><span>0</span><span>probability of pneumonia</span><span>1</span></div>
      <dl>
        <dt>Probability</dt><dd id="prob"></dd>
        <dt>Decision threshold</dt><dd id="thr"></dd>
        <dt>Model</dt><dd id="arch"></dd>
      </dl>
      <p class="how">The bar shows the model's probability of pneumonia; the vertical line is the decision
        threshold tuned on the validation set. At or above the line the result is Pneumonia.
        Red areas on the heatmap show where the image pushed the score toward pneumonia, scaled
        within each image, so a Normal image can still show some red. Check that the model looks at
        the lungs and not at corners, text or markers.</p>
    </div>
  </section>

  <footer>
    <span id="modelState"></span>
    <a href="/docs">API documentation</a> &middot; <a href="/model">Model details</a> &middot; <a href="/health">Health</a>
  </footer>
</main>

<script>
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var urls = [];
  var runId = 0;

  function setStatus(text, isError) {
    var s = $("status");
    s.textContent = text || "";
    s.className = isError ? "error" : "";
  }

  function freshUrl(blob) {
    var u = URL.createObjectURL(blob);
    urls.push(u);
    return u;
  }

  function clearUrls() {
    urls.forEach(function (u) { URL.revokeObjectURL(u); });
    urls = [];
  }

  function errorText(response) {
    return response.json().then(function (body) {
      var d = body && body.detail;
      if (typeof d === "string") return d;
      if (Array.isArray(d) && d.length) return "Invalid request: " + d.map(function (e) { return e.msg; }).join("; ");
      return "Request failed (" + response.status + ").";
    }, function () { return "Request failed (" + response.status + ")."; });
  }

  function post(path, file) {
    var fd = new FormData();
    fd.append("file", file);
    return fetch(path, { method: "POST", body: fd });
  }

  function render(data) {
    var isPneu = data.prediction === "Pneumonia";
    var v = $("verdict");
    v.textContent = data.prediction;
    v.className = "verdict " + (isPneu ? "pneumonia" : "normal");
    $("fill").style.width = (data.probability * 100).toFixed(1) + "%";
    $("tick").style.left = "calc(" + (data.threshold * 100).toFixed(1) + "% - 1px)";
    $("prob").textContent = data.probability.toFixed(4) + " (" + (data.probability * 100).toFixed(1) + "%)";
    $("thr").textContent = data.threshold.toFixed(4);
    $("arch").textContent = data.architecture;
  }

  function analyse(file) {
    var mine = ++runId;
    if (!file) return;
    if (!/^image\/(png|jpeg)$/.test(file.type)) {
      setStatus("Please choose a JPEG or PNG image.", true);
      return;
    }
    clearUrls();
    $("results").classList.remove("show");
    $("orig").src = freshUrl(file);
    $("heat").hidden = true;
    $("heat").removeAttribute("src");
    $("heatNote").hidden = false;
    $("heatNote").textContent = "Computing heatmap…";
    setStatus("Analysing…");

    post("/predict", file).then(function (r) {
      if (!r.ok) return errorText(r).then(function (m) { throw new Error(m); });
      return r.json();
    }).then(function (data) {
      if (mine !== runId) return;
      render(data);
      $("results").classList.add("show");
      setStatus("");
      return post("/explain", file).then(function (r) {
        if (!r.ok) return errorText(r).then(function (m) { throw new Error(m); });
        return r.blob();
      }).then(function (blob) {
        if (mine !== runId) return;
        $("heat").src = freshUrl(blob);
        $("heat").hidden = false;
        $("heatNote").hidden = true;
      }).catch(function (err) {
        if (mine !== runId) return;
        $("heatNote").textContent = "Heatmap unavailable: " + err.message;
      });
    }).catch(function (err) {
      if (mine !== runId) return;
      setStatus(err.message, true);
    });
  }

  var drop = $("drop");
  $("file").addEventListener("change", function (e) { analyse(e.target.files[0]); });
  ["dragenter", "dragover"].forEach(function (n) {
    drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.add("over"); });
  });
  ["dragleave", "drop"].forEach(function (n) {
    drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.remove("over"); });
  });
  drop.addEventListener("drop", function (e) {
    var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) analyse(f);
  });

  fetch("/health").then(function (r) { return r.json(); }).then(function (h) {
    $("modelState").textContent = h.model_loaded
      ? "Model loaded: " + h.architecture + ". "
      : "No trained model is loaded yet, so predictions will not work. ";
    if (!h.model_loaded) setStatus("No trained model found. Train one first, then restart the service.", true);
  }).catch(function () {});
})();
</script>
</body>
</html>
"""
