const $ = (s) => document.querySelector(s);
const KEY = "bigmart_api_base";
const getBase = () => localStorage.getItem(KEY) || "";
const setBase = (v) => localStorage.setItem(KEY, v);

window.addEventListener("DOMContentLoaded", () => {
  $("#apiBase").value = getBase();
  $("#btnSave").onclick = () => { setBase($("#apiBase").value.trim()); alert("Saved."); };
  $("#btnHealth").onclick = onHealth;
  $("#btnPredict").onclick = onPredict;
});

async function onHealth() {
  const api = getBase();
  if (!api) return $("#health").textContent = "Set API Base URL first.";
  $("#health").textContent = "Checking...";
  try {
    const r = await fetch(`${api}/health`);
    const j = await r.json();
    $("#health").textContent = JSON.stringify(j);
  } catch (e) {
    $("#health").textContent = `Error: ${e}`;
  }
}

async function onPredict() {
  const api = getBase();
  const fileEl = $("#file");
  if (!api) { $("#out").textContent = "Set API Base URL first."; return; }
  if (!fileEl.files || fileEl.files.length === 0) { $("#out").textContent = "Choose a CSV file."; return; }

  $("#out").textContent = "Uploading...";
  try {
    const form = new FormData();
    form.append("file", fileEl.files[0], fileEl.files[0].name);
    const r = await fetch(`${api}/v1/predict-csv`, { method: "POST", body: form });
    if (!r.ok) {
      $("#out").textContent = `Error ${r.status}: ${await r.text()}`;
      return;
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "bigmart_predictions.csv"; a.click();
    URL.revokeObjectURL(url);
    $("#out").textContent = "Downloaded bigmart_predictions.csv";
  } catch (e) {
    $("#out").textContent = `Error: ${e}`;
  }
}
