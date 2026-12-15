"use client";
import { useState } from "react";
import { predictCsv, errorMessage } from "@/lib/api";

export default function CsvPredictor() {
  const [file, setFile] = useState<File | null>(null);
  const [msg, setMsg] = useState("");

  async function onPredict() {
    if (!file) { setMsg("Choose a CSV file."); return; }
    setMsg("Uploading and predicting...");
    try {
      const blob = await predictCsv(file);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = "bigmart_predictions.csv"; a.click();
      URL.revokeObjectURL(url);
      setMsg("Downloaded bigmart_predictions.csv");
    } catch (e: unknown) {
      setMsg(`Error: ${errorMessage(e)}`);
    }
  }

  return (
    <section className="card">
      <h2>Predict on CSV</h2>
      <input type="file" accept=".csv" onChange={e=>setFile(e.target.files?.[0] || null)} />
      <button onClick={onPredict}>Predict & Download</button>
      <div className="mono">{msg}</div>
    </section>
  );
}
