"use client";
import { useState } from "react";
import { predictJson, errorMessage } from "@/lib/api";

const sample = [
  { "Item_Identifier": "FDA15", "Item_Weight": 9.3, "Item_Fat_Content": "Low Fat", "Item_Visibility": 0.016047301, "Item_Type": "Dairy", "Item_MRP": 249.8092, "Outlet_Identifier": "OUT049", "Outlet_Establishment_Year": 1999, "Outlet_Size": "Medium", "Outlet_Location_Type": "Tier 1", "Outlet_Type": "Supermarket Type1" }
];

export default function JsonPredictor() {
  const [text, setText] = useState(JSON.stringify(sample, null, 2));
  const [out, setOut] = useState("");

  async function onSend() {
    setOut("Predicting...");
    try {
      const rows = JSON.parse(text);
      const res = await predictJson(rows);
      setOut(JSON.stringify(res, null, 2));
    } catch (e: unknown) {
      setOut(`Error: ${errorMessage(e)}`);
    }
  }

  return (
    <section className="card">
      <h2>Predict with JSON</h2>
      <p className="muted">Send a JSON array of rows (columns must match training features; do not include the target).</p>
      <textarea rows={10} value={text} onChange={e=>setText(e.target.value)} />
      <div className="row">
        <button onClick={onSend}>Predict</button>
      </div>
      <pre className="mono">{out}</pre>
    </section>
  );
}
