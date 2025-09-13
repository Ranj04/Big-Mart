"use client";
import { useEffect, useState } from "react";
import { getApiBase, setApiBase, health } from "@/lib/api";

export default function ApiSettings() {
  const [base, setBase] = useState("");
  const [status, setStatus] = useState<string>("");

  useEffect(() => { setBase(getApiBase()); }, []);

  async function onSave() {
    setApiBase(base.trim());
    setStatus("Saved.");
    setTimeout(() => setStatus(""), 1200);
  }

  async function onHealth() {
    setStatus("Checking...");
    try {
      const j = await health();
      setStatus(JSON.stringify(j));
    } catch (e: any) {
      setStatus(`Error: ${e.message || e}`);
    }
  }

  return (
    <section className="card">
      <h2>API Settings</h2>
      <div className="row">
        <label>API Base URL</label>
        <input value={base} onChange={(e)=>setBase(e.target.value)} placeholder="https://your-api.example.com" />
        <button onClick={onSave}>Save</button>
        <button onClick={onHealth}>Check Health</button>
      </div>
      <div className="mono">{status}</div>
    </section>
  );
}
