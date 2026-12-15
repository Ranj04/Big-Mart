"use client";
import { useState, useSyncExternalStore } from "react";
import { getApiBase, setApiBase, health, errorMessage } from "@/lib/api";

function subscribeToStorage(onChange: () => void) {
  window.addEventListener("storage", onChange);
  return () => window.removeEventListener("storage", onChange);
}

export default function ApiSettings() {
  // Saved value comes from localStorage on the client ("" while prerendering);
  // draft holds unsaved edits.
  const saved = useSyncExternalStore(subscribeToStorage, getApiBase, () => "");
  const [draft, setDraft] = useState<string | null>(null);
  const [status, setStatus] = useState<string>("");
  const base = draft ?? saved;
  const setBase = setDraft;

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
    } catch (e: unknown) {
      setStatus(`Error: ${errorMessage(e)}`);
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
