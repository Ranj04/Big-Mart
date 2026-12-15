"use client";

const KEY = "bigmart_api_base";

/** Returns the API base URL. Priority: localStorage → NEXT_PUBLIC_API_BASE_URL → http://localhost:8000 */
export function getApiBase(): string {
  if (typeof window !== "undefined") {
    const v = localStorage.getItem(KEY);
    if (v) return v;
  }
  return process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";
}

export function setApiBase(v: string) {
  if (typeof window !== "undefined") localStorage.setItem(KEY, v);
}

export function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

export async function health(): Promise<unknown> {
  const res = await fetch(`${getApiBase()}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health failed: ${res.status}`);
  return res.json();
}

export async function predictCsv(file: File): Promise<Blob> {
  const form = new FormData();
  form.append("file", file, file.name);
  const res = await fetch(`${getApiBase()}/v1/predict-csv`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return await res.blob();
}

export async function predictJson(rows: unknown[]): Promise<{ count: number; predictions: number[] }> {
  const res = await fetch(`${getApiBase()}/v1/predict-json`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(rows),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
