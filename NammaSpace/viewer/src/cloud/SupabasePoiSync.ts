import type { POI } from "../types";

const SUPABASE_URL = String((import.meta as any).env?.VITE_SUPABASE_URL || "").replace(/\/$/, "");
const SUPABASE_ANON_KEY = String((import.meta as any).env?.VITE_SUPABASE_ANON_KEY || "").trim();

export function isSupabaseConfigured(): boolean {
  return Boolean(SUPABASE_URL && SUPABASE_ANON_KEY);
}

function headers(): Record<string, string> {
  return {
    apikey: SUPABASE_ANON_KEY,
    Authorization: `Bearer ${SUPABASE_ANON_KEY}`,
    "Content-Type": "application/json",
  };
}

export async function pullCloudPois(venueId: string): Promise<POI[] | null> {
  if (!isSupabaseConfigured()) return null;
  try {
    const res = await fetch(`${SUPABASE_URL}/rest/v1/venue_pois?venue_id=eq.${encodeURIComponent(venueId)}&select=pois`, { headers: headers() });
    if (!res.ok) return null;
    const rows = (await res.json()) as Array<{ pois?: POI[] }>;
    return rows?.[0]?.pois ?? null;
  } catch { return null; }
}

export async function pushCloudPois(venueId: string, pois: POI[]): Promise<void> {
  if (!isSupabaseConfigured()) return;
  try {
    await fetch(`${SUPABASE_URL}/rest/v1/venue_pois?on_conflict=venue_id`, {
      method: "POST",
      headers: { ...headers(), Prefer: "resolution=merge-duplicates" },
      body: JSON.stringify([{ venue_id: venueId, pois, updated_at: new Date().toISOString() }]),
    });
  } catch { /* offline safe */ }
}