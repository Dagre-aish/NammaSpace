import { SplatFileType } from "@sparkjsdev/spark";

export interface SplatOrientationPreset {
  id: "colmap" | "yup";
  label: string;
  euler: [number, number, number];
}

export const SPLAT_ORIENTATIONS: Record<"colmap" | "yup", SplatOrientationPreset> = {
  colmap: { id: "colmap", label: "COLMAP / OpenCV (180° Z)", euler: [0, 0, Math.PI] },
  yup: { id: "yup", label: "Standard Y-Up (0°)", euler: [0, 0, 0] },
};

export interface SplatRoomEntry {
  id: string;
  name: string;
  isUploaded: boolean;
  fileType?: SplatFileType;
  fileExt?: string;
  objectUrl?: string;
  fileSizeBytes?: number;
  orientation?: "colmap" | "yup";
  spawnPosition?: [number, number, number];
  spawnYaw?: number;
  floorY?: number;
}

export type PortalSpawnMode = "auto" | "return" | "custom" | "default";

export interface TeleportPortal {
  id: string;
  name: string;
  sourceSplatId: string;
  targetSplatId: string;
  position: [number, number, number];
  createdAt: number;
  spawnMode?: PortalSpawnMode;
  targetSpawnPosition?: [number, number, number];
  targetSpawnYaw?: number;
}

export interface EntryReturnPose {
  fromSplatId: string;
  toSplatId: string;
  entryPortalId: string;
  position: [number, number, number];
  yaw: number;
  recordedAt: number;
}

export interface EntryHistoryState {
  byEdge: Record<string, EntryReturnPose>;
  lastLeftPose: Record<string, EntryReturnPose>;
  stack: EntryReturnPose[];
}

export interface ResolvedSpawnPose {
  position: [number, number, number];
  yaw?: number;
  reason: "custom" | "entry-return" | "last-room-pose" | "reciprocal-portal";
}

export interface KeyValueStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export const PORTAL_STORAGE_KEY = "namma_teleport_portals_v1";

const EXT_TO_SPLAT_TYPE: Record<string, SplatFileType> = {
  ply: SplatFileType.PLY,
  spz: SplatFileType.SPZ,
  splat: SplatFileType.SPLAT,
  ksplat: SplatFileType.KSPLAT,
  sog: SplatFileType.PCSOGSZIP,
  pcsogs: SplatFileType.PCSOGS,
  pcsogszip: SplatFileType.PCSOGSZIP,
  rad: SplatFileType.RAD,
};

export function getSplatExtension(fileName: string): string {
  const clean = fileName.trim().toLowerCase().split("?")[0].split("#")[0];
  const dot = clean.lastIndexOf(".");
  if (dot < 0 || dot === clean.length - 1) return "";
  return clean.slice(dot + 1);
}

export function detectSplatFormat(fileName: string): SplatFileType | null {
  const ext = getSplatExtension(fileName);
  return EXT_TO_SPLAT_TYPE[ext] ?? null;
}

export function stripSplatExtension(fileName: string): string {
  const base = fileName.trim().replace(/\.[^/.]+$/, "");
  return base || "Untitled Splat";
}

export function makeUploadedSplatId(fileName: string, existingIds: Iterable<string>): string {
  const taken = new Set(existingIds);
  const slug = stripSplatExtension(fileName)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "") || "room";
  const baseId = `local_splat_${slug}`;
  if (!taken.has(baseId)) return baseId;
  let n = 2;
  while (taken.has(`${baseId}_${n}`)) n++;
  return `${baseId}_${n}`;
}

export function normalizeYaw(rad: number): number {
  let a = rad;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export function getSelectableTargetRooms<T extends { id: string; name: string; isUploaded?: boolean }>(
  currentSplatId: string,
  rooms: ReadonlyArray<T>,
): Array<T & { isCurrent: boolean }> {
  return rooms.map((r) => ({ ...r, isCurrent: r.id === currentSplatId }));
}

export function pickDefaultTargetSplatId(
  currentSplatId: string,
  splats: ReadonlyArray<{ id: string; isUploaded?: boolean }>,
): string | null {
  const candidates = splats.filter((s) => s.id !== currentSplatId);
  if (candidates.length === 0) return splats[0]?.id ?? null;

  // Prefer uploaded splats when linking uploaded rooms; pick the one immediately after current if present
  const uploadedCandidates = candidates.filter((s) => s.isUploaded);
  const pool = uploadedCandidates.length > 0 ? uploadedCandidates : candidates;

  const curIdx = splats.findIndex((s) => s.id === currentSplatId);
  if (curIdx >= 0) {
    for (let offset = 1; offset < splats.length; offset++) {
      const next = splats[(curIdx + offset) % splats.length];
      if (pool.some((c) => c.id === next.id)) return next.id;
    }
  }
  return pool[0].id;
}

export function createEntryHistory(): EntryHistoryState {
  return { byEdge: {}, lastLeftPose: {}, stack: [] };
}

function edgeKey(fromSplatId: string, toSplatId: string): string {
  return `${fromSplatId}::${toSplatId}`;
}

export function recordEntryPose(
  history: EntryHistoryState,
  pose: EntryReturnPose,
): EntryHistoryState {
  const copy: EntryReturnPose = {
    ...pose,
    position: [+pose.position[0].toFixed(3), +pose.position[1].toFixed(3), +pose.position[2].toFixed(3)],
  };
  const filteredStack = history.stack.filter(
    (item) => !(item.fromSplatId === copy.fromSplatId && item.toSplatId === copy.toSplatId),
  );
  return {
    byEdge: { ...history.byEdge, [edgeKey(copy.fromSplatId, copy.toSplatId)]: copy },
    lastLeftPose: { ...history.lastLeftPose, [copy.fromSplatId]: copy },
    stack: [...filteredStack, copy],
  };
}

export function getActiveReturnEntry(
  history: EntryHistoryState,
  currentSplatId: string,
): EntryReturnPose | null {
  for (let i = history.stack.length - 1; i >= 0; i--) {
    if (history.stack[i].toSplatId === currentSplatId) return history.stack[i];
  }
  return null;
}

export function resolvePortalSpawn(params: {
  portal: TeleportPortal;
  allPortals: ReadonlyArray<TeleportPortal>;
  entryHistory: EntryHistoryState;
  targetDefaultFloorY?: number;
  turnAroundOnReturn?: boolean;
}): ResolvedSpawnPose | null {
  const {
    portal,
    allPortals,
    entryHistory,
    targetDefaultFloorY,
    turnAroundOnReturn = true,
  } = params;
  const mode: PortalSpawnMode = portal.spawnMode ?? "auto";

  if (mode === "default") {
    return null;
  }

  if (
    mode === "custom" &&
    Array.isArray(portal.targetSpawnPosition) &&
    portal.targetSpawnPosition.length === 3 &&
    portal.targetSpawnPosition.every((n) => typeof n === "number" && Number.isFinite(n))
  ) {
    return {
      position: [...portal.targetSpawnPosition] as [number, number, number],
      yaw:
        typeof portal.targetSpawnYaw === "number" && Number.isFinite(portal.targetSpawnYaw)
          ? portal.targetSpawnYaw
          : undefined,
      reason: "custom",
    };
  }

  const returnYawFor = (entryYaw: number): number =>
    turnAroundOnReturn ? normalizeYaw(entryYaw + Math.PI) : normalizeYaw(entryYaw);

  // 1. Exact edge match: user previously entered sourceSplatId from targetSplatId
  const exact = entryHistory.byEdge[edgeKey(portal.targetSplatId, portal.sourceSplatId)];
  if (exact) {
    return {
      position: [...exact.position] as [number, number, number],
      yaw: returnYawFor(exact.yaw),
      reason: "entry-return",
    };
  }

  // 2. Multi-hop fallback: last standing pose recorded when leaving targetSplatId
  const lastInTarget = entryHistory.lastLeftPose[portal.targetSplatId];
  if (lastInTarget) {
    return {
      position: [...lastInTarget.position] as [number, number, number],
      yaw: returnYawFor(lastInTarget.yaw),
      reason: "last-room-pose",
    };
  }

  // 3. Persistent fallback: reciprocal portal in destination splat pointing back here
  const reciprocal = allPortals.find(
    (p) => p.sourceSplatId === portal.targetSplatId && p.targetSplatId === portal.sourceSplatId,
  );
  if (reciprocal) {
    const safeY =
      typeof targetDefaultFloorY === "number" &&
      Number.isFinite(targetDefaultFloorY) &&
      Math.abs(reciprocal.position[1] - targetDefaultFloorY) > 1.4
        ? targetDefaultFloorY
        : reciprocal.position[1];
    return {
      position: [reciprocal.position[0], safeY, reciprocal.position[2]],
      reason: "reciprocal-portal",
    };
  }

  return null;
}

export function resolveRayPickFallback(
  rayOrigin: { x: number; y: number; z: number },
  rayDir: { x: number; y: number; z: number },
  floorY: number,
  maxPlaneDist = 22,
  defaultAheadDist = 3.2,
): [number, number, number] {
  const len = Math.hypot(rayDir.x, rayDir.y, rayDir.z) || 1;
  const dx = rayDir.x / len;
  const dy = rayDir.y / len;
  const dz = rayDir.z / len;

  if (dy < -0.04) {
    const t = (floorY - rayOrigin.y) / dy;
    if (t > 0.35 && t <= maxPlaneDist) {
      return [
        +(rayOrigin.x + dx * t).toFixed(3),
        +floorY.toFixed(3),
        +(rayOrigin.z + dz * t).toFixed(3),
      ];
    }
  }

  const px = rayOrigin.x + dx * defaultAheadDist;
  const py = Math.max(floorY, rayOrigin.y + dy * defaultAheadDist);
  const pz = rayOrigin.z + dz * defaultAheadDist;
  return [+px.toFixed(3), +py.toFixed(3), +pz.toFixed(3)];
}

export function computeSuppressedOnSpawn(
  portals: ReadonlyArray<TeleportPortal>,
  spawnPos: { x: number; y: number; z: number },
  triggerRadiusM = 0.85,
): Set<string> {
  const suppressed = new Set<string>();
  const guardRadius = triggerRadiusM + 0.45;
  for (const p of portals) {
    const dXZ = Math.hypot(p.position[0] - spawnPos.x, p.position[2] - spawnPos.z);
    if (dXZ <= guardRadius) suppressed.add(p.id);
  }
  return suppressed;
}

export function updateSuppressedPortals(
  suppressed: Set<string>,
  portals: ReadonlyArray<TeleportPortal>,
  feetPos: { x: number; y: number; z: number },
  releaseRadiusM = 1.35,
): void {
  if (suppressed.size === 0) return;
  const byId = new Map(portals.map((p) => [p.id, p]));
  for (const id of Array.from(suppressed)) {
    const p = byId.get(id);
    if (!p) {
      suppressed.delete(id);
      continue;
    }
    const dXZ = Math.hypot(p.position[0] - feetPos.x, p.position[2] - feetPos.z);
    if (dXZ > releaseRadiusM) {
      suppressed.delete(id);
    }
  }
}

export function findTriggeredPortal(
  portals: ReadonlyArray<TeleportPortal>,
  feetPos: { x: number; y: number; z: number },
  nowMs: number,
  cooldownUntilMs: number,
  triggerRadiusM = 0.85,
  suppressedPortalIds?: ReadonlySet<string>,
): TeleportPortal | null {
  if (nowMs < cooldownUntilMs) return null;
  let best: TeleportPortal | null = null;
  let bestDist = Infinity;
  for (const p of portals) {
    if (suppressedPortalIds?.has(p.id)) continue;
    const dXZ = Math.hypot(p.position[0] - feetPos.x, p.position[2] - feetPos.z);
    const dY = Math.abs(p.position[1] - feetPos.y);
    if (dXZ <= triggerRadiusM && dY <= 1.9 && dXZ < bestDist) {
      bestDist = dXZ;
      best = p;
    }
  }
  return best;
}

function isValidVec3(v: unknown): v is [number, number, number] {
  return (
    Array.isArray(v) &&
    v.length === 3 &&
    v.every((n) => typeof n === "number" && Number.isFinite(n))
  );
}

export function loadAllPortals(storage: KeyValueStorage): TeleportPortal[] {
  try {
    const raw = storage.getItem(PORTAL_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (p): p is TeleportPortal =>
          Boolean(p) &&
          typeof p.id === "string" &&
          typeof p.name === "string" &&
          typeof p.sourceSplatId === "string" &&
          typeof p.targetSplatId === "string" &&
          isValidVec3(p.position),
      )
      .map((p) => ({
        ...p,
        spawnMode:
          p.spawnMode === "auto" ||
          p.spawnMode === "return" ||
          p.spawnMode === "custom" ||
          p.spawnMode === "default"
            ? p.spawnMode
            : undefined,
        targetSpawnPosition: isValidVec3(p.targetSpawnPosition) ? p.targetSpawnPosition : undefined,
        targetSpawnYaw:
          typeof p.targetSpawnYaw === "number" && Number.isFinite(p.targetSpawnYaw)
            ? p.targetSpawnYaw
            : undefined,
      }));
  } catch {
    return [];
  }
}

export function saveAllPortals(storage: KeyValueStorage, portals: ReadonlyArray<TeleportPortal>): void {
  storage.setItem(PORTAL_STORAGE_KEY, JSON.stringify(portals));
}

export function getPortalsForSplat(
  portals: ReadonlyArray<TeleportPortal>,
  sourceSplatId: string,
): TeleportPortal[] {
  return portals.filter((p) => p.sourceSplatId === sourceSplatId);
}

export function addTeleportPortal(
  storage: KeyValueStorage,
  input: Omit<TeleportPortal, "id" | "createdAt">,
): { portal: TeleportPortal; all: TeleportPortal[] } {
  const existing = loadAllPortals(storage);
  const portal: TeleportPortal = {
    ...input,
    name: input.name.trim(),
    id: `portal_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    createdAt: Date.now(),
  };
  const all = [...existing, portal];
  saveAllPortals(storage, all);
  return { portal, all };
}

export function updateTeleportPortal(
  storage: KeyValueStorage,
  portalId: string,
  patch: Partial<Omit<TeleportPortal, "id" | "createdAt">>,
): TeleportPortal[] {
  const all = loadAllPortals(storage).map((p) =>
    p.id === portalId
      ? {
          ...p,
          ...patch,
          name: typeof patch.name === "string" ? patch.name.trim() : p.name,
        }
      : p,
  );
  saveAllPortals(storage, all);
  return all;
}

export function removeTeleportPortal(storage: KeyValueStorage, portalId: string): TeleportPortal[] {
  const next = loadAllPortals(storage).filter((p) => p.id !== portalId);
  saveAllPortals(storage, next);
  return next;
}
