import test from "node:test";
import assert from "node:assert/strict";
import { SplatFileType } from "@sparkjsdev/spark";
import {
  addTeleportPortal,
  computeSuppressedOnSpawn,
  createEntryHistory,
  detectSplatFormat,
  findTriggeredPortal,
  getActiveReturnEntry,
  getPortalsForSplat,
  getSelectableTargetRooms,
  loadAllPortals,
  makeUploadedSplatId,
  normalizeYaw,
  pickDefaultTargetSplatId,
  recordEntryPose,
  removeTeleportPortal,
  resolvePortalSpawn,
  resolveRayPickFallback,
  stripSplatExtension,
  updateSuppressedPortals,
  updateTeleportPortal,
  type KeyValueStorage,
  type TeleportPortal,
} from "./PortalStore";

function createMemoryStorage(): KeyValueStorage {
  const map = new Map<string, string>();
  return {
    getItem: (k) => map.get(k) ?? null,
    setItem: (k, v) => {
      map.set(k, v);
    },
  };
}

test("detectSplatFormat supports all Gaussian splat extensions and rejects non-splats", () => {
  assert.equal(detectSplatFormat("room1.ply"), SplatFileType.PLY);
  assert.equal(detectSplatFormat("ROOM_TWO.SOG"), SplatFileType.PCSOGSZIP);
  assert.equal(detectSplatFormat("lobby.splat"), SplatFileType.SPLAT);
  assert.equal(detectSplatFormat("hall.spz"), SplatFileType.SPZ);
  assert.equal(detectSplatFormat("scene.rad"), SplatFileType.RAD);
  assert.equal(detectSplatFormat("scene.ksplat"), SplatFileType.KSPLAT);
  assert.equal(detectSplatFormat("notes.txt"), null);
  assert.equal(stripSplatExtension("Living Room.ply"), "Living Room");
});

test("makeUploadedSplatId creates deterministic unique IDs", () => {
  const existing = new Set<string>(["iitb_auditorium"]);
  const id1 = makeUploadedSplatId("Room One.ply", existing);
  assert.equal(id1, "local_splat_room_one");
  existing.add(id1);
  const id2 = makeUploadedSplatId("Room One.sog", existing);
  assert.equal(id2, "local_splat_room_one_2");
});

test("getSelectableTargetRooms includes both current and other splats while default prefers another", () => {
  const splats = [
    { id: "iitb_auditorium", name: "IITB Auditorium", isUploaded: false },
    { id: "iitb_floor", name: "IITB White Floor", isUploaded: false },
  ];
  const selectable = getSelectableTargetRooms("iitb_floor", splats);
  assert.equal(selectable.length, 2);
  assert.equal(selectable[0].id, "iitb_auditorium");
  assert.equal(selectable[0].isCurrent, false);
  assert.equal(selectable[1].id, "iitb_floor");
  assert.equal(selectable[1].isCurrent, true);

  assert.equal(pickDefaultTargetSplatId("iitb_floor", splats), "iitb_auditorium");
  assert.equal(pickDefaultTargetSplatId("iitb_auditorium", splats), "iitb_floor");
  assert.equal(
    pickDefaultTargetSplatId("only_one", [{ id: "only_one", isUploaded: true }]),
    "only_one",
  );
});

test("resolveRayPickFallback hits floor plane when aiming down and falls back ahead when level", () => {
  const floorHit = resolveRayPickFallback(
    { x: 0, y: 1.6, z: 0 },
    { x: 0, y: -0.5, z: -1 },
    0,
  );
  assert.equal(floorHit[1], 0);
  assert.ok(floorHit[2] < -2 && floorHit[2] > -4);

  const horizonHit = resolveRayPickFallback(
    { x: 1, y: 1.6, z: 2 },
    { x: 0, y: 0.1, z: -1 },
    0,
    22,
    3.0,
  );
  assert.ok(horizonHit[1] >= 1.6);
  assert.ok(horizonHit[2] < 0);
});

test("findTriggeredPortal respects suppression until user exits portal radius", () => {
  const portal: TeleportPortal = {
    id: "p1",
    name: "To Auditorium",
    sourceSplatId: "iitb_floor",
    targetSplatId: "iitb_auditorium",
    position: [2, 0.3, -3],
    createdAt: 1,
  };
  const portals = [portal];
  // Spawn right on top of the entry portal in iitb_floor
  const suppressed = computeSuppressedOnSpawn(portals, { x: 2.0, y: 0.3, z: -3.0 });
  assert.equal(suppressed.has("p1"), true);

  // Even after cooldown expires, standing inside doesn't immediately re-trigger
  assert.equal(
    findTriggeredPortal(portals, { x: 2.2, y: 0.3, z: -3.1 }, 10_000, 0, 0.85, suppressed),
    null,
  );

  // Walking away releases suppression
  updateSuppressedPortals(suppressed, portals, { x: 4.5, y: 0.3, z: -3.0 });
  assert.equal(suppressed.has("p1"), false);

  // Walking back inside triggers teleport
  assert.equal(
    findTriggeredPortal(portals, { x: 2.3, y: 0.3, z: -3.2 }, 10_000, 0, 0.85, suppressed)?.id,
    "p1",
  );
  // Cooldown still blocks immediate trigger
  assert.equal(
    findTriggeredPortal(portals, { x: 2.3, y: 0.3, z: -3.2 }, 10_000, 12_000, 0.85, suppressed),
    null,
  );
});

test("resolvePortalSpawn returns user to exact entry point when exiting auditorium back to white lounge", () => {
  let history = createEntryHistory();
  history = recordEntryPose(history, {
    fromSplatId: "iitb_floor",
    toSplatId: "iitb_auditorium",
    entryPortalId: "enter_aud",
    position: [1.62, 0.33, 21.4],
    yaw: 0.4,
    recordedAt: 1000,
  });

  const activeReturn = getActiveReturnEntry(history, "iitb_auditorium");
  assert.equal(activeReturn?.fromSplatId, "iitb_floor");

  const exitPortal: TeleportPortal = {
    id: "exit_aud",
    name: "Exit to White Lounge",
    sourceSplatId: "iitb_auditorium",
    targetSplatId: "iitb_floor",
    position: [-5.5, 0.08, -1.2],
    createdAt: 2000,
    spawnMode: "auto",
  };

  const resolved = resolvePortalSpawn({
    portal: exitPortal,
    allPortals: [exitPortal],
    entryHistory: history,
    targetDefaultFloorY: 0.33,
  });
  assert.ok(resolved);
  assert.equal(resolved.reason, "entry-return");
  assert.deepEqual(resolved.position, [1.62, 0.33, 21.4]);
  assert.ok(Math.abs((resolved.yaw ?? 0) - normalizeYaw(0.4 + Math.PI)) < 1e-6);

  // Mode 'default' ignores return history
  assert.equal(
    resolvePortalSpawn({
      portal: { ...exitPortal, spawnMode: "default" },
      allPortals: [exitPortal],
      entryHistory: history,
    }),
    null,
  );

  // Mode 'custom' uses explicit coordinates
  const customResolved = resolvePortalSpawn({
    portal: {
      ...exitPortal,
      spawnMode: "custom",
      targetSpawnPosition: [9.06, 0.72, 14.57],
      targetSpawnYaw: 1.2,
    },
    allPortals: [exitPortal],
    entryHistory: history,
  });
  assert.equal(customResolved?.reason, "custom");
  assert.deepEqual(customResolved?.position, [9.06, 0.72, 14.57]);
  assert.equal(customResolved?.yaw, 1.2);
});

test("resolvePortalSpawn falls back to reciprocal portal when no runtime entry history exists", () => {
  const enterPortal: TeleportPortal = {
    id: "enter_aud",
    name: "Auditorium",
    sourceSplatId: "iitb_floor",
    targetSplatId: "iitb_auditorium",
    position: [1.6, 4.7, 21.8],
    createdAt: 100,
  };
  const exitPortal: TeleportPortal = {
    id: "exit_aud",
    name: "Exit",
    sourceSplatId: "iitb_auditorium",
    targetSplatId: "iitb_floor",
    position: [-5.8, 0.08, -1.0],
    createdAt: 200,
  };

  const resolved = resolvePortalSpawn({
    portal: exitPortal,
    allPortals: [enterPortal, exitPortal],
    entryHistory: createEntryHistory(),
    targetDefaultFloorY: 0.72,
  });
  assert.ok(resolved);
  assert.equal(resolved.reason, "reciprocal-portal");
  // Uses reciprocal X/Z while clamping elevated wall pick Y (4.7) to safe floorY (0.72)
  assert.deepEqual(resolved.position, [1.6, 0.72, 21.8]);
});

test("Portal storage persists spawn fields, filters by source splat, updates, and removes cleanly", () => {
  const storage = createMemoryStorage();
  const { portal: p1 } = addTeleportPortal(storage, {
    name: "Auditorium Door",
    sourceSplatId: "iitb_floor",
    targetSplatId: "iitb_auditorium",
    position: [1.5, 0.3, -2.4],
    spawnMode: "custom",
    targetSpawnPosition: [-6.0, 0.08, -1.3],
  });
  addTeleportPortal(storage, {
    name: "Back to Lounge",
    sourceSplatId: "iitb_auditorium",
    targetSplatId: "iitb_floor",
    position: [0, 0, 1],
    spawnMode: "return",
  });

  const all = loadAllPortals(storage);
  assert.equal(all.length, 2);
  assert.equal(all[0].spawnMode, "custom");
  assert.deepEqual(all[0].targetSpawnPosition, [-6.0, 0.08, -1.3]);
  assert.equal(getPortalsForSplat(all, "iitb_floor").length, 1);

  const updated = updateTeleportPortal(storage, p1.id, { spawnMode: "auto" });
  assert.equal(updated.find((p) => p.id === p1.id)?.spawnMode, "auto");

  const afterRemove = removeTeleportPortal(storage, p1.id);
  assert.equal(afterRemove.length, 1);
  assert.equal(getPortalsForSplat(afterRemove, "iitb_floor").length, 0);
});
