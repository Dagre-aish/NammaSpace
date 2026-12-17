export interface VenueManifestItem {
  id: string;
  name: string;
  spawn?: {
    position: [number, number, number];
    target?: [number, number, number];
  };
}

export interface VenueConfig {
  id: string;
  name: string;
  scale: number;
  floor_height: number;
  sog_rotation_euler?: [number, number, number];
  seed_position: [number, number, number];
  start_pose: { position: [number, number, number]; yaw: number };
  ar_origin?: { poi_id: string | null; position: [number, number, number]; yaw: number };
}

export interface POI {
  id: string;
  name: string;
  category: string;
  aliases?: string[];
  position: [number, number, number];
  approach_point?: [number, number, number];
  facing?: [number, number, number, number];
  confidence?: number;
  views?: number;
}

export interface NavGridData {
  cellSize: number;
  originX: number;
  originZ: number;
  floorY: number;
  width: number;
  height: number;
  agentRadius: number;
  cells: number[];
}