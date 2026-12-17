import * as THREE from "three";
import type { NavGridData, POI, VenueConfig } from "../types";

export interface CalibrationReport {
  measuredSpanM: number;
  computedScale: number;
  medianSpreadMm: number;
  independentShortEdgeM?: number;
  independentErrorPct?: number;
}

export class HonestMetricCalibrator {
  public active = false;
  public stage: "longA" | "longB" | "shortA" | "shortB" | "done" = "longA";
  private pLongA: THREE.Vector3 | null = null;
  private pLongB: THREE.Vector3 | null = null;
  private pShortA: THREE.Vector3 | null = null;
  private spreads: number[] = [];
  private computedScale = 1.0;
  private longSpanM = 0;

  public start(): void {
    this.active = true;
    this.stage = "longA";
    this.pLongA = this.pLongB = this.pShortA = null;
    this.spreads = [];
  }

  public cancel(): void { this.active = false; }

  /** Step 1: 297mm A4 long edge -> scale. Step 2: independent 210mm short edge -> honest residual % */
  public addPick(pt: THREE.Vector3, spreadMm: number): { prompt: string; report?: CalibrationReport } {
    this.spreads.push(spreadMm);
    const avgSpread = +(this.spreads.reduce((a, b) => a + b, 0) / this.spreads.length).toFixed(1);

    if (this.stage === "longA") {
      this.pLongA = pt.clone(); this.stage = "longB";
      return { prompt: `Point A locked (±${spreadMm} mm). Click Point B on the 297 mm A4 long edge.` };
    }
    if (this.stage === "longB" && this.pLongA) {
      this.pLongB = pt.clone();
      this.longSpanM = Math.max(0.001, this.pLongA.distanceTo(this.pLongB));
      this.computedScale = +(0.297 / this.longSpanM).toFixed(4);
      this.stage = "shortA";
      return {
        prompt: `Scale=${this.computedScale} (9-ray spread ±${avgSpread} mm). Now click Point C on the independent 210 mm short edge to measure real residual error.`,
        report: { measuredSpanM: +this.longSpanM.toFixed(4), computedScale: this.computedScale, medianSpreadMm: avgSpread },
      };
    }
    if (this.stage === "shortA") {
      this.pShortA = pt.clone(); this.stage = "shortB";
      return { prompt: `Point C locked (±${spreadMm} mm). Click Point D on the opposite end of the 210 mm short edge.` };
    }
    const shortRaw = this.pShortA ? this.pShortA.distanceTo(pt) : 0;
    const shortScaled = shortRaw * this.computedScale;
    const errPct = +((Math.abs(shortScaled - 0.210) / 0.210) * 100).toFixed(2);
    this.stage = "done";
    this.active = false;
    return {
      prompt: `Verified! Scale=${this.computedScale} | Independent 210mm check=${(shortScaled * 1000).toFixed(1)}mm (real error ${errPct}%, 9-ray spread ±${avgSpread}mm)`,
      report: {
        measuredSpanM: +this.longSpanM.toFixed(4),
        computedScale: this.computedScale,
        medianSpreadMm: avgSpread,
        independentShortEdgeM: +shortScaled.toFixed(4),
        independentErrorPct: errPct,
      },
    };
  }
}

function downloadText(filename: string, text: string, mime = "application/json"): void {
  const blob = new Blob([text], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

export function exportGeoJSON(venue: VenueConfig, pois: POI[], path: THREE.Vector3[]): void {
  const features: any[] = pois.map((p) => ({
    type: "Feature",
    id: p.id,
    properties: { name: p.name, category: p.category, aliases: p.aliases ?? [], approach_point: p.approach_point ?? null },
    geometry: { type: "Point", coordinates: [p.position[0], p.position[2], p.position[1]] },
  }));
  if (path.length >= 2) {
    features.push({
      type: "Feature",
      id: "active_route",
      properties: { type: "route", venue: venue.id },
      geometry: { type: "LineString", coordinates: path.map((pt) => [pt.x, pt.z, pt.y]) },
    });
  }
  downloadText(`${venue.id}.geojson`, JSON.stringify({ type: "FeatureCollection", name: venue.id, features }, null, 2), "application/geo+json");
}

export function exportIMDF(venue: VenueConfig, pois: POI[]): void {
  const imdf = {
    type: "FeatureCollection",
    imdf_version: "1.0.0",
    venue_id: venue.id,
    features: [
      { type: "Feature", id: `level_${venue.id}_0`, feature_type: "level", properties: { name: { en: "Ground Floor" }, ordinal: 0, venue_id: venue.id }, geometry: null },
      ...pois.map((p) => ({
        type: "Feature",
        id: `amenity_${p.id}`,
        feature_type: "amenity",
        properties: { category: p.category.toLowerCase(), name: { en: p.name }, unit_ids: [`unit_${venue.id}`] },
        geometry: { type: "Point", coordinates: [p.position[0], p.position[2]] },
      })),
    ],
  };
  downloadText(`${venue.id}_imdf.json`, JSON.stringify(imdf, null, 2));
}

export function exportIndoorGML(venue: VenueConfig, pois: POI[], grid: NavGridData | null): void {
  const states = pois.map((p) =>
    `    <core:stateMember><core:State gml:id="S_${p.id}"><gml:name>${p.name}</gml:name><core:geometry><gml:Point><gml:pos>${p.position[0]} ${p.position[2]} ${p.position[1]}</gml:pos></gml:Point></core:geometry></core:State></core:stateMember>`
  ).join("\n");
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<core:IndoorFeatures xmlns:core="http://www.opengis.net/indoorgml/1.0/core" xmlns:gml="http://www.opengis.net/gml/3.2" gml:id="${venue.id}">
  <gml:description>Namma Space OGC IndoorGML Export (grid=${grid ? `${grid.width}x${grid.height}@${grid.cellSize}m` : "none"})</gml:description>
  <core:multiLayeredGraph><core:MultiLayeredGraph gml:id="MLG_${venue.id}"><core:spaceLayers><core:SpaceLayer gml:id="SL_0"><core:nodes>
${states}
  </core:nodes></core:SpaceLayer></core:spaceLayers></core:MultiLayeredGraph></core:multiLayeredGraph>
</core:IndoorFeatures>`;
  downloadText(`${venue.id}_indoorgml.gml`, xml, "application/gml+xml");
}