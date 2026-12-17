// NAMMA SPACE — Curling Anime Ocean Wave 3DGS Reveal (SparkJS Dyno GPU Modifier)
import * as Spark from '@sparkjsdev/spark';

declare global {
  interface Window {
    __NAMMA_CAM?: any;
    __NAMMA_SPARK?: any;
    __NAMMA_REPLAY_WAVE?: () => void;
    __NAMMA_REAL_WAVE_ATTACHED?: boolean;
  }
}

export function attachSplatWave<T extends object>(splatMesh: T): T {
  const mesh: any = splatMesh;
  if (!mesh) return splatMesh;
  const isMobile = typeof window !== 'undefined' && (window.innerWidth < 900 || /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent));
  if (isMobile) return splatMesh;

  const dyno: any = (Spark as any).dyno;
  if (!dyno || (!dyno.dyno && !dyno.Dyno) || !dyno.dynoBlock || !dyno.dynoFloat || !dyno.Gsplat) {
    window.dispatchEvent(new CustomEvent('namma:wave-fallback'));
    return splatMesh;
  }

  try {
    const uTime = dyno.dynoFloat(0.0);
    const uProg = dyno.dynoFloat(0.0);
    const uOx = dyno.dynoFloat(0.0);
    const uOy = dyno.dynoFloat(1.4);
    const uOz = dyno.dynoFloat(0.0);

    // Matches the curling anime ocean wave aesthetic:
    // Deep Prussian Navy troughs -> Vivid Cerulean/Sky-Cyan curling barrel -> Pure White Foam & Sunlit Cream crests
    const buildGlsl = (inputs: any, outputs: any): string => `
      ${outputs.gsplat} = ${inputs.gsplat};
      vec3 pos = ${inputs.gsplat}.center;
      vec3 org = vec3(${inputs.ox}, ${inputs.oy}, ${inputs.oz});
      float d = length(pos - org);

      // Sweeping tidal wavefront radiating smoothly across the venue
      float front = mix(-3.0, 34.0, ${inputs.prog});
      float rel = d - front;

      // Materialization mask (0 = curling anime wave, 1 = crystallized photoreal venue)
      float reveal = 1.0 - smoothstep(-1.2, 4.8, rel);
      float unformed = 1.0 - reveal;
      float crest = exp(-pow(rel * 0.44, 2.0)) * (1.0 - smoothstep(0.92, 1.0, ${inputs.prog}));

      // Trochoidal / Gerstner curling ocean wave kinematics on real 3D model splats
      float ph1 = pos.x * 0.95 + pos.z * 0.72 - ${inputs.t} * 4.6;
      float ph2 = pos.z * 1.35 - pos.x * 0.62 + ${inputs.t} * 3.4;
      float swirl = sin(ph1) * 0.65 + cos(ph2) * 0.35;
      float curlForward = cos(ph1) * 0.55 + sin(ph2) * 0.45;

      vec3 offset = vec3(
        curlForward * (0.28 * unformed + 0.22 * crest),
        (0.58 * unformed + 0.52 * crest) * swirl - 0.65 * unformed + 0.32 * crest,
        sin(ph1 * 0.85 + ph2 * 0.4) * (0.26 * unformed + 0.18 * crest)
      );
      ${outputs.gsplat}.center = pos + offset;

      // Fine spray droplets ahead of the wave -> full breaking foam -> crisp architectural splats
      float sFactor = mix(0.26, 1.0, smoothstep(0.0, 0.82, reveal)) + crest * 0.18;
      ${outputs.gsplat}.scales = ${inputs.gsplat}.scales * sFactor;

      // Exact Anime Ocean Wave Palette
      vec3 abyssNavy  = vec3(0.02, 0.13, 0.32); // #052152 deep water trough
      vec3 cerulean   = vec3(0.04, 0.58, 0.89); // #0A94E3 vivid ocean curl
      vec3 skyAqua    = vec3(0.28, 0.85, 0.98); // #47D9FA luminous inner wave
      vec3 foamWhite  = vec3(0.99, 0.99, 1.00); // #FCFDFF crisp anime foam
      vec3 sunlitGold = vec3(1.00, 0.92, 0.76); // #FFEBC2 warm sunlit cloud crest

      float hGrad = clamp(0.5 + 0.5 * swirl, 0.0, 1.0);
      vec3 oceanCol = mix(abyssNavy, cerulean, smoothstep(0.15, 0.65, hGrad));
      oceanCol = mix(oceanCol, skyAqua, smoothstep(0.55, 0.92, hGrad));
      vec3 foamCol = mix(foamWhite, sunlitGold, clamp(0.5 + 0.5 * sin(ph2 * 0.8), 0.0, 1.0));

      vec3 baseRgb = ${inputs.gsplat}.rgba.rgb;
      vec3 waveRgb = mix(baseRgb, oceanCol, unformed * 0.76);
      waveRgb = mix(waveRgb, foamCol, crest * 0.68);

      float outAlpha = ${inputs.gsplat}.rgba.a * mix(0.10, 1.0, smoothstep(0.0, 0.70, reveal));
      ${outputs.gsplat}.rgba = vec4(waveRgb, outAlpha);
    `;

    const toLines = (code: string): string[] => {
      if (typeof dyno.unindentLines === 'function') return dyno.unindentLines(code);
      if (typeof dyno.unindent === 'function') return [dyno.unindent(code)];
      return code.split('\n');
    };

    const opDef: any = {
      inTypes: { gsplat: dyno.Gsplat, t: 'float', prog: 'float', ox: 'float', oy: 'float', oz: 'float' },
      outTypes: { gsplat: dyno.Gsplat },
      statements: ({ inputs, outputs }: any) => toLines(buildGlsl(inputs, outputs)),
    };

    const waveOp = typeof dyno.dyno === 'function' ? dyno.dyno(opDef) : new dyno.Dyno(opDef);
    const modifierBlock = dyno.dynoBlock(
      { gsplat: dyno.Gsplat },
      { gsplat: dyno.Gsplat },
      ({ gsplat }: any) => {
        const applied = waveOp.apply({ gsplat, t: uTime, prog: uProg, ox: uOx, oy: uOy, oz: uOz });
        return { gsplat: applied.gsplat ?? applied };
      }
    );

    let rafId = 0;
    const detachCleanly = () => {
      try {
        mesh.objectModifier = null;
        mesh.updateGenerator?.();
        mesh.updateVersion?.();
      } catch (_) {}
      window.dispatchEvent(new CustomEvent('namma:wave-complete'));
    };

    const runReveal = () => {
      cancelAnimationFrame(rafId);
      const cam = window.__NAMMA_CAM;
      if (cam?.position) {
        uOx.value = cam.position.x;
        uOy.value = cam.position.y;
        uOz.value = cam.position.z;
      }
      uProg.value = 0.0;
      uTime.value = 0.0;

      try {
        mesh.objectModifier = modifierBlock;
        mesh.updateGenerator?.();
        mesh.updateVersion?.();
      } catch (e) {
        console.warn('[NammaWave] GPU modifier unavailable, revealing cleanly:', e);
        detachCleanly();
        window.dispatchEvent(new CustomEvent('namma:wave-fallback'));
        return;
      }

      window.__NAMMA_REAL_WAVE_ATTACHED = true;
      window.dispatchEvent(new CustomEvent('namma:wave-start'));

      const durationMs = window.innerWidth < 900 ? 2200 : 2750;
      const t0 = performance.now();
      const step = (now: number) => {
        const raw = Math.min(1.0, (now - t0) / durationMs);
        const eased = 1.0 - Math.pow(1.0 - raw, 2.55);
        uTime.value = (now - t0) * 0.001;
        uProg.value = eased;
        mesh.updateVersion?.();

        if (raw < 1.0) {
          rafId = requestAnimationFrame(step);
        } else {
          detachCleanly();
        }
      };
      rafId = requestAnimationFrame(step);
    };

    try {
      mesh.objectModifier = modifierBlock;
      mesh.updateGenerator?.();
    } catch (_) {}

    if (mesh.initialized && typeof mesh.initialized.then === 'function') {
      mesh.initialized.then(() => setTimeout(runReveal, 80)).catch(() => detachCleanly());
    } else {
      setTimeout(runReveal, 320);
    }

    window.__NAMMA_REPLAY_WAVE = runReveal;
  } catch (err) {
    console.warn('[NammaWave] Clean reveal fallback:', err);
    try {
      mesh.objectModifier = null;
      mesh.updateGenerator?.();
    } catch (_) {}
    window.dispatchEvent(new CustomEvent('namma:wave-fallback'));
  }

  return splatMesh;
}
