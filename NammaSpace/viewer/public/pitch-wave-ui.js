// NAMMA SPACE — Clean WASD AR Arrow Guide (Go Straight -> Turn Right -> Turn Right -> Arrived)
(() => {
  if (window.__NAMMA_WASD_AR_V11) return;
  window.__NAMMA_WASD_AR_V11 = true;

  const getVenueId = () => (new URLSearchParams(window.location.search).get('venue') || 'iitb_auditorium').toLowerCase();
  if (getVenueId() === 'iitb_floor' && document.body) document.body.classList.add('ns-venue-floor');

  const toast = document.createElement('div');
  toast.id = 'ns-toast';
  const showToast = (msg) => {
    toast.textContent = msg; toast.classList.add('show');
    clearTimeout(toast._t); toast._t = setTimeout(() => toast.classList.remove('show'), 2200);
  };

  // Wave FX Ring (preserves existing Wave reveal)
  const fxCanvas = document.createElement('canvas');
  fxCanvas.id = 'ns-wave-fx-canvas';
  let waveP = 1.0;
  const drawWave = (p) => {
    waveP = p;
    const ctx = fxCanvas.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5), W = innerWidth, H = innerHeight;
    if (fxCanvas.width !== Math.floor(W * dpr) || fxCanvas.height !== Math.floor(H * dpr)) {
      fxCanvas.width = Math.floor(W * dpr); fxCanvas.height = Math.floor(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    if (p <= 0.001 || p >= 0.995) return;
    const ease = 1 - Math.pow(1 - p, 3), r = ease * Math.hypot(W, H) * 0.62, fade = Math.sin(Math.min(1, p) * Math.PI);
    ctx.save(); ctx.beginPath(); ctx.arc(W * 0.5, H * 0.5, r, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(242,240,236,${(fade * 0.55).toFixed(3)})`; ctx.lineWidth = 1.25; ctx.stroke(); ctx.restore();
  };
  window.addEventListener('namma:wave-progress', (e) => {
    const p = e.detail?.p ?? 1;
    document.body.classList.toggle('ns-wave-intro', p < 0.34);
    drawWave(p);
  });

  // ==========================================================================
  // 4-STEP WASD AR ARROW SEQUENCE:
  //   1: GO STRAIGHT  ->  2: TURN RIGHT  ->  3: TURN RIGHT  ->  4: ARRIVED
  // ==========================================================================
  const STEPS = [
    { action: 'GO STRAIGHT', icon: '↑', sub: 'Walk straight down the aisle toward the stage', steer: 0.0,  dist: 14.0, pin: 'Stage Walkway' },
    { action: 'TURN RIGHT',  icon: '↱', sub: 'Turn right across the front of the stage',      steer: 0.95, dist: 8.5,  pin: 'Stage Right' },
    { action: 'TURN RIGHT',  icon: '↱', sub: 'Turn right again toward the Fire Extinguisher', steer: 1.05, dist: 3.5,  pin: 'Fire Extinguisher' },
    { action: 'ARRIVED',     icon: '✓', sub: 'You have reached the Fire Extinguisher',        steer: 0.0,  dist: 0.0,  pin: '' },
  ];

  let arOpen = false, arRaf = 0, stepIdx = 0, barHidden = false;
  let smoothSteer = 0, liveDist = 14.0, lastPos = null, lastTs = performance.now();

  const arRoot = document.createElement('div');
  arRoot.id = 'ns-ar-guide';
  arRoot.innerHTML = `
    <canvas id="ns-ar-canvas"></canvas>
    <div class="ns-ag-top">
      <div class="ns-ag-icon" id="ns-ag-icon">↑</div>
      <div class="ns-ag-copy">
        <div class="ns-ag-act" id="ns-ag-act">GO STRAIGHT</div>
        <div class="ns-ag-sub" id="ns-ag-sub">Walk straight down the aisle toward the stage</div>
      </div>
      <div class="ns-ag-dist" id="ns-ag-dist">14.0 m</div>
    </div>
    <div class="ns-ag-bar" id="ns-ag-bar">
      <button class="ns-ag-btn active" data-step="0">1 · Straight</button>
      <button class="ns-ag-btn" data-step="1">2 · Right</button>
      <button class="ns-ag-btn" data-step="2">3 · Right</button>
      <button class="ns-ag-btn" data-step="3">4 · Arrived</button>
      <button class="ns-ag-btn" id="ns-ag-hide" title="Press H to hide/show this bar for clean recording">Hide Bar (H)</button>
      <button class="ns-ag-btn" id="ns-ag-exit">✕ Exit</button>
    </div>
  `;

  const setStep = (idx) => {
    stepIdx = Math.max(0, Math.min(STEPS.length - 1, idx));
    const st = STEPS[stepIdx];
    liveDist = st.dist;
    const ic = arRoot.querySelector('#ns-ag-icon');
    ic.textContent = st.icon;
    ic.classList.toggle('done', stepIdx === 3);
    arRoot.querySelector('#ns-ag-act').textContent = st.action;
    arRoot.querySelector('#ns-ag-sub').textContent = st.sub;
    arRoot.querySelector('#ns-ag-dist').textContent = stepIdx === 3 ? '0.0 m' : `${liveDist.toFixed(1)} m`;
    arRoot.querySelectorAll('.ns-ag-btn[data-step]').forEach((b) => {
      b.classList.toggle('active', Number(b.getAttribute('data-step')) === stepIdx);
    });
  };

  const renderArrows = (ts) => {
    if (!arOpen) return;
    const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
    lastTs = ts;

    // Smoothly count down distance as user walks with WASD!
    const p = window.__NAMMA_BRIDGE?.getPos?.();
    if (p && stepIdx < 3) {
      if (lastPos) {
        const moved = Math.hypot(p.x - lastPos.x, p.z - lastPos.z);
        if (moved > 0.002 && moved < 2.0) {
          const minD = stepIdx === 0 ? 8.6 : (stepIdx === 1 ? 3.6 : 0.4);
          liveDist = Math.max(minD, liveDist - moved);
        }
      }
      lastPos = { x: p.x, z: p.z };
    }
    arRoot.querySelector('#ns-ag-dist').textContent = stepIdx === 3 ? '0.0 m' : `${liveDist.toFixed(1)} m`;

    const st = STEPS[stepIdx];
    smoothSteer += (st.steer - smoothSteer) * Math.min(1, dt * 6.0);

    const cv = arRoot.querySelector('#ns-ar-canvas'), ctx = cv.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5), W = innerWidth, H = innerHeight;
    if (cv.width !== Math.floor(W * dpr) || cv.height !== Math.floor(H * dpr)) {
      cv.width = Math.floor(W * dpr); cv.height = Math.floor(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    if (stepIdx < 3) {
      // Curved glowing AR floor ribbon + forward-gliding perspective chevrons
      const startX = W * 0.50, startY = H * 0.86;
      const endY = H * 0.54;
      const ctrlX = W * 0.50 + smoothSteer * W * 0.06;
      const ctrlY = (startY + endY) * 0.50;
      const endX = W * 0.50 + smoothSteer * W * 0.24;

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(startX, startY);
      ctx.quadraticCurveTo(ctrlX, ctrlY, endX, endY);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.26)';
      ctx.lineWidth = 48;
      ctx.lineCap = 'round';
      ctx.stroke();

      ctx.strokeStyle = 'rgba(224, 242, 254, 0.78)';
      ctx.lineWidth = 4;
      ctx.stroke();
      ctx.restore();

      // 4 smooth animated perspective chevrons gliding along the ribbon
      const flow = (ts * 0.00058) % 0.25;
      for (let i = 0; i < 4; i++) {
        const u = i * 0.25 + flow;
        const inv = 1 - u;
        const x = inv * inv * startX + 2 * inv * u * ctrlX + u * u * endX;
        const y = inv * inv * startY + 2 * inv * u * ctrlY + u * u * endY;
        const tx = 2 * inv * (ctrlX - startX) + 2 * u * (endX - ctrlX);
        const ty = 2 * inv * (ctrlY - startY) + 2 * u * (endY - ctrlY);
        const ang = Math.atan2(ty, tx) + Math.PI / 2;
        const sc = 1.18 - u * 0.62;
        const alpha = Math.sin(u * Math.PI) * 0.96;
        const wc = 46 * sc, hc = 16 * sc;

        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(ang);
        ctx.beginPath();
        ctx.moveTo(-wc, hc * 0.45);
        ctx.lineTo(0, -hc * 0.65);
        ctx.lineTo(wc, hc * 0.45);
        ctx.lineTo(wc * 0.72, hc * 0.90);
        ctx.lineTo(0, -hc * 0.05);
        ctx.lineTo(-wc * 0.72, hc * 0.90);
        ctx.closePath();
        ctx.fillStyle = `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
        ctx.fill();
        ctx.strokeStyle = `rgba(255, 255, 255, ${(alpha * 0.95).toFixed(3)})`;
        ctx.lineWidth = 1.8 * sc;
        ctx.stroke();
        ctx.restore();
      }
    } else {
      // Clean emerald arrival pulse
      const cy = H * 0.54 + Math.sin(ts * 0.004) * 5;
      ctx.save();
      ctx.translate(W * 0.5, cy);
      ctx.fillStyle = 'rgba(52, 211, 153, 0.20)';
      ctx.beginPath(); ctx.arc(0, 0, 42, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#34d399';
      ctx.beginPath(); ctx.arc(0, 0, 26, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#052e16';
      ctx.font = '800 26px sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('✓', 0, 1);
      ctx.restore();
    }

    arRaf = requestAnimationFrame(renderArrows);
  };

  const openGuide = () => {
    // Ensure old 3D seat-cutting ribbon stays OFF
    window.__NAMMA_AUTOWALK?.stop?.();
    arOpen = true;
    lastPos = null;
    lastTs = performance.now();
    smoothSteer = 0;
    setStep(0);
    document.body.classList.add('ns-ar-active');
    arRoot.classList.add('open');
    cancelAnimationFrame(arRaf);
    arRaf = requestAnimationFrame(renderArrows);
    showToast('Walk with WASD · Press F (or 1-4) for turns · H hides bottom bar');
  };

  const closeGuide = () => {
    arOpen = false;
    document.body.classList.remove('ns-ar-active');
    arRoot.classList.remove('open');
    cancelAnimationFrame(arRaf);
  };

  // Top-bar integration + cleanly hide side panels during AR Guide
  let injected = false, editShown = false;
  const syncTopBar = () => {
    const ld = document.querySelector('#loader, [id*="loader" i]');
    const frame = document.getElementById('ns-load-frame');
    if (ld && frame) {
      const hidden = getComputedStyle(ld).opacity === '0' || getComputedStyle(ld).display === 'none' || getComputedStyle(ld).visibility === 'hidden';
      frame.classList.toggle('done', hidden);
    }
    if (!injected) {
      const btns = Array.from(document.querySelectorAll('button'));
      const anchor = btns.find((b) => {
        const t = (b.innerText || '').trim().toLowerCase();
        const r = b.getBoundingClientRect();
        return r.top >= 0 && r.top < 110 && r.width > 20 && (t === 'places' || t === 'mobile ar' || t === 'zen');
      });
      if (anchor && anchor.parentElement) {
        const p = anchor.parentElement;
        Array.from(p.querySelectorAll('button')).forEach((b) => {
          if ((b.innerText || '').trim().toLowerCase().startsWith('edit')) {
            b.addEventListener('click', () => { editShown = !editShown; });
          }
        });
        const btn = document.createElement('button');
        btn.id = 'ns-top-autowalk';
        btn.className = 'ns-top-pill primary';
        btn.textContent = '▶ AR Arrows';
        btn.onclick = openGuide;
        p.insertBefore(btn, anchor);
        injected = true;
      }
    }
    const vSel = document.querySelector('select');
    if (vSel && !vSel.__nsBound) {
      vSel.__nsBound = true;
      vSel.addEventListener('change', () => {
        if (window.__NAMMA_SPA_NAV) return;
        const val = vSel.value || '';
        const isUploaded = val.startsWith('local_splat_') || vSel.selectedOptions?.[0]?.dataset?.uploaded === '1';
        if (isUploaded) return;
        if (val && val.toLowerCase() !== getVenueId()) {
          window.location.search = `?venue=${encodeURIComponent(val)}`;
        }
      });
    }
    document.querySelectorAll('div, aside, section, button').forEach((el) => {
      if (el.id === 'ns-ar-guide' || el.closest('#ns-ar-guide, header, nav')) return;
      const t = (el.innerText || '').trim();
      const r = el.getBoundingClientRect();
      if (r.width > 120 && r.width < 380 && r.height > 120 && r.height < 480) {
        if (/^FLOOR MAP\b/i.test(t) || /^LANDMARKS & POIS\b/i.test(t)) el.classList.add('ns-native-chrome');
      } else if (t === '?' && r.width < 60 && r.bottom > innerHeight - 100) {
        el.classList.add('ns-native-chrome');
      }
      if (el.tagName === 'DIV' && el.children.length >= 4 && el.children.length <= 14) {
        if (/Calibrate/.test(t) && /IndoorGML/.test(t) && r.height > 24 && r.height < 90 && r.bottom > innerHeight - 120) {
          el.classList.add('ns-native-chrome');
          el.classList.toggle('ns-dev-bar-hidden', !editShown);
        }
      }
    });
  };

  const mount = () => {
    const loadFrame = document.createElement('div'); loadFrame.id = 'ns-load-frame';
    document.body.appendChild(loadFrame);
    document.body.appendChild(fxCanvas);
    document.body.appendChild(toast);
    document.body.appendChild(arRoot);

    arRoot.querySelectorAll('.ns-ag-btn[data-step]').forEach((b) => {
      b.onclick = () => setStep(Number(b.getAttribute('data-step')));
    });
    arRoot.querySelector('#ns-ag-hide').onclick = () => {
      barHidden = !barHidden;
      arRoot.querySelector('#ns-ag-bar').classList.toggle('hidden-bar', barHidden);
    };
    arRoot.querySelector('#ns-ag-exit').onclick = closeGuide;

    setTimeout(() => { if (waveP >= 0.99) document.body.classList.remove('ns-wave-intro'); }, 2400);
    setInterval(syncTopBar, 250);
    syncTopBar();
  };

  if (document.readyState === 'loading') window.addEventListener('DOMContentLoaded', mount);
  else mount();

  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
    if (e.key === 'F2') { editShown = !editShown; return; }
    if (arOpen) {
      if (e.key === 'Escape') { closeGuide(); return; }
      if (e.key === '1') { setStep(0); return; }
      if (e.key === '2') { setStep(1); return; }
      if (e.key === '3') { setStep(2); return; }
      if (e.key === '4') { setStep(3); return; }
      if (e.key === 'f' || e.key === 'F' || e.key === 'ArrowRight') {
        e.preventDefault(); setStep(Math.min(3, stepIdx + 1)); return;
      }
      if (e.key === 'ArrowLeft') {
        e.preventDefault(); setStep(Math.max(0, stepIdx - 1)); return;
      }
      if (e.key === 'h' || e.key === 'H') {
        barHidden = !barHidden;
        arRoot.querySelector('#ns-ag-bar').classList.toggle('hidden-bar', barHidden);
        return;
      }
    } else {
      if (e.key === 'Escape') document.body.classList.remove('ns-zen-on');
      else if (e.shiftKey && (e.key === 'W' || e.key === 'w')) { e.preventDefault(); window.__NAMMA_BRIDGE?.triggerFppWave?.(); }
    }
  });
})();