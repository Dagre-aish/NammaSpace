(() => {
  if (document.getElementById("ns-wave-dock")) return;

  const params = new URLSearchParams(window.location.search);
  const currentVenue = (params.get("venue") || "iitb_auditorium").toLowerCase();
  const isFloor = currentVenue.includes("floor");

  // Subtle ambient wave hairline
  const aura = document.createElement("div");
  aura.id = "ns-wave-aura";
  document.body.appendChild(aura);

  // Floating Luminous Wave Dock
  const dock = document.createElement("div");
  dock.id = "ns-wave-dock";
  dock.innerHTML = `
    <div class="ns-wave-brand">
      <span class="ns-wave-dot"></span>
      <span class="ns-wave-title">NAMMA WAVE</span>
    </div>
    <canvas id="ns-wave-canvas" width="256" height="56" aria-hidden="true"></canvas>
    <div class="ns-wave-venues">
      <button class="ns-venue-btn ${!isFloor ? "active" : ""}" data-venue="iitb_auditorium">IITB Auditorium</button>
      <button class="ns-venue-btn ${isFloor ? "active" : ""}" data-venue="iitb_floor">IITB Floor</button>
    </div>
    <span class="ns-wave-meta">${isFloor ? "65K · ULTRA" : "50K · ULTRA"}</span>
  `;
  document.body.appendChild(dock);

  dock.querySelectorAll(".ns-venue-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-venue");
      const url = new URL(window.location.href);
      url.searchParams.set("venue", target);
      window.location.href = url.toString();
    });
  });

  // Press 'H' outside text inputs to toggle dock cleanly during presentation
  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
    if (e.key === "h" || e.key === "H") dock.classList.toggle("is-hidden");
  });

  // Softly restyle any lime-green Walk Mode pill to Stage Gold once mounted
  const harmonizePills = () => {
    document.querySelectorAll("button").forEach((b) => {
      if (b.closest("#ns-wave-dock")) return;
      const txt = (b.textContent || "").trim();
      if (/^(Walk Mode|Free Fly)$/i.test(txt)) {
        b.style.background = "linear-gradient(135deg, rgba(240,190,115,0.22), rgba(217,148,66,0.18))";
        b.style.borderColor = "rgba(226, 168, 87, 0.55)";
        b.style.color = "#F6D399";
      }
    });
  };
  setTimeout(harmonizePills, 400);
  setTimeout(harmonizePills, 1500);

  // Dual-harmonic spatial wave animation reacting smoothly to user motion
  const canvas = document.getElementById("ns-wave-canvas");
  const ctx = canvas.getContext("2d");
  let phase = 0;
  let energy = 0.28;
  let targetEnergy = 0.28;

  const boost = (amt) => {
    targetEnergy = Math.min(1.0, Math.max(targetEnergy, amt));
  };
  window.addEventListener("pointermove", () => boost(0.62), { passive: true });
  window.addEventListener("wheel", () => boost(0.85), { passive: true });
  window.addEventListener("keydown", (e) => {
    if (["w", "a", "s", "d", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.key)) {
      boost(0.95);
    }
  });

  const draw = () => {
    const w = canvas.width;
    const h = canvas.height;
    const mid = h / 2;
    energy += (targetEnergy - energy) * 0.08;
    targetEnergy += (0.28 - targetEnergy) * 0.035;
    phase += 0.045 + energy * 0.065;

    ctx.clearRect(0, 0, w, h);

    const drawWave = (amp, freq, speedMul, color, width) => {
      ctx.beginPath();
      for (let x = 0; x <= w; x += 2) {
        const norm = x / w;
        const env = Math.sin(norm * Math.PI); // Smooth tapered ends
        const y = mid + Math.sin(norm * Math.PI * freq + phase * speedMul) * amp * env;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.stroke();
    };

    // Soft cyan secondary harmonic + warm gold primary auditorium wave
    drawWave(10 * energy, 3.2, -0.85, "rgba(56, 189, 248, 0.55)", 2.2);
    drawWave(15 * energy, 2.4, 1.0, "rgba(226, 168, 87, 0.92)", 2.8);
    drawWave(6 * energy, 5.0, 1.4, "rgba(244, 241, 234, 0.35)", 1.3);

    requestAnimationFrame(draw);
  };
  requestAnimationFrame(draw);
})();