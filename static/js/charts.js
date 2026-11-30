/**
 * Renders the horizontal diverging SHAP feature attribution chart
 * and longitudinal SVG risk trend chart.
 */

window.renderShapChart = function (containerId, contributions) {
  const container = document.getElementById(containerId);
  if (!container) return;

  if (!contributions || contributions.length === 0) {
    container.innerHTML = '<p class="muted">No SHAP feature attributions available.</p>';
    return;
  }

  const maxAbs = Math.max(
    0.01,
    ...contributions.map((c) => Math.abs(c.shap_value || 0))
  );

  container.innerHTML = contributions
    .map((item) => {
      const val = Number(item.shap_value || 0);
      const widthPct = Math.min(50, (Math.abs(val) / maxAbs) * 50).toFixed(1);
      const isPos = val >= 0;
      const sign = isPos ? "+" : "";
      const colorClass = isPos ? "pos" : "neg";
      const valText = item.value !== null && item.value !== undefined ? ` (${item.value})` : "";

      return `
        <div class="shap-row">
          <div title="${item.label}">${item.label}${valText}</div>
          <div class="shap-track">
            <div class="shap-center"></div>
            <div class="shap-bar ${colorClass}" style="width: ${widthPct}%;"></div>
          </div>
          <div style="text-align:right; font-weight:600; color:${isPos ? "var(--high)" : "var(--normal)"};">
            ${sign}${val.toFixed(3)}
          </div>
        </div>
      `;
    })
    .join("");
};

window.renderHistoryTrend = function (svgId, points) {
  const svg = document.getElementById(svgId);
  if (!svg || !points || points.length < 2) return;

  const ordered = [...points].reverse(); // oldest -> newest
  const w = 680;
  const h = 170;
  const pad = 28;
  const stepX = (w - pad * 2) / Math.max(1, ordered.length - 1);

  const coords = ordered.map((pt, idx) => {
    const x = pad + idx * stepX;
    const y = h - pad - ((Math.max(0, Math.min(100, pt.risk_score)) / 100) * (h - pad * 2));
    return { x, y, ...pt };
  });

  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const circles = coords
    .map(
      (c) =>
        `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4.5" fill="var(--primary)">
          <title>${c.created_at}: ${c.risk_score}/100 (${c.predicted_class})</title>
        </circle>
        <text x="${c.x.toFixed(1)}" y="${(c.y - 9).toFixed(1)}" text-anchor="middle" font-size="10" fill="var(--text)">${c.risk_score}</text>`
    )
    .join("");

  svg.innerHTML = `
    <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="var(--border)" />
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="var(--border)" />
    <polyline fill="none" stroke="var(--primary)" stroke-width="2.5" points="${polyline}" />
    ${circles}
  `;
};
