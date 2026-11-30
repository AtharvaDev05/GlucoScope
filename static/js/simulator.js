/**
 * Interactive "What-If" Lifestyle Simulator on result.html.
 * Debounces slider updates and calls POST /api/v1/predict to refresh
 * the 0-100 risk score, 3-class probabilities, derived ratios, and SHAP drivers.
 */

(function () {
  const simRoot = document.getElementById("what-if-simulator");
  if (!simRoot) return;

  const initialInput = JSON.parse(simRoot.dataset.initialInput || "{}");
  let currentPayload = { ...initialInput };
  let debounceTimer = null;

  const sliders = simRoot.querySelectorAll("input[type='range'][data-field]");
  const statusEl = document.getElementById("sim-status");
  const resetBtn = document.getElementById("sim-reset-btn");

  function badgeClassForStage(stage) {
    if (stage === "Non Diabetic") return "badge badge-normal";
    if (stage === "Prediabetic") return "badge badge-borderline";
    return "badge badge-high";
  }

  function updateUI(data) {
    const scoreEl = document.getElementById("overview-risk-score");
    const stageEl = document.getElementById("overview-stage-badge");
    const circleEl = document.getElementById("overview-risk-circle");

    if (scoreEl) scoreEl.textContent = Number(data.risk_score).toFixed(1);
    if (stageEl) {
      stageEl.textContent = data.predicted_class;
      stageEl.className = badgeClassForStage(data.predicted_class);
    }
    if (circleEl) {
      const color =
        data.predicted_class === "Non Diabetic"
          ? "var(--normal)"
          : data.predicted_class === "Prediabetic"
          ? "var(--borderline)"
          : "var(--high)";
      circleEl.style.borderColor = color;
    }

    const pNon = (data.probabilities["Non Diabetic"] * 100).toFixed(1);
    const pPre = (data.probabilities["Prediabetic"] * 100).toFixed(1);
    const pDia = (data.probabilities["Diabetic"] * 100).toFixed(1);

    const segNon = document.getElementById("prob-seg-normal");
    const segPre = document.getElementById("prob-seg-prediab");
    const segDia = document.getElementById("prob-seg-diab");
    if (segNon) segNon.style.width = `${pNon}%`;
    if (segPre) segPre.style.width = `${pPre}%`;
    if (segDia) segDia.style.width = `${pDia}%`;

    const txtNon = document.getElementById("prob-text-normal");
    const txtPre = document.getElementById("prob-text-prediab");
    const txtDia = document.getElementById("prob-text-diab");
    if (txtNon) txtNon.textContent = `${pNon}%`;
    if (txtPre) txtPre.textContent = `${pPre}%`;
    if (txtDia) txtDia.textContent = `${pDia}%`;

    if (data.derived_ratios) {
      const tgHdl = document.getElementById("sim-tg-hdl");
      const nonHdl = document.getElementById("sim-non-hdl");
      if (tgHdl) tgHdl.textContent = data.derived_ratios.TG_HDL_Ratio;
      if (nonHdl) nonHdl.textContent = data.derived_ratios.Non_HDL_Chol;
    }

    if (window.renderShapChart && data.shap_contributions) {
      window.renderShapChart("shap-chart-container", data.shap_contributions);
    }
  }

  async function runSimulation() {
    if (statusEl) statusEl.textContent = "Recalculating...";
    try {
      const resp = await fetch("/api/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(currentPayload),
      });
      if (!resp.ok) {
        if (statusEl) statusEl.textContent = "Validation error";
        return;
      }
      const data = await resp.json();
      updateUI(data);
      if (statusEl) statusEl.textContent = "Live simulation active";
    } catch (err) {
      if (statusEl) statusEl.textContent = "Network error";
    }
  }

  sliders.forEach((slider) => {
    slider.addEventListener("input", () => {
      const field = slider.dataset.field;
      const val = parseFloat(slider.value);
      currentPayload[field] = val;
      const valDisplay = document.getElementById(`sim-val-${field}`);
      if (valDisplay) valDisplay.textContent = val;

      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(runSimulation, 180);
    });
  });

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      currentPayload = { ...initialInput };
      sliders.forEach((slider) => {
        const field = slider.dataset.field;
        if (initialInput[field] !== undefined) {
          slider.value = initialInput[field];
          const valDisplay = document.getElementById(`sim-val-${field}`);
          if (valDisplay) valDisplay.textContent = initialInput[field];
        }
      });
      runSimulation();
    });
  }
})();
