(() => {
  const form = document.getElementById("form-identificar");
  if (!form) return;
  const erro = document.getElementById("identificar-erro");
  const out = document.getElementById("identificar-resultado");
  const btn = document.getElementById("btn-identificar");

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    erro.hidden = true;
    out.hidden = true;
    btn.disabled = true;
    try {
      const resp = await fetch("/api/identificar", { method: "POST", body: new FormData(form) });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.erro || "Falha na identificação.");
      const fmt = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(4));
      const linhas = [
        `Classificação: ${data.classificacao}`,
        `Fingerprint: ${data.fingerprint} (formato detectado: ${data.formato_detectado})`,
        `NCC: ${fmt(data.ncc)}`,
        `PCE: ${fmt(data.pce)}`,
        `Limiares calibrados: ${data.calibrado ? "sim" : "não"}`,
      ];
      if (data.motivos && data.motivos.length) linhas.push("Observações: " + data.motivos.join("; "));
      out.textContent = linhas.join("\n");
      out.hidden = false;
    } catch (e) {
      erro.textContent = e.message;
      erro.hidden = false;
    } finally {
      btn.disabled = false;
    }
  });
})();
