"use strict";

// Teto de arquivos por categoria (espelha o MAX_CALIBRACAO/MAX_TESTE do backend).
const MAX_ARQUIVOS = 200;

// ===================== Navegação por abas =====================
const tabs = document.querySelectorAll(".tab");
const paineis = document.querySelectorAll(".painel");

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    const alvo = tab.dataset.tab;
    tabs.forEach((t) => t.classList.toggle("active", t === tab));
    paineis.forEach((p) =>
      p.classList.toggle("active", p.id === `painel-${alvo}`)
    );
  });
});

// ===================== Configuração de cada painel =====================
// Cada painel (prnu, lrd, ca) é um <form> com data-endpoint e data-modo.
// A seleção de arquivos (clique + arrastar/soltar) é mantida por painel.

function configurarPainel(form) {
  const modo = form.dataset.modo;
  const endpoint = form.dataset.endpoint;

  // Estado dos arquivos por dropzone deste painel.
  const estado = {};

  form.querySelectorAll(".dropzone").forEach((dz) => {
    const chave = dz.dataset.dz; // ex.: "prnu-calibracao"
    const input = dz.querySelector("input[type=file]");
    const lista = dz.querySelector(".file-list");
    estado[chave] = [];

    function renderizar() {
      lista.innerHTML = "";
      estado[chave].forEach((f) => {
        const li = document.createElement("li");
        li.textContent = `${f.name} (${(f.size / 1024).toFixed(0)} KB)`;
        lista.appendChild(li);
      });
    }

    input.addEventListener("change", () => {
      estado[chave] = Array.from(input.files);
      renderizar();
    });

    ["dragenter", "dragover"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.remove("dragover");
      })
    );
    dz.addEventListener("drop", (e) => {
      const arquivos = Array.from(e.dataTransfer.files).filter((f) =>
        /\.(jpe?g|png)$/i.test(f.name)
      );
      estado[chave] = arquivos;
      renderizar();
    });
  });

  // Elementos de status/resultado deste painel.
  const painel = form.closest(".painel");
  const btn = form.querySelector(".btn-analisar");
  const statusCard = painel.querySelector(".status-card");
  const loader = painel.querySelector(".loader");
  const erroBox = painel.querySelector(".erro");
  const resultadoCard = painel.querySelector(".resultado-card");

  function mostrarErro(msg) {
    statusCard.hidden = false;
    loader.hidden = true;
    erroBox.hidden = false;
    erroBox.textContent = msg;
  }

  const calibKey = `${modo}-calibracao`;
  const testeKey = `${modo}-teste`;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const calib = estado[calibKey] || [];
    const teste = estado[testeKey] || [];

    if (calib.length === 0) {
      mostrarErro("Selecione ao menos uma imagem de calibração.");
      return;
    }
    if (teste.length === 0) {
      mostrarErro("Selecione ao menos uma imagem de teste.");
      return;
    }
    if (calib.length > MAX_ARQUIVOS || teste.length > MAX_ARQUIVOS) {
      mostrarErro(`Máximo de ${MAX_ARQUIVOS} imagens por categoria.`);
      return;
    }

    const fd = new FormData();
    calib.forEach((f) => fd.append("calibracao", f));
    teste.forEach((f) => fd.append("teste", f));
    const thr = form.querySelector("input[name=threshold]");
    if (thr) fd.append("threshold", thr.value);

    btn.disabled = true;
    statusCard.hidden = false;
    erroBox.hidden = true;
    loader.hidden = false;
    resultadoCard.hidden = true;

    try {
      const resp = await fetch(endpoint, { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        mostrarErro(data.erro || "Erro inesperado na análise.");
        return;
      }
      statusCard.hidden = true;
      resultadoCard.hidden = false;
      renderizadores[modo](resultadoCard, data);
    } catch (err) {
      mostrarErro("Falha de comunicação com o servidor: " + err.message);
    } finally {
      btn.disabled = false;
      loader.hidden = true;
    }
  });
}

// ===================== Renderizadores por algoritmo =====================
function badge(veredito) {
  const span = document.createElement("span");
  const v = (veredito || "").toUpperCase();
  if (v === "POSITIVO") {
    span.className = "badge pos";
    span.textContent = "POSITIVO";
  } else if (v === "NEGATIVO") {
    span.className = "badge neg";
    span.textContent = "NEGATIVO";
  } else if (v === "INCONCLUSIVO") {
    span.className = "badge inc";
    span.textContent = "INCONCLUSIVO";
  } else {
    span.className = "badge err";
    span.textContent = veredito || "—";
  }
  return span;
}

const renderizadores = {
  // -------- PRNU: tabela por imagem, veredito mesma/outra câmera --------
  prnu(card, data) {
    card.querySelector(".resumo").textContent =
      `Calibração: ${data.total_calibracao} · Teste: ${data.total_teste} · ` +
      `Limiar: ${data.threshold} · Positivos: ${data.positivos} · Negativos: ${data.negativos}`;

    const tbody = card.querySelector("tbody");
    tbody.innerHTML = "";
    data.resultados.forEach((r) => {
      const tr = document.createElement("tr");

      const tdArq = document.createElement("td");
      tdArq.textContent = r.arquivo;
      tr.appendChild(tdArq);

      const tdCorr = document.createElement("td");
      tdCorr.className = "mono";
      tdCorr.textContent = r.erro ? "—" : Number(r.correlacao).toFixed(6);
      tr.appendChild(tdCorr);

      const tdVer = document.createElement("td");
      if (r.erro) {
        tdVer.appendChild(badge("ERRO: " + r.erro));
      } else {
        tdVer.appendChild(badge(r.mesma_camera ? "POSITIVO" : "NEGATIVO"));
      }
      tr.appendChild(tdVer);
      tbody.appendChild(tr);
    });
  },

  // -------- LRD: veredito único do conjunto de teste --------
  lrd(card, data) {
    const partes = [
      `Calibração: ${data.total_calibracao}`,
      `Teste: ${data.total_teste}`,
      `Limiar: ${data.threshold}`,
      `Erro de calibração: ${Number(data.erro_calibracao).toFixed(4)} px`,
    ];
    if (data.score !== null && data.score !== undefined) {
      partes.push(`Score: ${Number(data.score).toFixed(4)}`);
    }
    if (data.erro_reprojecao_teste !== null && data.erro_reprojecao_teste !== undefined) {
      partes.push(`Reprojeção teste: ${Number(data.erro_reprojecao_teste).toFixed(4)} px`);
    }
    card.querySelector(".resumo").textContent = partes.join(" · ");

    const box = card.querySelector(".veredito-unico");
    box.innerHTML = "";
    box.appendChild(badge(data.veredito));
    if (data.detalhe) {
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = data.detalhe;
      box.appendChild(p);
    }
  },

  // -------- CA: tabela por imagem, 3 vereditos --------
  ca(card, data) {
    card.querySelector(".resumo").textContent =
      `Calibração: ${data.total_calibracao} · Teste: ${data.total_teste} · ` +
      `Limiar: ${data.threshold} · Positivos: ${data.positivos} · ` +
      `Negativos: ${data.negativos} · Inconclusivos: ${data.inconclusivos}`;

    const tbody = card.querySelector("tbody");
    tbody.innerHTML = "";
    data.resultados.forEach((r) => {
      const tr = document.createElement("tr");

      const tdArq = document.createElement("td");
      tdArq.textContent = r.arquivo;
      tr.appendChild(tdArq);

      const tdScore = document.createElement("td");
      tdScore.className = "mono";
      tdScore.textContent =
        r.score === null || r.score === undefined ? "—" : Number(r.score).toFixed(4);
      tr.appendChild(tdScore);

      const tdVer = document.createElement("td");
      if (r.erro) {
        tdVer.appendChild(badge("ERRO: " + r.erro));
      } else {
        tdVer.appendChild(badge(r.veredito));
        if (r.detalhe) {
          const p = document.createElement("div");
          p.className = "hint";
          p.textContent = r.detalhe;
          tdVer.appendChild(p);
        }
      }
      tr.appendChild(tdVer);
      tbody.appendChild(tr);
    });
  },
};

// ===================== Inicialização =====================
document.querySelectorAll("form[data-modo]").forEach(configurarPainel);
