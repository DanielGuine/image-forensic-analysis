"use strict";

// Teto de arquivos por categoria (espelha o MAX_CALIBRACAO/MAX_TESTE do backend).
const MAX_ARQUIVOS = 30;

// Mantém o estado dos arquivos selecionados por zona, já que combinamos
// seleção via clique com arrastar-e-soltar.
const estado = {
  calibracao: [],
  teste: [],
};

function configurarDropzone(zonaId, inputId, listaId, chave) {
  const dz = document.getElementById(zonaId);
  const input = document.getElementById(inputId);
  const lista = document.getElementById(listaId);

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
}

configurarDropzone("dz-calibracao", "calibracao", "list-calibracao", "calibracao");
configurarDropzone("dz-teste", "teste", "list-teste", "teste");

const form = document.getElementById("form");
const btn = document.getElementById("btn-analisar");
const statusCard = document.getElementById("status-card");
const loader = document.getElementById("loader");
const erroBox = document.getElementById("erro");
const resultadoCard = document.getElementById("resultado-card");
const resumo = document.getElementById("resumo");
const tabelaBody = document.getElementById("tabela-body");

function mostrarErro(msg) {
  statusCard.hidden = false;
  loader.hidden = true;
  erroBox.hidden = false;
  erroBox.textContent = msg;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  if (estado.calibracao.length === 0) {
    mostrarErro("Selecione ao menos uma imagem de calibração.");
    return;
  }
  if (estado.teste.length === 0) {
    mostrarErro("Selecione ao menos uma imagem de teste.");
    return;
  }
  // Limites espelham os do servidor (que continua sendo a autoridade).
  if (estado.calibracao.length > MAX_ARQUIVOS) {
    mostrarErro(`Máximo de ${MAX_ARQUIVOS} imagens de calibração por análise.`);
    return;
  }
  if (estado.teste.length > MAX_ARQUIVOS) {
    mostrarErro(`Máximo de ${MAX_ARQUIVOS} imagens de teste por análise.`);
    return;
  }

  const fd = new FormData();
  estado.calibracao.forEach((f) => fd.append("calibracao", f));
  estado.teste.forEach((f) => fd.append("teste", f));
  fd.append("threshold", document.getElementById("threshold").value);

  // Estado de carregamento.
  btn.disabled = true;
  statusCard.hidden = false;
  erroBox.hidden = true;
  loader.hidden = false;
  resultadoCard.hidden = true;

  try {
    const resp = await fetch("/api/analisar", { method: "POST", body: fd });
    const data = await resp.json();

    if (!resp.ok) {
      mostrarErro(data.erro || "Erro inesperado na análise.");
      return;
    }

    renderizarResultado(data);
  } catch (err) {
    mostrarErro("Falha de comunicação com o servidor: " + err.message);
  } finally {
    btn.disabled = false;
    loader.hidden = true;
  }
});

function renderizarResultado(data) {
  statusCard.hidden = true;
  resultadoCard.hidden = false;

  resumo.textContent =
    `Calibração: ${data.total_calibracao} imagem(ns) · ` +
    `Teste: ${data.total_teste} · Limiar: ${data.threshold} · ` +
    `Positivos: ${data.positivos} · Negativos: ${data.negativos}`;

  tabelaBody.innerHTML = "";
  data.resultados.forEach((r) => {
    const tr = document.createElement("tr");

    const tdArquivo = document.createElement("td");
    tdArquivo.textContent = r.arquivo;
    tr.appendChild(tdArquivo);

    const tdCorr = document.createElement("td");
    tdCorr.className = "mono";
    tdCorr.textContent = r.erro ? "—" : Number(r.correlacao).toFixed(6);
    tr.appendChild(tdCorr);

    const tdVeredito = document.createElement("td");
    const badge = document.createElement("span");
    if (r.erro) {
      badge.className = "badge err";
      badge.textContent = "ERRO: " + r.erro;
    } else if (r.mesma_camera) {
      badge.className = "badge pos";
      badge.textContent = "Mesma câmera";
    } else {
      badge.className = "badge neg";
      badge.textContent = "Outra câmera";
    }
    tdVeredito.appendChild(badge);
    tr.appendChild(tdVeredito);

    tabelaBody.appendChild(tr);
  });
}
