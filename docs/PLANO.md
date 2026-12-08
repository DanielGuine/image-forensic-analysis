# Plano: identificação individual de webcam por PRNU

## 1. Inspeção do repositório
| Item | Achado |
|---|---|
| Backend | **Flask** (`app.py`) + gunicorn, Flask-Limiter, 1 worker/8 threads, Cloud Run (`Dockerfile`, `cloudbuild.yaml`) |
| Frontend | `templates/index.html`, `static/app.js`, `static/style.css` (CSP restritiva `'self'`) |
| Algoritmo atual | `analisador.py`: Wiener 3×3 + remoção de média linha/coluna, fingerprint = **média simples** dos resíduos, **Pearson** com **center crop** |
| Fluxo atual | Usuário envia fotos de calibração + teste a cada requisição; não há fingerprint persistido |
| Dependências | numpy, scipy, opencv-python-headless (sem PyWavelets, sem OpenCV GUI) |
| Ambiente local | Python 3.10.7 (Docker usa 3.12) |

**Divergências com o pedido**
1. Backend é Flask, não FastAPI → **mantenho Flask** (preserva a aplicação implantada). FastAPI não será usado.
2. O algoritmo atual viola o item 5.3 (média simples, Pearson sem modelo multiplicativo, center crop). **Não será alterado**: o fluxo atual continua funcionando; o novo módulo é independente.
3. `analisador.py` e o endpoint `/api/analisar` ficam intocados.

## 2. Arquitetura proposta
Novo pacote `prnu/` (sem dependência de Flask) + CLIs + um blueprint pequeno.

```
prnu/
  config.py         parâmetros e versão do algoritmo
  imageio.py        detecção de formato real (magic bytes), leitura sem recompressão, QC
  extraction.py     resíduo W = I - F(I) (wavelet + Wiener no domínio de Fourier), zero-mean
  fingerprint.py    estimador MLE, salvar/carregar NPZ + metadados
  alignment.py      busca de deslocamento/recorte por correlação cruzada FFT; escala (grade discreta)
  compare.py        NCC, PCE, controle de qualidade, classificação, seleção do fingerprint
  capture.py        OpenCV: detectar webcams, formatos, resolução, captura PNG + JSON de log
cli/
  capture_cli.py    listar/capturar
  enroll_cli.py     enroll direct (PNGs) / jpeg (pasta do app Câmera) -> .npz
  compare_cli.py    comparar uma imagem
  evaluate.py       avaliação (Accuracy, Precision, Recall, FAR, FRR) + calibração de limiares
webapp/identify.py  blueprint Flask: POST /api/identificar
tests/              testes sintéticos (PRNU simulado) para validar a matemática
docs/METODOLOGIA.md matemática, limitações, instruções Windows/Linux
```

## 3. Metodologia matemática
- Modelo: \(I = I_0(1+K) + \Theta\). Resíduo \(W = I - F(I)\), com \(F\) = denoiser wavelet (Mihçak/Lukáš et al. 2006).
- Fingerprint (MLE): \(\hat K = \dfrac{\sum_i W_i I_i}{\sum_i I_i^2}\), seguido de remoção de padrões de linha/coluna e filtro de Wiener em Fourier.
- Detecção: \(\rho = \mathrm{NCC}(W_q,\; \hat K\, I_q)\) (e não correlação de imagens RGB).
- \(\mathrm{PCE}=\dfrac{\rho_{peak}^2}{\frac{1}{mn-|N|}\sum_{s\notin N}\rho(s)^2}\), com correlação cruzada circular via FFT, vizinhança \(N\) excluída ao redor do pico (Goljan/Fridrich).
- Cada fingerprint (Direct e JPEG) é estimado separadamente; escala de cinza/canal verde, mesmo pré-processamento.
- Classificação: MATCH / NO MATCH / INCONCLUSIVE; **limiares calibrados por `evaluate.py`** com dados reais — sem valores universais. Até haver calibração, o sistema reportará só INCONCLUSIVE ou usará valores explicitamente marcados como "não calibrados" (PCE ≈ 60 é referência da literatura, não garantia).
- QC: tamanho mínimo, nitidez (variância do Laplaciano), qualidade JPEG estimada (tabelas de quantização), área de sobreposição mínima.

## 4. Integração web
`POST /api/identificar` (arquivo único JPG/PNG): limite de tamanho, validação por magic bytes + decodificação, limite de MP, rate limit existente, arquivo temporário apagado ao fim, mensagens de erro seguras. Fingerprints ficam **fora de `static/`**, em diretório configurável (`FINGERPRINT_DIR`), excluídos do git; no Cloud Run exigem montagem de volume/secret ou inclusão na imagem privada (a decidir). Pequena seção nova na UI, sem refazer a existente.

## 5. Dependências / riscos
- Adicionar **PyWavelets** (e opcionalmente `opencv-python` para captura local; o servidor continua headless). Requisitos separados: `requirements.txt` (servidor) e `requirements-capture.txt`.
- Webcams normalmente entregam frames já processados (ISP, demosaicing, às vezes MJPG); OpenCV nem sempre consegue forçar YUY2 (depende do backend DSHOW/MSMF/V4L2). PNG ≠ RAW — será documentado.
- Câmera do Windows pode aplicar processamento/escala diferente; o fingerprint JPEG vale só para esse pipeline.
- A validação experimental real **exige as imagens de várias webcams físicas** (incluindo mesmo modelo). Não tenho acesso; vou fornecer o script e testes sintéticos, e **não inventarei métricas**.
- Alinhamento por recorte/deslocamento via PCE; escala suportada apenas em grade discreta (custo alto), recortes/escala arbitrários podem resultar em INCONCLUSIVE.

## 6. Ordem de implementação
1. `prnu/` extração + fingerprint + testes sintéticos
2. `capture.py` + CLI de captura
3. CLIs de cadastro (Direct/JPEG) com NPZ + metadados
4. `compare.py` + alinhamento + QC; validar com dados sintéticos
5. `evaluate.py` (calibração e métricas)
6. Blueprint Flask + UI mínima
7. Documentação
