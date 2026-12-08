# Identificação individual de webcam por PRNU — metodologia e uso

## Visão geral
Dois fingerprints independentes da mesma webcam física:

| Fingerprint | Origem das imagens de cadastro | Usado para |
|---|---|---|
| `fingerprint_direct.npz` | PNGs capturados via Python/OpenCV | imagens PNG recebidas |
| `fingerprint_jpeg.npz` | JPGs originais do app **Câmera do Windows** | imagens JPG/JPEG recebidas |

> A seleção é uma **convenção de aquisição** (PNG = fluxo direto, JPG = app Câmera). A
> extensão/formato **não comprova** a origem: um JPG de outro aplicativo pode ter pipeline
> diferente do usado no cadastro. `Comparator.compare(path, pipeline=...)` já aceita a
> informação explícita do pipeline para uso futuro.

## Limitações da captura
- **PNG não é RAW.** Ele só preserva sem perdas o frame entregue ao OpenCV. ISP da câmera,
  demosaicing, redução de ruído, nitidez e a conversão YUY2→BGR ocorrem antes.
- O OpenCV nem sempre consegue forçar o formato pedido (DirectShow/MSMF/V4L2 variam); o formato
  negociado é relido e gravado em `capture_log.json`.
- O fingerprint JPEG representa o pipeline de captura do app Câmera durante o cadastro
  (resolução, ISP, compressão). Alterações no app/driver podem invalidá-lo.

## Matemática
Modelo multiplicativo: \(I = I_0(1+K) + \Theta\).

1. **Resíduo:** \(W = I - F(I)\). \(F\) é um denoiser wavelet (db8, 4 níveis) com estimação
   adaptativa da variância local (Mihçak; Lukáš–Fridrich–Goljan 2006): coeficientes de detalhe
   \(c \leftarrow c\,v/(v+\sigma_0^2)\), \(v=\min_w\max(0,\overline{c^2}_w-\sigma_0^2)\), janelas 3/5/7/9,
   \(\sigma_0=5\). O filtro remove a cena (conteúdo de baixa/média frequência) para que sobre
   principalmente \(I_0 K + \Theta\).
2. **Pós-processamento:** zera a média de linhas/colunas (padrões de leitura/blocos) e pixels saturados.
3. **Estimador MLE** (Chen et al. 2008): \(\hat K = \sum_i W_i I_i / \sum_i I_i^2\), depois média de
   linhas/colunas zerada e Wiener no domínio de Fourier (variante simplificada de Goljan/Fridrich)
   para atenuar padrões periódicos (grade 8×8 do JPEG).
4. **NCC:** \(\rho = \frac{\langle X - \bar X,\; Y-\bar Y\rangle}{\|X-\bar X\|\,\|Y-\bar Y\|}\) com
   \(X=W_q\) e \(Y=I_q\hat K\) (nunca duas imagens RGB).
5. **PCE:** \(\mathrm{PCE} = \mathrm{sign}(c_p)\,c_p^2 \big/ \big(\tfrac{1}{mn-|N|}\sum_{s\notin N}c(s)^2\big)\), com
   \(c(s)\) correlação cruzada circular normalizada (FFT) e \(N\) vizinhança 11×11 do pico.

Escala de cinza (BT.601) é usada em ambos os caminhos — escolha de simplicidade.

## Alinhamento e dimensões
- Mesmas dimensões: correlação circular completa (a busca do pico absorve deslocamentos).
- Dimensões diferentes: busca de deslocamento por correlação normalizada na região de sobreposição
  (recorte/deslocamento, sem center crop), exigindo sobreposição mínima (25% do menor).
- Mesma proporção e tamanho diferente: tenta também reescalar a imagem para a resolução do
  fingerprint e mantém o candidato de maior PCE. Não há busca de escala arbitrária nem rotação.

## Classificação e calibração
- `MATCH` / `NO MATCH` / `INCONCLUSIVE`. **Sem limiares calibrados o resultado é sempre
  `INCONCLUSIVE`** (NCC/PCE são retornados mesmo assim).
- Calibração: `cli/evaluate.py` usa imagens genuínas e de outras câmeras (mesmo modelo e modelos
  diferentes), divide em calibração/teste e grava `thresholds_<kind>.json` ao lado do fingerprint:
  `pce_match` e `ncc_match` = máximo entre impostores; `pce_nomatch` = percentil 95 dos impostores.
  Com poucos impostores esses valores são instáveis (o script avisa).
- QC (heurísticas **não calibradas**, em `prnu/config.py`): lado mínimo 128 px, nitidez (variância do
  Laplaciano), saturação, qualidade JPEG estimada (aproximada, por tabela de quantização), sobreposição.
  Falha no QC ⇒ `INCONCLUSIVE`, sem decisão forçada.

## Instruções
### Instalação
```
# Windows (PowerShell)                       # Linux
python -m venv .venv                         python3 -m venv .venv
.venv\Scripts\Activate.ps1                   source .venv/bin/activate
pip install -r requirements-capture.txt      pip install -r requirements-capture.txt
```
(`requirements.txt` é o do servidor; usa `opencv-python-headless`. Não instale ambos no mesmo ambiente.)
No Linux, o usuário precisa de acesso a `/dev/video*` (grupo `video`).

### 1. Captura direta (computador de referência)
```
python -m cli.capture_cli list
python -m cli.capture_cli probe --index 0
python -m cli.capture_cli capture --index 0 --count 50 --out capturas/direct_ref
```
Recomendações: ≥ 50 imagens, cenas variadas e bem iluminadas (também céu/parede desfocada), sem
zoom digital, mesma resolução em todas.

### 2. Captura JPEG
Tire ≥ 50 fotos com o app **Câmera do Windows** e copie os JPG originais (sem editar/reexportar)
para `capturas/camera_app`.

### 3. Cadastramento
```
python -m cli.enroll_cli direct --input capturas/direct_ref --output fingerprints_private/fingerprint_direct.npz
python -m cli.enroll_cli jpeg   --input capturas/camera_app --output fingerprints_private/fingerprint_jpeg.npz
```
`split-half PCE` (PCE entre dois fingerprints parciais) é um diagnóstico de qualidade do cadastro.

### 4. Validação experimental e calibração
Capture imagens **diferentes das de cadastro** da câmera de referência, de outra unidade do mesmo
modelo e de modelos distintos (várias cenas/iluminações/qualidades/resoluções), então:
```
python -m cli.evaluate --fingerprints fingerprints_private --kind direct \
  --genuine dados/ref_png --impostor mesmo_modelo=dados/outra_png --impostor outro_modelo=dados/modelo2_png \
  --write-thresholds --report relatorio_direct.json
```
Repita com `--kind jpeg`. Relatório: Accuracy, Precision, Recall, FAR, FRR, taxa de inconclusivos,
por grupo de impostores, e CSV por imagem.

### 5. Comparação
```
python -m cli.compare_cli --fingerprints fingerprints_private foto.png
```

### 6. Aplicação web
Copie `fingerprints_private/` (NPZ + JSON de limiares) para o servidor e defina
`FINGERPRINT_DIR`. Endpoint: `POST /api/identificar` (campo `imagem`). Variáveis:
`MAX_IDENTIFY_MB` (15), `MAX_IDENTIFY_MP` (24). Os fingerprints ficam fora de `static/`, do git
(`.gitignore`) e da imagem Docker (`.dockerignore`); no Cloud Run, monte-os por volume
(Cloud Storage FUSE) ou Secret, ou remova a regra do `.dockerignore` para uma imagem privada.

### Testes
`python -m pytest tests` — usam PRNU **sintético** (valida a matemática, não o desempenho real).
