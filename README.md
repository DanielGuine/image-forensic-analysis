# Perícia Forense de Sensor (PRNU)

Sistema forense que identifica se uma foto foi capturada por um determinado
sensor (no caso do projeto, webcams de PC), usando a assinatura de ruído do
sensor — o **PRNU** (*Photo-Response Non-Uniformity*).

O projeto tem duas formas de uso que compartilham **exatamente o mesmo
algoritmo** (`analisador.py`):

1. **CLI** — o script original, que lê imagens das pastas `fotos/` e
   `fotos_teste/`.
2. **Aplicação web** — interface interativa para subir as fotos de calibração e
   de teste e ver o veredito, pensada para agilizar os testes durante o
   desenvolvimento do algoritmo.

> As imagens **nunca são versionadas** nem persistidas pela aplicação web. Os
> uploads são gravados em arquivos temporários do sistema e apagados ao fim de
> cada análise.

## Como funciona (resumo)

1. A partir de N imagens de **calibração** da câmera alvo, extrai-se o resíduo
   de ruído de cada uma (via filtro de Wiener) e calcula-se a média para
   sintetizar a assinatura PRNU do sensor.
2. Para cada imagem de **teste**, extrai-se o resíduo e calcula-se a correlação
   de Pearson com a assinatura.
3. Se a correlação ultrapassa o **limiar** (threshold), o veredito é "mesma
   câmera"; caso contrário, "outra câmera".

## Analisadores complementares (LRD e CA)

Além do PRNU (ruído do sensor), o projeto inclui dois analisadores
**independentes** que atacam a identificação pela **lente**, não pelo sensor.
Cada um tem seu próprio fingerprint, limiar e processo de comparação, exposto
em uma aba própria da interface e em um endpoint próprio. Nenhum deles altera o
PRNU nem reaproveita seu limiar.

Os três usam os mesmos três vereditos:

- **POSITIVO** — características compatíveis com o fingerprint.
- **NEGATIVO** — características suficientemente diferentes.
- **INCONCLUSIVO** — informação insuficiente para uma comparação confiável.

### LRD — Lens Radial Distortion (`analisador_lrd.py`)

Identifica a lente pela sua **distorção geométrica** (radial `k1,k2,k3` e
tangencial `p1,p2`), estimada por calibração com um padrão **ChArUco**
(tabuleiro de xadrez com marcadores ArUco embutidos) de dimensões conhecidas.

- **Como funciona:** detecta os cantos ChArUco com `cv2.aruco.CharucoDetector`
  e calibra a lente com `cv2.calibrateCamera`, produzindo os coeficientes de
  distorção e a matriz intrínseca. O fingerprint é o vetor médio de
  características `[k1, k2, p1, p2, k3, fx/w, fy/w]` mais a dispersão observada.
  Na comparação, calibra-se o conjunto de teste e mede-se a distância
  normalizada pela dispersão (z-score RMS). O ChArUco é mais robusto que o
  chessboard simples: tolera oclusão parcial e detecta o padrão mesmo que ele
  apareça só em parte da imagem.
- **Parâmetros** (`analisador_lrd.py`): padrão `CHARUCO_SQUARES_X=13` ×
  `CHARUCO_SQUARES_Y=28` quadrados, `CHARUCO_NUM_BOARDS=3` tabuleiros,
  dicionário `DICT_6X6_1000`, `MIN_CANTOS_POR_VISTA=12`; `THRESHOLD_PADRAO=3.0`
  (distância normalizada; abaixo ⇒ POSITIVO), `MAX_ERRO_REPROJECAO=1.5` px
  (acima ⇒ INCONCLUSIVO). O fingerprint é salvo em `fingerprint_lrd.npz`.
- **Limitações:** exige o **mesmo padrão ChArUco** na calibração e no teste;
  precisa de ≥ 3 vistas detectadas e de resolução constante. Linhas naturalmente
  retas em fotos comuns **não** são usadas: separar distorção de lente de
  perspectiva da cena sem um padrão conhecido não é confiável, então esse
  caminho fica como limitação assumida.

### CA — Chromatic Aberration (`analisador_ca.py`)

Identifica a lente pela **aberração cromática lateral**: a lente amplia cada
cor de forma ligeiramente diferente, desalinhando os canais R/G/B de forma
**radial**, com magnitude que cresce em direção às bordas da imagem.

- **Como funciona:** em blocos de **alto contraste** (energia de gradiente
  suficiente), mede-se o deslocamento sub-pixel de R e B em relação a G via
  correlação de fase (`cv2.phaseCorrelate`). Extraem-se duas informações por
  par de canais: o **deslocamento global** (dx, dy) entre canais — o
  desalinhamento fixo do sensor/ISP, a característica mais discriminativa — e o
  **coeficiente radial** do ajuste `deslocamento_radial = coef · raio`. O vetor
  de características tem 6 dimensões `[dx_rg, dy_rg, dx_bg, dy_bg, coef_rg,
  coef_bg]`. O fingerprint guarda a média e uma **matriz de precisão**
  (inversa da covariância com *shrinkage* para a diagonal, estável com poucas
  imagens); a comparação usa **distância de Mahalanobis** normalizada pelo nº
  de dimensões.
- **Parâmetros** (`analisador_ca.py`): `THRESHOLD_PADRAO=1.5` (calibrado
  experimentalmente — imagens da mesma câmera ficam em torno de 1.0), bloco de
  32 px com passo 16, `_LIMIAR_BORDA=40`, mínimo de `_MIN_BLOCOS=40` blocos
  válidos por imagem, `_MAX_SHIFT=3` px, e **mínimo de 5 imagens** de
  calibração válidas. O fingerprint é salvo em `fingerprint_ca.npz`.
- **Limitações:** depende da presença de **bordas suficientes** — sem elas o
  resultado é **INCONCLUSIVO** (fotos lisas, desfocadas ou muito comprimidas).
  O processamento interno da webcam (correção de CA, nitidez, recompressão
  JPEG) pode atenuar ou alterar a assinatura.

### Aviso forense comum aos três

Características parecidas podem indicar apenas o **mesmo modelo** de câmera, e
não necessariamente a **mesma unidade física**. Os limiares padrão (`3.0` para
LRD e `1.5` para CA) devem ser **calibrados experimentalmente** com imagens
reais de várias câmeras para equilibrar falsos positivos e negativos. Na
interface, o limiar de cada analisador é editável por análise.

### Uso pela interface e pela linha de comando

Na web, cada analisador tem uma aba (PRNU · LRD · CA) com campos próprios de
calibração e teste, e um limiar editável. O uso principal é pela interface.

Os scripts também rodam de forma autônoma pelo terminal, cada um com seu próprio
bloco de execução:

```bash
# CA: coloque imagens de calibração em fotos/ e de teste em fotos_teste/
python analisador_ca.py

# LRD: espera o dataset ChArUco em net-2-base/data/<ID_DISPOSITIVO>/...
#      (cadastra com metade das imagens de cada câmera e compara com a outra metade)
python analisador_lrd.py
```

## Requisitos

- Python 3.9+ (testado com 3.12)
- Dependências em `requirements.txt`

## Instalação

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Rodando a aplicação web

```bash
source venv/bin/activate
python app.py
```

Abra <http://127.0.0.1:5000> no navegador:

1. Suba as fotos de **calibração** da câmera alvo.
2. Suba a(s) foto(s) de **teste**.
3. Ajuste o **limiar** se quiser (padrão: `0.004`).
4. Clique em **Analisar** para ver a correlação e o veredito de cada arquivo.

## Rodando o script CLI original

```bash
source venv/bin/activate
# Coloque as imagens de calibração em fotos/ e as de teste em fotos_teste/
python analisador.py
```

## Rodando com gunicorn (produção)

O `app.run()` embutido é só para desenvolvimento. Em produção use o gunicorn:

```bash
source venv/bin/activate
gunicorn --bind 0.0.0.0:8080 --workers 1 --threads 8 --timeout 300 app:app
```

> Por que **1 worker**? O rate limiter guarda os contadores em memória, que é
> por processo. Com vários workers, cada um conta separado e o limite por IP
> deixa de valer. Para rodar com mais workers, use um storage compartilhado
> (veja "Segurança" abaixo).

## Deploy no Google Cloud Run

O projeto já inclui `Dockerfile`, `.dockerignore` e `.gcloudignore` prontos.
O container sobe o gunicorn lendo a porta da variável `PORT` injetada pelo
Cloud Run.

Pré-requisitos: `gcloud` autenticado (`gcloud auth login`) e um projeto
selecionado (`gcloud config set project SEU_PROJETO`).

Deploy a partir do código-fonte (o Cloud Build usa o `Dockerfile`):

```bash
gcloud run deploy pericia-prnu \
  --source . \
  --region southamerica-east1 \
  --memory 2Gi \
  --cpu 2 \
  --timeout 300 \
  --allow-unauthenticated
```

Flags que importam para esta aplicação:

- `--memory 2Gi` — a perícia carrega N imagens em memória e usa numpy/scipy/
  opencv; 2 GB é um ponto de partida seguro. Suba para 4Gi se usar muitas
  imagens de calibração em alta resolução.
- `--cpu 2` — o filtro de Wiener e a correlação são intensivos em CPU.
- `--timeout 300` — alinhado ao timeout do gunicorn, evita HTTP 504 em análises
  longas.
- `--allow-unauthenticated` — deixa a URL pública. Remova se quiser exigir
  autenticação IAM.

> Nenhuma imagem é versionada nem enviada no build: `.gcloudignore` e
> `.dockerignore` excluem `venv/`, `fotos/`, `fotos_teste/` e arquivos de
> imagem. Os uploads são processados em arquivos temporários e descartados a
> cada requisição.

## Deploy contínuo (a cada push na `master`)

### Como o fluxo funciona

Três peças conversam entre si:

1. **GitHub** — guarda o código. A cada `git push`, ele avisa o Google Cloud
   (via webhook) que houve um push e em qual branch.
2. **Cloud Build** — o "operário" do GCP. Tem um **trigger** configurado para:
   *"quando chegar push na branch `master` deste repositório, execute o
   `cloudbuild.yaml`"*. Push em qualquer outra branch é ignorado — é isto que
   garante que **só a master reflete na aplicação**.
3. **Cloud Run** — onde a aplicação roda e fica pública. O último passo do
   `cloudbuild.yaml` atualiza o Cloud Run com a imagem recém-buildada.

Encadeando:

```
git push na master
   -> GitHub dispara o webhook
      -> Cloud Build aciona o trigger (branch ^master$)
         -> executa o cloudbuild.yaml: build da imagem -> push no Artifact Registry -> deploy
            -> Cloud Run passa a servir a versão nova

(push em outra branch -> trigger NÃO dispara -> nada muda na aplicação)
```

A ligação entre GitHub e Cloud Build é feita **uma única vez** (você autoriza um
app do Google no seu GitHub). Depois é automático; você só dá `git push`.

### Passo a passo (do zero)

Pré-requisitos: ter o [`gcloud` instalado](https://cloud.google.com/sdk/docs/install)
e estar logado (`gcloud auth login`). Em todos os comandos, troque
`SEU_PROJETO` pelo ID do seu projeto no GCP.

#### Passo 0 — Criar/selecionar o projeto GCP e ativar o faturamento

```bash
# Se ainda não tem um projeto, crie um (o ID precisa ser único no Google):
gcloud projects create SEU_PROJETO

# Selecione-o como projeto ativo:
gcloud config set project SEU_PROJETO
```

Ative o faturamento no projeto pelo console
(**Billing → Link a billing account**). Sem isso, Cloud Run e Cloud Build não
rodam. O uso para uma ferramenta de testes tende a ficar no free tier.

#### Passo 1 — Habilitar as APIs necessárias

```bash
gcloud services enable \
  cloudbuild.googleapis.com \
  run.googleapis.com \
  artifactregistry.googleapis.com
```

#### Passo 2 — Criar o repositório de imagens (Artifact Registry)

O `cloudbuild.yaml` publica a imagem Docker num repositório chamado
`containers`. Crie-o uma vez:

```bash
gcloud artifacts repositories create containers \
  --repository-format=docker \
  --location=southamerica-east1 \
  --description="Imagens do image-forensic-analysis"
```

#### Passo 3 — Dar permissões à conta de serviço do Cloud Build

O deploy é executado por uma conta de serviço do Cloud Build. Ela precisa poder
publicar a imagem e administrar o Cloud Run:

```bash
PROJECT_NUMBER=$(gcloud projects describe SEU_PROJETO --format='value(projectNumber)')
CB_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

gcloud projects add-iam-policy-binding SEU_PROJETO \
  --member="serviceAccount:${CB_SA}" --role="roles/run.admin"
gcloud projects add-iam-policy-binding SEU_PROJETO \
  --member="serviceAccount:${CB_SA}" --role="roles/artifactregistry.writer"
gcloud projects add-iam-policy-binding SEU_PROJETO \
  --member="serviceAccount:${CB_SA}" --role="roles/iam.serviceAccountUser"
```

> Em projetos novos o Cloud Build pode usar uma conta de serviço dedicada em vez
> da `...-compute@`. Se um build falhar por permissão, o log do Cloud Build diz
> exatamente qual papel falta — conceda e rode de novo.

#### Passo 4 — Conectar o repositório GitHub (feito uma vez, pelo console)

Esta é a etapa que liga o GitHub ao Cloud Build. Precisa ser pelo console
porque envolve autorizar o app do Google no GitHub:

1. No console, abra **Cloud Build → Triggers**.
2. Em **Region**, escolha `southamerica-east1`.
3. Clique em **Connect repository**.
4. Selecione **GitHub (Cloud Build GitHub App)** e faça login no GitHub.
5. Autorize o acesso ao repositório `DanielGuine/image-forensic-analysis`.
   (O GitHub instala o "Google Cloud Build" app no repo — é o que entrega os
   webhooks de push.)

#### Passo 5 — Criar o trigger (só master)

Ainda em **Cloud Build → Triggers**, clique em **Create trigger** e preencha:

- **Name**: `deploy-master`
- **Event**: *Push to a branch*
- **Source**: a conexão/repo que você acabou de conectar
- **Branch**: `^master$`  ← **é isto que restringe o deploy à master**
- **Configuration**: *Cloud Build configuration file (yaml)*
- **Location**: *Repository*, caminho `cloudbuild.yaml`

Salve. Equivalente via `gcloud` (depois de conectar o repo no Passo 4):

```bash
gcloud builds triggers create github \
  --name="deploy-master" \
  --region="southamerica-east1" \
  --repo-name="image-forensic-analysis" \
  --repo-owner="DanielGuine" \
  --branch-pattern="^master$" \
  --build-config="cloudbuild.yaml"
```

#### Passo 6 — Testar

Dispare o primeiro deploy de um destes jeitos:

```bash
# opção A: um push qualquer na master
git commit --allow-empty -m "trigger primeiro deploy" && git push origin master

# opção B: rodar o trigger manualmente, sem commitar
gcloud builds triggers run deploy-master \
  --region=southamerica-east1 --branch=master
```

Acompanhe em **Cloud Build → History**. Quando o build terminar, a URL pública
aparece em **Cloud Run → image-forensic-analysis** (ou via
`gcloud run services describe image-forensic-analysis --region southamerica-east1 --format='value(status.url)'`).

A partir daí, **todo push na master** repete esse ciclo automaticamente.

> Ajustar limites de segurança no deploy contínuo: adicione uma flag
> `--set-env-vars` no passo `deploy` do `cloudbuild.yaml` (ex.:
> `--set-env-vars=RATE_LIMIT_ANALISE=5 per minute`). Por ser versionada, a
> mudança entra no próximo push.

## Segurança (aplicação pública)

A aplicação foi endurecida para ficar exposta publicamente. Defesas ativas:

- **Validação de conteúdo, não só de extensão.** Cada upload é decodificado
  com OpenCV; arquivos que não são imagens reais (ou estão corrompidos) são
  rejeitados com mensagem segura.
- **Teto de resolução** por imagem (`MAX_MEGAPIXELS`, padrão 120 MP) para evitar
  que imagens gigantes estourem a memória do worker.
- **Limite de quantidade** de arquivos por requisição (`MAX_CALIBRACAO` e
  `MAX_TESTE`, padrão 200 cada).
- **Limite de tamanho** do corpo da requisição (`MAX_CONTENT_LENGTH_MB`,
  padrão 500 MB) — devolve HTTP 413 se excedido.
- **Rate limiting por IP** (`RATE_LIMIT_ANALISE`, padrão `10 per minute`) —
  devolve HTTP 429 se excedido.
- **Mensagens de erro sem vazamento**: detalhes internos vão para o log do
  servidor; o cliente recebe mensagens genéricas, sem caminhos de arquivo.
- **Cabeçalhos de segurança** em toda resposta: `Content-Security-Policy`
  restritiva, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`.
- **Debug desligado**: o modo debug do Flask só liga com `FLASK_DEBUG=1` e
  nunca é usado em produção (o gunicorn não passa por ele).

Todos os limites são configuráveis por variável de ambiente (nomes entre
parênteses acima), sem precisar mexer no código. Exemplo no Cloud Run:

```bash
gcloud run deploy pericia-prnu --source . --region southamerica-east1 \
  --memory 2Gi --cpu 2 --timeout 300 --allow-unauthenticated \
  --set-env-vars "RATE_LIMIT_ANALISE=5 per minute,MAX_MEGAPIXELS=24"
```

### Rate limiting confiável com mais de um worker

O rate limiter usa storage **em memória por padrão**, que é por processo. Com
vários workers do gunicorn ou várias instâncias do Cloud Run, o limite por IP
deixa de ser confiável. Duas saídas:

1. **Rodar com 1 worker** (padrão do `Dockerfile`) e escalar via threads e
   instâncias. Simples, sem infra extra.
2. **Usar um storage compartilhado** (Redis). Suba um Redis (ex.: Memorystore)
   e configure:

   ```bash
   --set-env-vars "RATELIMIT_STORAGE_URI=redis://SEU_HOST:6379"
   ```

   Aí pode aumentar `--workers` com segurança no `Dockerfile`.

> Observação de infraestrutura: o Cloud Run pode escalar para **múltiplas
> instâncias** sob carga. Se o rate limit por IP for crítico, use Redis
> (opção 2) ou limite o escalonamento com `--max-instances 1`.

## Estrutura

```
analisador.py        # Algoritmo PRNU (sensor) — fonte única da verdade
analisador_lrd.py    # Algoritmo LRD (distorção da lente, padrão ChArUco)
analisador_ca.py     # Algoritmo CA (aberração cromática lateral da lente)
app.py               # Backend Flask: endpoints PRNU, LRD e CA
templates/index.html # Interface web (abas PRNU · LRD · CA)
static/style.css     # Estilos
static/app.js        # Lógica de upload e exibição de resultados
requirements.txt     # Dependências
Dockerfile           # Imagem para Cloud Run (gunicorn)
cloudbuild.yaml      # Pipeline de deploy contínuo (Cloud Build -> Cloud Run)
.dockerignore        # Exclui venv/imagens do build Docker
.gcloudignore        # Exclui venv/imagens do upload ao Cloud Build
```

## Aplicação Pública
https://image-forensic-analysis-471008434324.southamerica-east1.run.app

## Observações forenses

- As fotos de calibração devem estar na **resolução nativa** do sensor. Se a
  resolução da foto de teste divergir, o algoritmo aplica um *center crop* para
  alinhar as matrizes.
- O limiar padrão (`0.004`) é um ponto de partida; calibre-o conforme os seus
  experimentos para equilibrar falsos positivos e negativos.
