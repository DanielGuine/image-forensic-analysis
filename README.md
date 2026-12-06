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

O repositório inclui um `cloudbuild.yaml` que builda a imagem, publica no
Artifact Registry e faz o deploy no Cloud Run. Basta criar **uma vez** um
trigger do Cloud Build ligado ao GitHub; depois disso, todo push na `master`
dispara um novo deploy automaticamente.

Os comandos abaixo usam o `gcloud`. Substitua `SEU_PROJETO` pelo ID do seu
projeto no GCP. O serviço se chama `image-forensic-analysis` (igual ao
repositório) e a região é `southamerica-east1`.

### 1. Habilitar as APIs necessárias

```bash
gcloud config set project SEU_PROJETO
gcloud services enable \
  cloudbuild.googleapis.com \
  run.googleapis.com \
  artifactregistry.googleapis.com
```

### 2. Criar o repositório no Artifact Registry

O `cloudbuild.yaml` publica a imagem num repositório chamado `containers`:

```bash
gcloud artifacts repositories create containers \
  --repository-format=docker \
  --location=southamerica-east1 \
  --description="Imagens do image-forensic-analysis"
```

### 3. Dar as permissões ao Cloud Build

O deploy é feito pela conta de serviço do Cloud Build. Ela precisa poder
publicar a imagem e administrar o Cloud Run:

```bash
PROJECT_NUMBER=$(gcloud projects describe SEU_PROJETO --format='value(projectNumber)')
CB_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

# Deploy no Cloud Run
gcloud projects add-iam-policy-binding SEU_PROJETO \
  --member="serviceAccount:${CB_SA}" --role="roles/run.admin"

# Publicar no Artifact Registry
gcloud projects add-iam-policy-binding SEU_PROJETO \
  --member="serviceAccount:${CB_SA}" --role="roles/artifactregistry.writer"

# Permitir que o Cloud Build "aja como" a conta de runtime do Cloud Run
gcloud projects add-iam-policy-binding SEU_PROJETO \
  --member="serviceAccount:${CB_SA}" --role="roles/iam.serviceAccountUser"
```

> Observação: contas de serviço e papéis exatos podem variar conforme o projeto
> (em projetos novos o Cloud Build pode usar uma SA dedicada em vez da
> `...-compute@`). Se um build falhar por permissão, o log do Cloud Build diz
> exatamente qual papel falta — conceda e rode de novo.

### 4. Conectar o repositório GitHub e criar o trigger

Pelo **console** (caminho recomendado, resolve a autenticação com o GitHub):

1. Acesse **Cloud Build → Triggers** e clique em **Connect repository**.
2. Escolha **GitHub (Cloud Build GitHub App)** e autorize o acesso ao
   repositório `DanielGuine/image-forensic-analysis`.
3. Clique em **Create a trigger** e preencha:
   - **Event**: Push to a branch
   - **Branch**: `^master$`
   - **Configuration**: Cloud Build configuration file (yaml)
   - **Location**: Repository, arquivo `cloudbuild.yaml`
4. Salve.

Ou via `gcloud` (após conectar a conexão do GitHub pelo console uma vez):

```bash
gcloud builds triggers create github \
  --name="deploy-master" \
  --repo-name="image-forensic-analysis" \
  --repo-owner="DanielGuine" \
  --branch-pattern="^master$" \
  --build-config="cloudbuild.yaml"
```

### 5. Testar

Faça um push qualquer na `master` (ou clique em **Run** no trigger). Acompanhe
em **Cloud Build → History**; ao terminar, o Cloud Run aponta para a nova
revisão. A URL pública do serviço aparece em
**Cloud Run → image-forensic-analysis**.

> Ajustar limites de segurança no deploy contínuo: adicione uma flag
> `--set-env-vars` no passo `deploy` do `cloudbuild.yaml` (ex.:
> `--set-env-vars=RATE_LIMIT_ANALISE=5 per minute`). Por ser versionada, a
> mudança entra no próximo push.

## Segurança (aplicação pública)

A aplicação foi endurecida para ficar exposta publicamente. Defesas ativas:

- **Validação de conteúdo, não só de extensão.** Cada upload é decodificado
  com OpenCV; arquivos que não são imagens reais (ou estão corrompidos) são
  rejeitados com mensagem segura.
- **Teto de resolução** por imagem (`MAX_MEGAPIXELS`, padrão 48 MP) para evitar
  que imagens gigantes estourem a memória do worker.
- **Limite de quantidade** de arquivos por requisição (`MAX_CALIBRACAO` e
  `MAX_TESTE`, padrão 30 cada).
- **Limite de tamanho** do corpo da requisição (`MAX_CONTENT_LENGTH_MB`,
  padrão 60 MB) — devolve HTTP 413 se excedido.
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
analisador.py        # Algoritmo PRNU (fonte única da verdade)
app.py               # Backend Flask que importa e reutiliza o analisador
templates/index.html # Interface web
static/style.css     # Estilos
static/app.js        # Lógica de upload e exibição de resultados
requirements.txt     # Dependências
Dockerfile           # Imagem para Cloud Run (gunicorn)
cloudbuild.yaml      # Pipeline de deploy contínuo (Cloud Build -> Cloud Run)
.dockerignore        # Exclui venv/imagens do build Docker
.gcloudignore        # Exclui venv/imagens do upload ao Cloud Build
```

## Observações forenses

- As fotos de calibração devem estar na **resolução nativa** do sensor. Se a
  resolução da foto de teste divergir, o algoritmo aplica um *center crop* para
  alinhar as matrizes.
- O limiar padrão (`0.004`) é um ponto de partida; calibre-o conforme os seus
  experimentos para equilibrar falsos positivos e negativos.
