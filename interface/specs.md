# Spec — Interface web para a rede de Computação de Reservatório com IGTs

Destinatário: agente de implementação. Base: `main.py` (já pronto) + `assets/weight_reservoir_treated.csv` + `assets/reservoir_params.pkl`.

## 1. Objetivo e regras inegociáveis

Construir uma interface web local onde a pessoa desenha um dígito num canvas 28×28, envia para a rede de reservatório já treinada e assiste (1) à binarização e conversão em pulsos, (2) à rede processando o sinal passo a passo e (3) à camada de readout e ao resultado do argmax.

**Regras:**

1. **Não alterar o funcionamento nem a arquitetura da rede.** Nada de retreinar, trocar hiperparâmetro, trocar função de ativação, softmax no lugar de argmax, PCA etc. A inferência da interface deve ser numericamente idêntica à do `run_reservoir` em `mode="TEST"` para uma imagem.
2. **Não editar `main.py`.** Ele serve de referência e de oráculo nos testes.
3. Usar o que está no pickle (`weight_output`, `bias_output`, `scaler`). `pca` é `None` e não é usado (a linha do PCA está comentada no original).
4. Visual: fundo branco, sem frameworks, sem CDN, sem build step, sem bibliotecas de UI. HTML + CSS + JS puro, funcionando offline.
5. Ferramentas do usuário: **apenas desenhar e limpar**, mais o botão **Enviar**. Nada de borracha, cores, espessura, histórico, tema escuro, etc.

## 2. O que o agente precisa saber sobre o `main.py` (leitura do código)

### 2.1 Pontos de atenção (armadilhas)

- **`import main` não funciona como módulo de servidor.** Nas linhas 95–120 ele carrega o MNIST inteiro de `../MNIST` e roda no import; além disso `assets/...` é lido com caminho relativo ao diretório de trabalho. Por isso o backend **não importa `main.py`**: cria um `rc_core.py` com **cópias literais** das funções e constantes necessárias (ver §4.1). Só os testes importam `main.py` para comparar.
- **`normalized_reservoir` está comentado no script.** O código ativo lê `weight_reservoir` do CSV, mas a normalização que o `run_reservoir` recebe vem destas linhas comentadas, que **devem ser reproduzidas exatamente**:

  ```python
  sum_matrix = np.ones_like(current_state) @ (np.ones_like(current_state).T @ abs(weight_reservoir))
  sum_matrix = (lambda x: 1 / x)(sum_matrix)
  normalized_reservoir = sum_matrix * weight_reservoir
  ```

  (efeito: cada coluna j é dividida pela soma de |W| da coluna j; `current_state` aqui só fornece o shape `(N,1)`). Depois disso, `assert np.isfinite(normalized_reservoir).all()`.
- **`weight_input` não está no pickle.** Ele é gerado por `rng = np.random.default_rng(seed=42)` e `weight_input = rng.normal(0, 1, size=(N, 28))`, sendo a **primeira e única** chamada ao `rng` antes de qualquer outra. Reproduzir exatamente essa ordem.
- **`N` (número de neurônios) deve vir do pickle**, não da constante: `N = weight_output.shape[1]`. O script tem `NEURON_COUNT = 100`, mas o pôster cita 400 neurônios / \~90,06 %. Se `N` do pickle, do CSV (`weight_reservoir.shape == (N, N)`) e o usado para `weight_input` divergirem, **falhar com erro claro na inicialização** (não tentar adaptar). O frontend deve funcionar para N = 100 e N = 400.
- **O estado inicial é sempre zeros `(N,1)`.** O `current_state` do pickle também é zeros (o script o reseta após cada imagem); ignorá-lo e usar `np.zeros((N,1))`.
- `np.set_printoptions(threshold=np.inf)` e os `print` de progresso não devem ser copiados.
- O pickle contém um `StandardScaler` do scikit-learn: instalar scikit-learn; carregar apenas arquivo local confiável.

### 2.2 Fluxo exato da inferência para uma imagem (mode TEST)

Constantes do script (copiar valores literais): `TIME_RESOLUTION=0.01`, `THRESHOLD_VOLTAGE=0`, `SCALE_VOLTAGE=11`, `CURVATURE=1`, `IMAGE_THRESHOLD=90`, `BETA=0.76`, `TAU=9`, `K=766`, `FINAL_COLS=10`, `VOLTAGE=2.5`.

1. `img`: array 28×28 de inteiros 0–255 (fundo preto = 0, traço branco = 255, igual ao MNIST).
2. `image = image_to_pulses(img, intervals=1, threshold=IMAGE_THRESHOLD, binarize=True, dtype=np.uint8) * VOLTAGE` → shape **(56, 28)**.
   - Binariza com `img > 90`, intercala um zero entre cada coluna da imagem, e transpõe.
   - **Linha `t` = um instante de tempo; coluna `r` = canal de entrada = linha `r` da imagem** (28 neurônios de entrada, um por linha da imagem).
   - `t` par (`t = 2c`) → coluna `c` da imagem binarizada; `t` ímpar → intervalo (tudo zero).
3. Para cada `t` em 0..55, com `data = image[t].reshape(28,1)`:

   ```
   result_current = normalized_reservoir @ state
   state = evolve_IGT(K, current_to_voltage(result_current, K) + (weight_input @ data), state, BETA, TAU, TIME_RESOLUTION)
   ```
4. Mais `FINAL_COLS = 10` passos idênticos com `data = zeros_flush` (28×1 de zeros) — fase de *flush*. **Total: 66 passos (t = 0..65).**
5. Readout: `x = scaler.transform(state.flatten().reshape(1,-1))`; `y = weight_output @ x.reshape(-1,1) + bias_output.reshape(-1,1)` (shape 10×1); `pred = int(np.argmax(y))`.

## 3. Estrutura de arquivos

```
projeto/
├── main.py                      # INTOCADO
├── assets/
│   ├── weight_reservoir_treated.csv
│   └── reservoir_params.pkl
├── rc_core.py                   # novo: cópia literal das funções + carga + trace()
├── server.py                    # novo: Flask
├── static/
│   └── index.html               # novo: HTML + CSS + JS inline (arquivo único)
├── tests/
│   └── test_equivalence.py      # novo
└── requirements.txt             # numpy, scipy, pandas, scikit-learn, flask, networkx
```

Execução: `python server.py` → `http://127.0.0.1:5000`. Resolver todos os caminhos com `Path(__file__).parent`, nunca relativos ao cwd. Rodar só em localhost.

## 4. Backend (Python)

### 4.1 `rc_core.py`

**Cópias literais, sem alterar uma linha de lógica**, de `main.py`: constantes acima, `IGT_exponent`, `evolve_IGT`, `current_to_voltage`, `image_to_pulses` (pode copiar só o ramo `LINEAR`, que é o usado), `binarize_image`. Comentar no topo: "copiado de main.py; manter em sincronia".

Carga única na inicialização (`load()`):

1. `weight_reservoir = pd.read_csv(<assets>/weight_reservoir_treated.csv, header=None).values`.
2. `params = pickle.load(...)`; extrair `weight_output` (10×N), `bias_output` (10,), `scaler`.
3. `N = weight_output.shape[1]`; validar shapes (§2.1).
4. `normalized_reservoir` pela fórmula do §2.1.
5. `rng = np.random.default_rng(seed=42)`; `weight_input = rng.normal(0, 1, size=(N, 28))`.
6. Layout 2D dos neurônios: `networkx.spring_layout(nx.from_numpy_array(np.abs(weight_reservoir), create_using=nx.DiGraph), seed=42)` (é o que o código comentado já previa), normalizado para \[0,1\]². Se `networkx` falhar, fallback: neurônios em círculo. Calcular uma vez e manter em memória.

Função `trace(img28)` → dict (ver §4.3). Implementar exatamente o fluxo do §2.2, guardando o estado após cada passo. Não alterar a matemática; só acumular os estados em uma lista.

**Pré-processamento opcional (único passo fora do script original):** `CENTER_BY_MASS = True` (constante no topo). Se ligado, antes de binarizar, deslocar a imagem em inteiros (sem interpolar; `np.roll`/`scipy.ndimage.shift(order=0)` com preenchimento 0) para que o centro de massa em tons de cinza fique em ≈ (13.5, 13.5), como no MNIST. Retornar `shift: {dx, dy}`. Se desligado, `shift = {0, 0}`. Justificativa: a rede foi treinada com dígitos centralizados; desenho fora do centro derruba a acurácia. Documentar isso num comentário.

### 4.2 `server.py` (Flask)

- `GET /` → serve `static/index.html`.
- `GET /api/network` → dados estáticos da rede (§4.3), chamado uma vez ao carregar a página.
- `POST /api/infer` → recebe `{ "pixels": [784 inteiros 0..255] }` (row-major, linha por linha). Validar tamanho/faixa; se nenhum pixel for `> IMAGE_THRESHOLD` retornar `400 {"error": "desenho vazio"}`. Executa `rc_core.trace` e responde o JSON do §4.3. Sem estado entre requisições (estado inicial zero a cada chamada).
- Garantir JSON válido: antes de responder, `assert np.isfinite(...)` em tudo; converter numpy → listas Python; arredondar floats para 5 casas.

### 4.3 Contratos JSON

**`GET /api/network`**

```json
{
  "n": 100, "k": 766, "voltage": 2.5, "image_threshold": 90,
  "steps_input": 56, "steps_flush": 10,
  "layout": [[x, y], ...],              // N pares em [0,1]
  "reservoir_edges": { "src": [...], "dst": [...], "w": [...] },
  "weight_input": [[...28 valores...], ...],   // N x 28
  "weight_output": [[...N...], ...]            // 10 x N
}
```

`reservoir_edges` é a `normalized_reservoir` em formato esparso: para cada `(i, j)` com valor ≠ 0, `dst = i`, `src = j`, `w = normalized_reservoir[i, j]` (sinapse j → i). Inclui a diagonal (autoconexões).

**`POST /api/infer` (resposta)**

```json
{
  "shift": {"dx": 0, "dy": 0},
  "gray": [[28 x 28 ints]],            // imagem após pré-processamento (antes de binarizar)
  "binary": [[28 x 28 de 0/1]],        // img > 90
  "pulses": [[28 valores 0/1] x 56],   // image_to_pulses SEM multiplicar por 2.5; linha = instante t, coluna = canal (linha da imagem)
  "states": [[N valores] x 66],         // states[t] = estado APÓS o passo t; o estado antes do passo 0 é zeros
  "features_scaled": [N valores],      // saída do scaler.transform
  "logits": [10 valores],              // y do readout (score linear, NÃO é probabilidade)
  "prediction": 7
}
```

Tamanho esperado: 66×N floats (≈ 6,6 mil valores com N=100; ≈ 26 mil com N=400), pequeno o bastante para resposta única — **não usar streaming/WebSocket**. A visualização "em tempo real" é uma reprodução (playback) do trace no navegador.

## 5. Frontend (`static/index.html`)

### 5.1 Layout da página

Uma coluna centralizada, `max-width ≈ 960px`, fundo `#fff`, texto escuro, fonte do sistema. De cima para baixo:

1. **Entrada:** canvas de desenho + botões `Limpar` e `Enviar` abaixo dele.
2. **Pulsos:** painel "Binarização e pulsos" (§53), inicialmente vazio/cinza claro.
3. **Rede:** painel "Reservatório" com o canvas do grafo (§5.4), contador de passo e fase.
4. **Resultado:** o dígito previsto grande e as 10 pontuações (§5.5).

Tudo em português. Sem cabeçalho decorativo; um título simples no topo basta.

### 5.2 Canvas de desenho

- `<canvas width="28" height="28">` **de verdade 28×28**, preenchido de preto (`#000`), com CSS `width: 280px; height: 280px; image-rendering: pixelated; border: 1px solid #ccc; touch-action: none;`.
- Desenho com Pointer Events (mouse + toque): ao pressionar, `setPointerCapture`; a cada `pointermove` traçar um **segmento do ponto anterior ao atual** (não só pontos isolados) em coordenadas do canvas (`x = (clientX - rect.left) * 28 / rect.width`), com `strokeStyle = '#fff'`, `lineWidth = BRUSH` (constante, padrão **2**), `lineCap = 'round'`, `lineJoin = 'round'`. O antialiasing nativo gera os tons de cinza intermediários, desejáveis (o limiar 90 é aplicado depois, no backend).
- `Limpar`: preenche de preto, cancela qualquer animação em andamento e esvazia os painéis 2–4.
- `Enviar`: `getImageData` → pegar o canal R (0–255) em ordem row-major → vetor de 784 → `POST /api/infer`. Desabilitar `Enviar` e o desenho enquanto a requisição/animação rodam; reabilitar no fim. Se vier `400 desenho vazio`, mostrar uma linha de aviso discreta (sem `alert`).

### 5.3 Animação de binarização e pulsos (fase A+B)

Inspiração: o painel de metodologia do pôster (imagem → "Binarização" → imagem binária → "Pulsos" → onda de pulsos azuis sobre uma linha de quadradinhos). Manter simples, 2D, sem partículas.

**Fase A — Binarização (≈ 1 s).** Mostrar lado a lado: imagem em tons de cinza (`gray`) → seta rotulada "Binarização (limiar 90)" → imagem `binary` (branco/preto). Cada imagem é um canvas pequeno (≈ 168×168, `image-rendering: pixelated`). Transição: os pixels convertidos aparecem com um crossfade curto (≈ 600 ms). Se `shift` ≠ (0,0), antes disso deslocar a imagem cinza ≈ 250 ms e escrever uma legenda pequena "centralizada".

**Fase B — Pulsos (≈ 2–3 s).** Abaixo da imagem binária, um raster de **28 linhas (canais, rótulo "linha 0…27") × 56 colunas (tempo)**, cada célula um quadradinho. Uma linha vertical (cursor) varre a imagem binária coluna por coluna, e em sincronia o raster é preenchido: nos instantes pares `t = 2c` aparecem as células com pulso (azul sólido, `#2a7fd4`) correspondentes à coluna `c`; nos ímpares, a coluna fica vazia (intervalo). Células sem pulso = cinza muito claro. Ao final, mostrar o eixo "tempo →" e a legenda "pulso = 2,5 V".

Opcional (se barato): acima do raster, a forma de onda quadrada (tensão × tempo) de **um** canal escolhido (ex.: o canal com mais pulsos), estilo do pôster.

### 5.4 Visualização da rede em tempo real (fase C)

Um único `<canvas>` 2D (não SVG: com N=400 há ≈ 50 mil sinapses), tamanho lógico ≈ 900×560, escalado por `devicePixelRatio`, `max-width: 100%`.

**Nós e posições** (coordenadas normalizadas → pixels):

- **Entrada:** 28 nós em coluna vertical à esquerda (x ≈ 0,05), rótulo mínimo com o índice da linha da imagem.
- **Reservatório:** N nós em `layout` (vem do backend), ocupando x ∈ \[0,22 ; 0,78\]. Raio ≈ `clamp(60/√N, 2.5, 7)` px. Círculos com contorno fino cinza.
- **Readout:** 10 nós à direita (x ≈ 0,95), rotulados 0–9. Só ficam ativos na fase D (antes disso, cinza claro).

**Relógio.** `STEP_MS = 150` por passo (66 passos ≈ 10 s). Loop com `requestAnimationFrame`; o passo atual é `t = floor(elapsed / STEP_MS)`, e as grandezas visuais podem ser **interpoladas linearmente** entre passos para suavidade (só visual; os dados são discretos). Mostrar acima do grafo: `passo t+1 / 66` e a fase: `entrada — coluna c` (t par < 56), `entrada — intervalo` (t ímpar < 56), `flush` (t ≥ 56).

**Cor do nó (estado do neurônio).** `state[t][i]` ∈ \[0, K). Rampa sequencial branco → azul escuro, normalizando por `S_REF` = percentil 99 de todos os valores do trace (constante durante a reprodução, para o contraste não "pulsar").

**Sinapses internas (j → i) no passo t.** O passo `t` calcula `result_current = Wn @ s_{t-1}`, então a contribuição da sinapse nesse passo é:

```
c_ij(t) = Wn[i,j] * s_{t-1}[j]        (s_{-1} = zeros)
```

(a soma sobre j dá exatamente `result_current[i]`). Mapeamento visual:

- **Cor = sinal de `c_ij`:** positivo → azul (`#2a7fd4`), negativo → vermelho/laranja (`#d9480f`). Incluir uma legenda de duas cores no canto.
- **Espessura = |c\_ij|:** `w = 0.3 + 3.2 * min(1, |c_ij| / C_REF)`, com `C_REF` = percentil 99 de `|c_ij(t)|` sobre todo o trace (calculado uma vez após receber a resposta). Opacidade proporcional (≈ 0,15 → 0,9).
- **Poda:** não desenhar sinapses com `|c_ij| / C_REF < 0.02`. Sem setas (excesso de poluição); as autoconexões (diagonal) podem ser ignoradas no desenho (ou um pequeno arco, opcional).
- **Desempenho:** agrupar traços em "baldes" (≈ 6 larguras × 2 cores) e fazer **um `beginPath/stroke` por balde**, em vez de um por sinapse. Meta: ≥ 30 fps com N=400.

**Sinapses de entrada (canal r → neurônio i).** No passo `t`, o canal `r` está ativo se `pulses[t][r] == 1`; contribuição `weight_input[i][r] * 2.5`. Desenhar apenas canais ativos, mesma regra de cor/espessura (referência própria `CIN_REF` = percentil 99 de `|weight_input| * 2.5`), mais finas/transparentes que as internas. Nós de entrada ativos acendem em azul; inativos cinza.

Desenhar em ordem: sinapses de entrada → sinapses internas → nós.

### 5.5 Readout e resultado (fase D, após o passo 66)

1. Pausa de ≈ 500 ms com o grafo congelado no estado final.
2. Mostrar o **readout**: sinapses dos N neurônios para os 10 nós de saída, com contribuição `weight_output[k][i] * features_scaled[i]` (mesma convenção de cor/espessura, com referência própria, mesma poda; fade-in ≈ 600 ms). Os nós de saída ganham cor pelo valor de `logits[k]` (rampa divergente: negativo vermelho claro, positivo azul claro).
3. Destacar o nó `prediction` (anel grosso preto) e mostrar abaixo, em destaque, `Resultado: <dígito>` em fonte grande.
4. Abaixo, 10 barras horizontais (uma por dígito 0–9) com o valor de `logits[k]`, rotuladas **"score (logit)"**; a barra do argmax em destaque. **Não rotular como probabilidade** e não aplicar softmax: a decisão do modelo é `argmax` do score linear.
5. Reabilitar o desenho e o botão `Enviar`. Um novo `Enviar` reinicia as fases A–D do zero.

### 5.6 Máquina de estados

`idle → enviando → binarização → pulsos → rede → readout → idle`. `Limpar` em qualquer estado volta a `idle` (cancelar timers/RAF). Guardar o `AbortController` da requisição para cancelar.

## 6. Constantes ajustáveis (topo dos arquivos)

- Python: `CENTER_BY_MASS = True`.
- JS: `BRUSH = 2`, `STEP_MS = 150`, `BINARIZATION_MS = 1000`, `PULSE_SCAN_MS = 2500`, `EDGE_CULL = 0.02`, cores azul/vermelho. Aceitar `?step=80` na URL para sobrescrever `STEP_MS` (útil para depurar).

## 7. Testes e critérios de aceite

### 7.1 `tests/test_equivalence.py` (roda no ambiente de desenvolvimento, que tem MNIST e `main.py`)

1. **Equivalência passo a passo:** para ≥ 20 imagens do conjunto de teste do MNIST, comparar `rc_core.trace(img)` com um laço escrito no teste que usa as funções do próprio `main.py` (`image_to_pulses`, `evolve_IGT`, `current_to_voltage`, e os mesmos `normalized_reservoir`/`weight_input`/`zeros_flush`). Exigir `np.allclose(states, ref_states, rtol=0, atol=1e-9)` e `prediction` igual. Executar com `CENTER_BY_MASS = False` (o MNIST já vem centralizado).
2. **Oráculo do pickle:** em ≥ 200 imagens de teste, acurácia de `rc_core` deve ficar próxima da registrada (`correct_predictions_count` do pickle ≈ 90 % para o pickle de 400 neurônios; reportar o valor encontrado, sem fixar um número se o pickle for outro). Se destoar muito (< \~80 %), quase certamente `weight_input` (seed/ordem do `rng`) ou a normalização do reservatório estão errados — investigar antes de seguir.
3. **Validações de carga:** shapes consistentes (§2.1) e `np.isfinite` em tudo.

### 7.2 Aceite manual

- Página abre offline em `http://127.0.0.1:5000`, fundo branco, canvas preto 28×28 visível.
- Desenhar com mouse e com toque produz traços contínuos; `Limpar` zera tudo e interrompe animações.
- `Enviar` com canvas vazio mostra aviso e não chama a rede.
- A sequência A → B → C → D acontece na ordem, sem travar; os contadores de passo vão de 1 a 66; o raster de pulsos mostra colunas alternadas com intervalos vazios.
- As sinapses mudam de cor/espessura ao longo do tempo; durante o flush a atividade decai.
- No fim aparecem o readout, o dígito previsto e as 10 pontuações com o argmax destacado.
- Dígitos MNIST desenhados com cuidado (centrados, traço ≈ 2–3 px) são reconhecidos na maioria das vezes.

## 8. Fora de escopo

Retreino ou ajuste de hiperparâmetros; edição de `main.py`; GPU; autenticação; deploy/hosting; salvar desenhos; múltiplos usuários; frameworks JS; modo escuro; ferramentas extras de desenho; controles de reprodução (play/pausa/velocidade) — a velocidade só muda via constante ou `?step=`.

## 9. Decisões deixadas em aberto (o agente deve implementar o padrão indicado e sinalizar no resumo final)

- **Número de neurônios:** seguir o pickle disponível (o pôster fala em 400, o script em 100). Qualquer inconsistência deve interromper a inicialização com mensagem clara.
- **Autoconexões (diagonal):** ignoradas no desenho por padrão (continuam na matemática).
