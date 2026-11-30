# MC896 - Projeto 3

Busca de casos clinicos e artigos usando grafos de conhecimento, representacoes
vetoriais e modelos de linguagem biomedical. O projeto continua os contratos e
pipelines de extracao supervisionada desenvolvidos no Projeto 2.

## Visao Geral

O Projeto 3 explora duas frentes relacionadas:

1. **Busca em grafos clinicos:** representa nos e relacoes como features
   esparsas, compara grafos por similaridade e mostra as evidencias da busca.
2. **Avaliacao de extracao e recuperacao:** compara o semi-Markov CRF do
   Projeto 2 com um reconhecedor BIO sobre representacoes BiomedBERT congeladas,
   e disponibiliza ranking local de artigos e recuperacao de candidatos no
   PubMed.

Os artefatos compartilhados incluem anotacoes de casos, grafo vetorizado e
metricas por fold. Os scripts registram configuracoes e hashes dos inputs
quando aplicavel, para apoiar a reproducibilidade.

Este e um projeto experimental de PLN e recuperacao de informacao. Ele nao
fornece diagnosticos, recomendacoes ou orientacao clinica.

### Objetivos

- reutilizar contratos de grafo e previsao do Projeto 2;
- pesquisar casos por ID, por grafo ou por texto;
- preservar um vocabulario unico ao vetorizar indice e consultas;
- explicar resultados de busca por features compartilhadas;
- comparar CRF e BiomedBERT em particoes de desenvolvimento congeladas;
- estudar precision, recall e F1 em entidades, relacoes, nos e arestas;
- oferecer ranking semantico local de artigos e opcionalmente recuperar
  candidatos do PubMed;
- salvar resultados e visualizacoes em formatos acessiveis.

### Escopo

O indice de grafos e a busca usam features explicitas, nao embeddings
distribuidos de grafos. O BiomedBERT e usado como encoder congelado; a busca
semantica de artigos e uma baseline por similaridade de cosseno, nao um ranker
treinado. A avaliacao descrita neste README e de desenvolvimento por folds e
nao deve ser confundida com resultado de teste externo ou validacao clinica.

## Organizacao do Projeto

```text
project3/
├── README.md
├── LOCAL_INTERFACE.md
├── VISUALIZATION.md
├── artifacts/
│   └── shared-v1/
│       ├── annotations.jsonl
│       ├── graph-001.npz
│       ├── graph-002.npz
│       └── training-metrics.json
├── scripts/
│   ├── run_crf_recall.py
│   ├── run_extraction_comparison.py
│   ├── run_graph_embedding.py
│   ├── search_articles.py
│   ├── search_cases.py
│   └── visualize_results.py
├── src/
│   ├── article_search.py
│   ├── biomedbert.py
│   ├── biomedbert_encoder.py
│   ├── case_search.py
│   ├── crf_recall.py
│   ├── extraction_study.py
│   └── graph_embedding.py
└── tests/
```

### Artefatos compartilhados

| Arquivo | Funcao |
| --- | --- |
| `artifacts/shared-v1/annotations.jsonl` | anotacoes versionadas dos casos usadas nos exemplos e nas distribuicoes |
| `artifacts/shared-v1/training-metrics.json` | metricas de desenvolvimento por fold e estatisticas dos vetores |
| `artifacts/shared-v1/graph-001.npz` | matriz esparsa de grafos para a versao A (CRF) |
| `artifacts/shared-v1/graph-002.npz` | matriz esparsa de grafos para a versao B (BiomedBERT) |

O JSONL tem 55 registros de anotacao no conjunto compartilhado. O primeiro
registro e o caso `PMC5137649_01` (`PMC5137649`); seu grafo anotado contem 70
nos e 92 arestas. As contagens de nos e relacoes agregadas nas visualizacoes
sao contagens de ocorrencias nos registros, nao necessariamente quantidades de
conceitos unicos.

## Dados e Contratos

O Projeto 3 reutiliza tipos e validacoes do Projeto 2:

| Contrato | Conteudo |
| --- | --- |
| `GraphNode` | no de paciente, mencao ou conceito; inclui tipo canonico, provenance e superficie normalizada quando aplicavel |
| `GraphEdge` | relacao dirigida entre nos do mesmo documento |
| `EntityPrediction` | entidade prevista, span, tipo, metodo e versao de modelo |
| `RelationCandidate` | hipotese de relacao entre entidades e/ou paciente |

Os grafos JSONL sao compostos por registros de nos e arestas com identificadores
locais ao documento. Na busca, o texto original nao e necessario para
representar um grafo: os nos conceituais e as relacoes canonicas formam as
features do vetor.

## Knowledge Graph

### Features de nos

Uma feature de no tem a forma:

```text
["node", tipo_canonico, superficie_normalizada]
```

O paciente e representado por uma identidade tipada sem superficie:

```text
["node", "Patient", null]
```

### Features de arestas

Uma feature de aresta preserva tipos, superficies e direcao da relacao:

```text
["edge", tipo_origem, superficie_origem,
        relacao, tipo_destino, superficie_destino]
```

Por exemplo, relacoes como `PRESENTS_WITH`, `HAS_RESULT`, `HAS_VALUE`,
`LOCATED_IN` e `DIAGNOSED_WITH` distinguem grafos que tenham nos semelhantes,
mas estruturas diferentes.

## Metodologia

### 1. Vetorizacao do grafo

`GraphEmbedder.fit` aprende o vocabulario exclusivamente a partir do indice.
`transform` aplica esse mesmo vocabulario a cada grafo consultado, sem adicionar
features desconhecidas durante a busca. As matrizes sao esparsas e
normalizadas pela norma L2. O peso das features de aresta e configuravel por
`--edge-weight`; `--entity-only` remove as relacoes.

Isso permite comparar grafos de forma consistente. Uma consulta composta
apenas por conceitos ou relacoes ausentes no indice pode resultar em um vetor
zero, situacao registrada pelos comandos de vetorizacao.

### 2. Busca local de casos

`CaseSearch` compara o vetor da consulta com cada vetor do indice por produto
interno. Como os vetores sao normalizados, o score equivale a similaridade
cosseno para vetores nao nulos.

A busca:

- omite score zero;
- exclui o proprio documento em consultas por caso;
- ordena por score decrescente e, em empate, por `document_id`;
- retorna as features compartilhadas e suas contribuicoes.

As tres entradas disponiveis sao:

1. ID de um documento do indice (`--case-id`);
2. grafo serializado em JSONL (`--query-graph`);
3. texto livre (`--query-text-file`), processado pelo CRF e pelo classificador
   de relacoes k-NN treinado com candidatos supervisionados.

### 3. Comparacao de extratores

O estudo compara duas versoes em cada fold:

- **A - CRF:** previsoes do semi-Markov CRF congelado do Projeto 2;
- **B - BiomedBERT:** encoder BiomedBERT congelado com uma cabeca linear BIO.

No encoder, subtokens sao alinhados aos tokens canonicos e seus vetores sao
agrupados por media. As janelas respeitam os limites do modelo e nao se
sobrepoem. A cabeca BIO e treinada no conjunto de treino do fold, com
regularizacao L2 `0.0001` e LBFGS com ate 100 iteracoes.

As previsoes de entidades sao encaminhadas ao mesmo pipeline de geracao de
candidatos e classificacao de relacoes k-NN. Sao calculadas metricas de
entidades, relacoes, nos conceituais e arestas conceituais. A comparacao usa
particoes de desenvolvimento congeladas e nao le a particao de teste.

### 4. Ranking e busca de artigos

`search_articles.py` recebe uma consulta clinica local e uma das fontes:

- catalogo JSONL local com PMID, titulo e resumo opcional;
- candidatos recuperados do PubMed por termos de busca explicitos.

O titulo e o resumo dos candidatos sao codificados localmente. Os vetores
normalizados sao ordenados por similaridade cosseno. O score e uma baseline de
similaridade semantica, nao uma probabilidade de relevancia.

No modo PubMed, apenas os termos explicitos fornecidos em `--pubmed-terms` sao
enviados a API do NCBI. O texto clinico passado em `--query-text-file` nao e
enviado: ele e utilizado apenas no ranking local. A ferramenta aplica limite
de candidatos, timeout e intervalo entre requisicoes.

### 5. Experimento de recall do CRF

`run_crf_recall.py` permite variar a penalidade do segmento `OUTSIDE` no
decodificador Viterbi de um modelo salvo. Trata-se de um experimento de
decodificacao, nao de um novo treinamento. As marginais continuam sendo as
probabilidades do modelo original e nao sao recalibradas pela penalidade.

O manifesto de saida identifica a configuracao experimental, hashes dos
inputs e previsoes e os documentos processados.

## Pipeline

```text
Grafo JSONL / texto clinico
          |
          +--> GraphEmbedder --> vetor de features --> CaseSearch --> scores + evidencias
          |
          +--> CRF --> entidades --> candidatos --> k-NN de relacoes --> grafo previsto
          |
          +--> BiomedBERT congelado --> classificador BIO --> comparacao por fold
          |
          +--> consulta local / termos PubMed --> artigos candidatos --> ranking cosseno
```

## Resultados

### Comparacao media por fold

A tabela mostra a media aritmetica das metricas dos cinco folds de
desenvolvimento em `training-metrics.json`. Os valores sao media entre folds,
nao micro-media agregada por instancia.

| Tarefa | Modelo | Precisao | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Entidades | CRF | 0.336 | 0.193 | 0.241 |
| Entidades | BiomedBERT | 0.295 | 0.280 | 0.287 |
| Relacoes | CRF | 0.262 | 0.131 | 0.171 |
| Relacoes | BiomedBERT | 0.166 | 0.170 | 0.166 |
| Nos conceituais | CRF | 0.388 | 0.208 | 0.268 |
| Nos conceituais | BiomedBERT | 0.332 | 0.308 | 0.319 |
| Arestas conceituais | CRF | 0.317 | 0.155 | 0.205 |
| Arestas conceituais | BiomedBERT | 0.196 | 0.203 | 0.198 |

### Interpretacao

- BiomedBERT obteve maior F1 medio para **entidades** (+0.046) e **nos
  conceituais** (+0.051). O ganho ocorreu em cada um dos cinco folds dessas
  duas tarefas.
- Para entidades e nos, o CRF teve maior precisao media, enquanto BiomedBERT
  teve maior recall. Isso e consistente com mais previsoes do modelo BIO e
  ressalta o compromisso entre cobertura e falsos positivos.
- Em **relacoes**, o CRF teve F1 medio ligeiramente superior (0.171 contra
  0.166). O resultado variou por fold; nao ha um vencedor uniforme.
- Em **arestas conceituais**, o CRF tambem teve F1 medio superior (0.205 contra
  0.198), embora BiomedBERT tenha maior recall medio. O sinal varia entre
  folds.
- A qualidade das entidades nao se transfere automaticamente para a extracao
  de relacoes: ambas as versoes apresentam F1 de relacao inferior ao F1 de
  entidades.

Os valores sao descritivos. Cinco folds em um conjunto limitado nao bastam
para afirmar significancia estatistica ou generalizacao para outros corpora.

### Contagens agregadas nos cinco folds

| Tarefa | Modelo | Verdadeiros positivos | Falsos positivos | Falsos negativos |
| --- | --- | ---: | ---: | ---: |
| Entidades | CRF | 448 | 914 | 1.848 |
| Entidades | BiomedBERT | 651 | 1.537 | 1.645 |
| Relacoes | CRF | 209 | 623 | 1.398 |
| Relacoes | BiomedBERT | 273 | 1.410 | 1.334 |
| Nos conceituais | CRF | 395 | 629 | 1.476 |
| Nos conceituais | BiomedBERT | 581 | 1.165 | 1.290 |
| Arestas conceituais | CRF | 215 | 483 | 1.164 |
| Arestas conceituais | BiomedBERT | 280 | 1.193 | 1.099 |

Para nos e arestas, FP e FN foram derivados de `predicted - true_positive` e
`support - true_positive`, pois esses campos nao aparecem diretamente em cada
bloco de metricas.

### Composicao dos grafos anotados

As 55 anotacoes compartilhadas agregam 19 tipos de no e 26 rotulos de relacao.
Os tipos de no mais frequentes sao `ExamResult` (807), `Value` (627), `Exam`
(523), `Finding` (430) e `AnatomicalSite` (356). As relacoes mais frequentes
sao `HAS_RESULT` (833), `HAS_VALUE` (672), `HAS_UNIT` (601), `LOCATED_IN`
(539) e `UNDERWENT_EXAM` (513).

Essas frequencias contam ocorrencias de anotacao, nao casos unicos nem
prevalencia clinica. A distribuicao e concentrada em exames, resultados,
medicoes e unidades.

### Matrizes vetoriais compartilhadas

O resumo do fold de embedding compartilhado registra vetores com 9 documentos
e 327 features para cada versao. A versao A (CRF) tem 358 entradas nao zero
(densidade aproximada de 12,2%); a versao B (BiomedBERT), 122 entradas nao
zero (4,2%). Isso descreve a esparsidade dos grafos previstos, nao qualidade
de recuperacao. O conjunto compartilhado nao fornece, por si so, uma avaliacao
de ranking de casos.

### Visualizacoes geradas

As imagens sao geradas a partir de `training-metrics.json` e
`annotations.jsonl`:

| Imagem | O que mostra |
| --- | --- |
| [development-metrics.png](output/development-metrics.png) | medias de precisao, recall e F1 |
| [fold-f1.png](output/fold-f1.png) | F1 por fold, tarefa e modelo |
| [precision-recall.png](output/precision-recall.png) | pontos de precisao-recall por fold |
| [aggregate-error-counts.png](output/aggregate-error-counts.png) | contagens agregadas de TP, FP e FN |
| [paired-f1-difference.png](output/paired-f1-difference.png) | diferenca de F1 BiomedBERT menos CRF por fold |
| [annotation-distributions.png](output/annotation-distributions.png) | frequencias de tipos e relacoes |
| [embedding-density.png](output/embedding-density.png) | numeros de entradas e densidade das matrizes |
| [case-graph.png](output/case-graph.png) | grafo anotado do caso `PMC5137649_01` |

O arquivo [visualization-summary.json](output/visualization-summary.json)
guarda medias, contagens e nomes dos graficos. As visualizacoes sao
descritivas; a leitura dos dados e das particoes continua sendo necessaria
para conclusoes experimentais.

## Analises que Podem ser Realizadas

- examinar variacao entre folds, e nao apenas medias gerais;
- contrastar ganhos de recall com perda de precisao;
- comparar erros de entidade com os erros propagados para nos, relacoes e
  arestas;
- inspecionar quais features de grafo explicam uma correspondencia;
- comparar vetorizacao com ou sem relacoes;
- estudar efeito do peso de arestas e do tamanho do vocabulario;
- medir cobertura do indice e frequencia de vetores zero;
- comparar ranking em catalogo controlado com candidatos PubMed;
- variar a penalidade OUTSIDE do CRF e medir seus efeitos na previsao.

Essas analises devem respeitar as particoes congeladas e nao utilizar o conjunto
de teste para escolha de configuracoes.

## Trabalhos Estudados e Base Tecnica

O projeto se apoia nos componentes desenvolvidos nos projetos anteriores:
reconhecimento semi-Markov CRF, regras de contratos de grafo, candidatos de
relacao e classificacao k-NN por n-gramas. A nova comparacao adiciona
representacoes contextuais congeladas do BiomedBERT e uma cabeca de
classificacao BIO.

A busca de grafos emprega features explicitas e similaridade vetorial; a busca
de artigos usa embeddings contextuais e similaridade de cosseno. Nenhum desses
scores deve ser interpretado como probabilidade calibrada ou decisao clinica.

## Ferramentas

- Python 3.10 ou superior (o ambiente testado nesta execucao foi Python 3.12);
- PyTorch para CRF e classificador BIO;
- Transformers e tokenizer fast para carregar checkpoint local BiomedBERT;
- NumPy, SciPy e scikit-learn para operacoes vetoriais;
- NetworkX e Matplotlib para as visualizacoes estaticas;
- pytest para testes;
- API NCBI E-utilities opcional para recuperar candidatos do PubMed.

## Como Executar

Na raiz do repositorio:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Para reproduzir o ambiente Python 3.12 usado nos testes desta branch:

```bash
uv venv .venv312 --python 3.12
uv pip install --python .venv312\Scripts\python.exe -e . pytest torch transformers
```

Os comandos detalhados de busca, ranking, vetorizacao e experimentos estao em
[LOCAL_INTERFACE.md](LOCAL_INTERFACE.md). Para regenerar as imagens:

```bash
python -m project3.scripts.visualize_results ^
  --metrics project3/artifacts/shared-v1/training-metrics.json ^
  --annotations project3/artifacts/shared-v1/annotations.jsonl ^
  --output-dir project3/output
```

Execute os testes do Projeto 3:

```bash
python -m pytest project3/tests -q
```

Na execucao verificada durante o desenvolvimento, os 27 testes do Projeto 3
passaram em Python 3.12.16.

## Como Modelos de Linguagem Foram Usados

O encoder BiomedBERT e carregado de um checkpoint local e permanece congelado;
somente a cabeca BIO e ajustada nos dados de treino de cada fold. O estudo
tambem inclui anotacoes compartilhadas com metadados de proveniencia. As
anotacoes e previsoes sao artefatos de pesquisa e precisam ser interpretadas
conforme seus manifestos, hashes e particoes.

O texto clinico de consulta usado para o ranking local nao e transmitido ao
PubMed. No modo de recuperacao externa, a busca utiliza apenas os termos
publicos fornecidos explicitamente pelo operador.

## Limitacoes e Proximos Passos

- O resultado numerico apresentado e de desenvolvimento; deve ser avaliado em
  teste independente antes de qualquer afirmacao de generalizacao.
- O conjunto e limitado e os resultados variam por fold, especialmente em
  relacoes e arestas.
- O reconhecedor BIO usa uma cabeca linear e encoder congelado; nao e uma
  comparacao entre todos os metodos possiveis nem uma afinacao completa do
  encoder.
- A busca vetorial exige features presentes no vocabulario do indice; termos e
  relacoes novos nao contribuem para a similaridade.
- O benchmark de embedding disponibilizado tem apenas nove documentos por
  versao e nao inclui uma avaliacao de relevancia de resultados da busca.
- A similaridade cosseno dos artigos nao e calibrada nem treinada como
  relevancia; a qualidade depende dos candidatos recuperados e do checkpoint.
- A consulta PubMed depende de disponibilidade da API, termos e limites de
  requisicao.
- A visualizacao do grafo de 70 nos e 92 arestas pode ficar visualmente densa;
  futuras versoes podem permitir filtros por tipo, relacao ou subgrafo.
- Anotacoes automaticas ou assistidas devem passar por revisao adequada antes
  de serem tratadas como padrao-ouro.

Proximos passos incluem avaliacao formal de ranking com julgamentos de
relevancia, analise por tipo de entidade e relacao, intervalos de incerteza
entre folds e visualizacao interativa com filtros.

## Referencias Bibliograficas

- Projeto 1 e Projeto 2 do repositorio: pipelines de recuperacao, extracao,
  contratos, CRF semi-Markov, candidatos e classificacao de relacoes.
- Microsoft Research. **PubMedBERT: Domain-Specific Language Model
  Pretraining for Biomedical Natural Language Processing**. O checkpoint
  utilizado e `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`.
- National Center for Biotechnology Information. **Entrez Programming
  Utilities (E-utilities)**, servico usado opcionalmente para recuperar
  candidatos PubMed.
- Documentacao de PyTorch, Hugging Face Transformers, SciPy,
  scikit-learn, NetworkX e Matplotlib.
