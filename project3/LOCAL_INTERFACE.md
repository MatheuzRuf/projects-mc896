# Interface local do Projeto 3

O Projeto 3 usa scripts de linha de comando e arquivos JSONL. Nao exige servidor
web, Flask ou interface JavaScript.

## Preparar o ambiente

Na raiz do repositorio:

```bash
pip install -r requirements.txt
pip install -e .
```

Com o ambiente Python 3.12 criado anteriormente:

```bash
.venv312\Scripts\python.exe -m pytest project3/tests -q
```

## Buscar casos por identificador

```bash
python -m project3.scripts.search_cases ^
  --index project3/artifacts/shared-v1/annotations.jsonl ^
  --case-id PMC5137649_01 ^
  --limit 10
```

O comando procura casos com conceitos ou relacoes semelhantes e exclui o
proprio caso da lista de resultados.

## Buscar por um grafo

```bash
python -m project3.scripts.search_cases ^
  --index project3/artifacts/shared-v1/annotations.jsonl ^
  --query-graph project3/output/query.jsonl ^
  --limit 10
```

O grafo de consulta deve conter registros validos de `GraphNode` e
`GraphEdge`.

## Buscar por texto

Este modo requer um modelo CRF salvo, o corpus de treinamento e candidatos
de relacao supervisionados:

```bash
python -m project3.scripts.search_cases ^
  --index project3/artifacts/shared-v1/annotations.jsonl ^
  --query-text-file project3/output/query.txt ^
  --model caminho\model.json ^
  --training-corpus caminho\corpus.jsonl ^
  --training-candidates caminho\candidates.jsonl ^
  --neighbors 5 ^
  --ngram-order 3 ^
  --limit 10
```

Use `--entity-only` para ignorar relacoes na comparacao:

```bash
python -m project3.scripts.search_cases ^
  --index project3/artifacts/shared-v1/annotations.jsonl ^
  --case-id PMC5137649_01 ^
  --entity-only
```

A saida completa esta em JSON no terminal e inclui hashes SHA-256 dos inputs,
configuracao da busca e evidencias das correspondencias.

## Ranking local de artigos

Com um catalogo JSONL local:

```bash
python -m project3.scripts.search_articles ^
  --articles caminho\articles.jsonl ^
  --query-text-file caminho\query.txt ^
  --checkpoint caminho\checkpoint
```

O catalogo deve conter um objeto JSON por linha com `pmid`, `title` e
`abstract` opcional.

Com busca no PubMed:

```bash
python -m project3.scripts.search_articles ^
  --pubmed-terms "gastric duplication cyst" ^
  --email seu-email@example.com ^
  --query-text-file caminho\query.txt ^
  --checkpoint caminho\checkpoint ^
  --retmax 25
```

O texto da consulta nao e enviado ao PubMed. Somente os termos de busca do
parametro `--pubmed-terms` sao usados na recuperacao externa.

## Vetorizar grafos

```bash
python -m project3.scripts.run_graph_embedding ^
  --index project3/artifacts/shared-v1/annotations.jsonl ^
  --graphs project3/artifacts/shared-v1/annotations.jsonl ^
  --output-dir project3/output/vectors
```

## Aplicar recall experimental

```bash
python -m project3.scripts.run_crf_recall ^
  --model caminho\model.json ^
  --corpus caminho\corpus.jsonl ^
  --output-dir project3/output/crf-recall ^
  --outside-penalty 2.0
```

## Encerrar

Todos os comandos encerram automaticamente ao concluir. Nenhum processo servidor
precisa ser iniciado ou encerrado manualmente.
