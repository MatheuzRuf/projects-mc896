# Visualizacao da busca clinica

O Projeto 3 usa representacoes vetoriais e JSON para tornar os resultados
auditaveis. Visualizacoes estaticas em PNG podem ser geradas pelo script
`visualize_results.py`, a partir das metricas compartilhadas e da anotacao do
primeiro caso.

## Gerar os arquivos de visualizacao

```bash
python -m project3.scripts.visualize_results ^
  --metrics project3/artifacts/shared-v1/training-metrics.json ^
  --annotations project3/artifacts/shared-v1/annotations.jsonl ^
  --output-dir project3/output
```

Essa execucao cria:

- `development-metrics.png`: comparacao CRF versus BiomedBERT;
- `case-graph.png`: grafo do primeiro caso anotado;
- `fold-f1.png`: evolucao do F1 por fold e tarefa;
- `precision-recall.png`: distribuicao precision-recall por fold;
- `aggregate-error-counts.png`: verdadeiros positivos e erros agregados;
- `paired-f1-difference.png`: ganho ou perda pareada do BiomedBERT;
- `annotation-distributions.png`: frequencia de tipos de no e relacao;
- `embedding-density.png`: densidade dos grafos vetorizados;
- `visualization-summary.json`: caso, contagens e medias das metricas.

## Vetores de grafos

Gere uma matriz esparsa para uma colecao de grafos:

```bash
python -m project3.scripts.run_graph_embedding ^
  --index projeto.jsonl ^
  --graphs consulta.jsonl ^
  --output-dir project3/output/vectors
```

A variavel `--index` define o vocabulario do grafo. `--graphs` pode receber
varios arquivos. Cada transformacao usa o mesmo vocabulario do indice.

Por padrao, o script inclui nos e relacoes:

```bash
python -m project3.scripts.run_graph_embedding ^
  --index project3/artifacts/shared-v1/annotations.jsonl ^
  --graphs project3/artifacts/shared-v1/annotations.jsonl ^
  --output-dir project3/output/shared-v1 ^
  --edge-weight 1.0
```

Para visualizar apenas conceitos clinicos:

```bash
python -m project3.scripts.run_graph_embedding ^
  --index projeto.jsonl ^
  --graphs consulta.jsonl ^
  --output-dir project3/output/entity-only ^
  --entity-only
```

A saida contem:

- `manifest.json`: configuracao, hashes dos inputs e transformacoes;
- `vocabulary.json`: lista das features do indice;
- `graph-*.npz`: matrizes esparsas no formato SciPy;
- `graph-*-documents.json`: identificadores das linhas da matriz.

Linhas zero sao registradas no manifesto quando um documento usa apenas
conceitos ou relacoes desconhecidos pelo indice.

## Evidencias da busca

Uma busca por caso ou por grafo retorna o score e as features compartilhadas:

```json
{
  "document_id": "case-b",
  "score": 1.0,
  "evidence": [
    {
      "feature": ["node", "Finding", "fever"],
      "contribution": 1.0
    }
  ]
}
```

Para cada resultado, a pontuacao representa o produto interno L2-normalizado.
As evidencias sao os pares consulta-documento presentes no vocabulario,
ordenados pela maior contribuicao.

## Comparacao de extracao

A comparacao CRF/BiomedBERT produz pastas por fold e versao:

```text
output/
├── manifest.json
└── fold-01/
    ├── A/
    │   ├── entities.jsonl
    │   ├── candidates.jsonl
    │   ├── relations.jsonl
    │   ├── graph.jsonl
    │   └── metrics.json
    └── B/
        ├── entities.jsonl
        ├── candidates.jsonl
        ├── relations.jsonl
        ├── graph.jsonl
        └── metrics.json
```

`A` representa o CRF do Projeto 2 e `B` representa o reconhecedor
BiomedBERT BIO. Os arquivos `metrics.json` permitem comparar entidades,
relacoes e grafo em cada fold.

## Ranking de artigos

Os resultados de `search_articles.py` podem ser exibidos diretamente no
terminal ou redirecionados para JSON:

```bash
python -m project3.scripts.search_articles ^
  --articles articles.jsonl ^
  --query-text-file query.txt ^
  --checkpoint caminho\checkpoint > project3/output/article-ranking.json
```

Cada resultado informa rank original da fonte, rank semantico e similaridade
de cosseno. O resultado nao deve ser interpretado como probabilidade de
relevancia clinica.
