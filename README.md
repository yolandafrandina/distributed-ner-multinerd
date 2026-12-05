# distributed-ner-multinerd

Sistema che prevede il riconoscimento di entità (NER) sul dataset MultiNERD con
GLiNER, effettuato in modo distribuito.

## Requisiti

- Python 3.11
- [uv](https://docs.astral.sh/uv/)

## Installazione

```
uv sync
```

## Controlli

```
uv run ruff format
uv run ruff check
uv run pytest
```

## Docker

Un solo comando esegue, in un container, il training ridotto
(`python main.py train --profile reduced`) e la valutazione multiprocesso sul
test (`python main.py evaluate`). Il training ridotto verifica che
l'addestramento funzioni; la valutazione usa invece i pesi addestrati della
Release (`models/full`), non quelli ridotti.

### Prerequisiti

- Docker Desktop.
- Memoria visibile a Docker: controllala con `docker info` (campo
  `Total Memory`). Con i 2 worker predefiniti il picco stimato è circa 7,2 GiB
  (circa 3,6 GiB a worker), quindi servono almeno 9 GiB.

### Esecuzione

```
docker compose up --build
```

I risultati finiscono in `reports/docker` (`training_reduced.json`,
`metrics_baseline_test.json`, `metrics_finetuned_test.json`,
`comparison_test.csv`). Si possono confrontare con quelli di riferimento in
`results/`, ottenuti su Windows: con torch CPU per Linux i valori possono
differire leggermente. La cache delle predizioni è in `cache/` e i pesi in
`models/`; il training ridotto sovrascrive `models/reduced`.

### Download al primo avvio

| Cosa | Dimensione |
|---|---|
| Checkpoint GLiNER (due formati, safetensors e bin) | circa 2,3 GB |
| Dataset MultiNERD (tre file jsonl) | circa 60 MB |
| Tokenizer e configurazione dell'encoder | 4,2 MB |
| Pesi della Release (se manca `models/full`) | 45,7 MB |

Checkpoint, dataset e tokenizer restano nel volume `hf-cache`.

### Seconda esecuzione senza rete

```
docker compose -f docker-compose.yml -f docker-compose.offline.yml up
```

Il file `docker-compose.offline.yml` toglie la rete al container e imposta
`HF_HUB_OFFLINE=1` e `HF_DATASETS_OFFLINE=1`: funziona solo dopo una prima
esecuzione completa, che ha riempito `hf-cache`, `models/` e `cache/`.

### Worker

I worker sono 2 per impostazione predefinita. Per usarne 4 servono almeno
16 GiB visibili a Docker: in `%UserProfile%\.wslconfig` imposta

```
[wsl2]
memory=16GB
```

poi esegui `wsl --shutdown` e riavvia Docker Desktop. Il numero di worker si
sceglie con `NUM_WORKERS=4` in un file `.env` nella radice del repository,
oppure in PowerShell con `$env:NUM_WORKERS=4`. Valori fuori da 1-4 sono rifiutati
da `main.py` (exit code 2).

### Pulizia

```
docker compose down -v
docker image rm distributed-ner-multinerd-pipeline
```

`down -v` rimuove il volume `hf-cache`; `cache/`, `models/` e `reports/docker`
sono cartelle del repository e restano.

## Rigenerare requirements.txt

Il file è generato da `uv.lock`, non va modificato a mano:

```
uv export --format requirements.txt --no-dev --no-emit-project -o requirements.txt
```

## Licenza

MIT, vedi [LICENSE](LICENSE).
