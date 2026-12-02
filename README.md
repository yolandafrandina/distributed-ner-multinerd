# distributed-ner-multinerd

Elaborato di Intelligenza Artificiale Scalabile che prevede il r iconoscimento di entità (NER) sul dataset MultiNERD con
GLiNER, effettuato in modo distribuito.
Stato: in sviluppo.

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

## Rigenerare requirements.txt

Il file è generato da `uv.lock`, non va modificato a mano:

```
uv export --format requirements.txt --no-dev --no-emit-project -o requirements.txt
```

## Licenza

MIT, vedi [LICENSE](LICENSE).
