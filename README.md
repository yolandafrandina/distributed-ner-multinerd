# distributed-ner-multinerd

## Cos'è

Riconoscimento di entità (NER) su frasi italiane di
[MultiNERD](https://huggingface.co/datasets/Babelscape/multinerd). Il progetto
confronta GLiNER (`urchade/gliner_multi-v2.1`) senza addestramento (baseline) e
dopo un fine-tuning con encoder congelato. La valutazione usa un'inferenza
multiprocesso e una cache delle predizioni.

Elaborato di Intelligenza Artificiale Scalabile.

## Risultati in breve

Test, metrica seqeval in modalità strict (schema IOB2), 14 classi (BIO esclusa).
Valori di [results/comparison_test.csv](results/comparison_test.csv).

| Modello | Soglia | P micro | R micro | F1 micro | P macro | R macro | F1 macro |
|---|---|---|---|---|---|---|---|
| Baseline | 0,75 | 0,6070 | 0,7189 | 0,6582 | 0,3797 | 0,4928 | 0,4086 |
| Fine-tuned | 0,55 | 0,7974 | 0,8607 | 0,8278 | 0,5721 | 0,5495 | 0,5419 |

![F1 per classe, baseline e fine-tuned sul test](results/figures/f1_per_classe.png)

![Speedup dell'inferenza multiprocesso rispetto a 1 worker](results/figures/speedup.png)

![Throughput in frasi al secondo al variare della dimensione del batch](results/figures/throughput_batch.png)

## Requisiti

- [uv](https://docs.astral.sh/uv/): gestisce anche Python 3.11.
- Docker Desktop, solo per la parte con i container.

Download al primo avvio e spazio necessario:

| Cosa | Dimensione |
|---|---|
| Checkpoint GLiNER (due formati, safetensors e bin) | circa 2,3 GB |
| Dataset MultiNERD (tre file jsonl) | circa 60 MB |
| Pesi fine-tuned della Release `weights-v1` | 45,7 MB |
| Immagine Docker | circa 2,05 GB |

## Installazione locale

```
uv sync
```

Per risultati riproducibili imposta `PYTHONHASHSEED=0` prima di lanciare i
comandi.

bash:

```
export PYTHONHASHSEED=0
```

PowerShell:

```
$env:PYTHONHASHSEED = "0"
```

## Comandi

Dalla radice del repository:

```
uv run python main.py train --profile reduced
uv run python main.py train --profile full
uv run python main.py evaluate [--workers N] [--no-cache]
uv run python main.py measure [--only cache|speedup|batch]
uv run --group plots python -m src.plots
```

- `train --profile {full,reduced}`: fine-tuning con encoder congelato. Il
  training completo si fa su Colab con
  [notebooks/colab_training.ipynb](notebooks/colab_training.ipynb) (GPU T4); in
  locale e in Docker si usa il profilo `reduced`.
- `evaluate`: baseline e fine-tuned sul test. `--workers` accetta 1, 2, 3 o 4
  (predefinito 4); `--no-cache` ignora la cache delle predizioni. Se manca
  `models/full`, scarica i pesi dalla Release (vedi *Dati e pesi*).
- `measure`: misure di cache, speedup e batch sul validation; `--only` ne
  esegue una sola.
- `python -m src.plots`: genera i grafici in `results/figures/` dai file di
  `results/`.

Durate misurate su un Intel i7-1165G7: `evaluate` circa 7 minuti, `measure`
circa 46 minuti. Per gli altri comandi non ci sono durate misurate.

Controlli, in quest'ordine:

```
uv run ruff format
uv run ruff check
uv run pytest
```

## Docker

```
docker compose up --build
```

Il servizio esegue `python main.py train --profile reduced` e poi
`python main.py evaluate --workers 2`. I risultati finiscono in
`reports/docker` (`training_reduced.json`, `metrics_baseline_test.json`,
`metrics_finetuned_test.json`, `comparison_test.csv`). Con torch CPU per Linux i
valori possono differire leggermente da quelli di [results/](results/), ottenuti
su Windows. `cache/` e `models/` sono montate dalla cartella del repository; il
training ridotto sovrascrive `models/reduced`. Checkpoint, dataset e tokenizer
restano nel volume Docker `hf-cache`.

Seconda esecuzione, senza rete (solo dopo una prima esecuzione completa, che ha
riempito `hf-cache`, `models/` e `cache/`):

```
docker compose -f docker-compose.yml -f docker-compose.offline.yml up
```

[docker-compose.offline.yml](docker-compose.offline.yml) imposta
`network_mode: none`, `HF_HUB_OFFLINE=1` e `HF_DATASETS_OFFLINE=1`.

### Worker e memoria

I worker sono 2 per impostazione predefinita. Il picco di memoria misurato con
2 worker è circa 5,4 GiB. `NUM_WORKERS=4` va usato solo con almeno 16 GiB
assegnati a Docker; con 4 worker il consumo nel container non è stato misurato.
Il valore si imposta con un file `.env` nella radice del repository
(`NUM_WORKERS=4`) oppure in PowerShell con `$env:NUM_WORKERS = 4`. `main.py`
rifiuta valori fuori da 1-4.

Su Windows con WSL2 la memoria si assegna in `%UserProfile%\.wslconfig`:

```
[wsl2]
memory=16GB
```

Poi si esegue `wsl --shutdown` e si riavvia Docker Desktop. La memoria visibile
a Docker si controlla con `docker info` (campo `Total Memory`).

### Pulizia

```
docker compose down -v
```

Rimuove il volume `hf-cache`; `cache/`, `models/` e `reports/docker` sono
cartelle del repository e restano.

## Dati e pesi

- Dataset: `Babelscape/multinerd`, revisione
  `2814b78e7af4b5a1f1886fe7ad49632de4d9dd25` (sottoinsieme italiano).
- Modello: `urchade/gliner_multi-v2.1`, revisione
  `443d26d654e0324125a96bebd8e796c14ff2efe6`.
- Pesi fine-tuned: `evaluate` li scarica dalla Release `weights-v1` del
  repository (`trainable_weights.safetensors` e `training_metadata.json`) in
  `models/full`, se mancano, e ne verifica lo SHA-256
  (`0f9afd6d958eea3ec5acb406d712080bc9e8a4818bbda9b75fd5712045fd71b1` per i
  pesi).
- Cache Hugging Face: nella cartella predefinita di `huggingface_hub`
  (`HF_HOME` se impostata); nel container è il volume `hf-cache`.

## Risultati

[results/](results/) è uno snapshot versionato di `reports/`, verificato da
[tests/test_results_snapshot.py](tests/test_results_snapshot.py). `reports/`
non è versionato. Ogni file si rigenera così (dalla radice, con
`PYTHONHASHSEED=0`):

| File | Comando |
|---|---|
| `metrics_*_test.json`, `comparison_test.csv` | `uv run python main.py evaluate` |
| `benchmark_*` | `uv run python main.py measure` |
| `metrics_*_validation.json`, `threshold_search_*_validation.csv` | `uv run python -m src.model_wrapper --model baseline` e `--model finetuned` |
| `figures/*.png` | `uv run --group plots python -m src.plots` |

I tempi (`benchmark_*`) variano con la macchina; le metriche sono deterministiche.
Dettagli in [results/README.md](results/README.md).

## Struttura del repository

```
main.py               CLI: train, evaluate, measure
src/
  config.py           parametri e percorsi, unica fonte di verità
  data_ingestion.py   scarica e campiona MultiNERD
  caching_manager.py  cache delle predizioni
  multiprocess_engine.py  inferenza multiprocesso
  model_wrapper.py    baseline e fine-tuned, ricerca della soglia
  trainer.py          fine-tuning con encoder congelato
  evaluator.py        metriche seqeval e confronto
  pipeline.py         aggiunto: unico punto che carica il test
  benchmark.py        aggiunto: misure solo sul validation
  plots.py            aggiunto: grafici da results/
tests/                test, un file per modulo
notebooks/            training completo su Colab
results/              snapshot versionato dei risultati e figure
Dockerfile, docker-compose.yml, docker-compose.offline.yml
```

`pipeline.py`, `benchmark.py` e `plots.py` sono moduli aggiunti rispetto alla
struttura iniziale (`config`, `data_ingestion`, `caching_manager`,
`multiprocess_engine`, `model_wrapper`, `trainer`, `evaluator`): `pipeline.py`
perché il test venga caricato in un solo punto, `benchmark.py` per tenere le
misure solo sul validation, `plots.py` per generare i grafici dai file di
`results/`.

## Riproducibilità

- Seed 42 per random, numpy e torch; nei worker `torch.set_num_threads(1)`.
- `PYTHONHASHSEED=0` (già impostato nel Dockerfile).
- Dipendenze bloccate da `uv.lock`.
- Le predizioni sono identiche con 1, 2 e 4 worker.
- [requirements.txt](requirements.txt) è generato da `uv.lock`, non va
  modificato a mano:

```
uv export --format requirements.txt --no-dev --no-emit-project -o requirements.txt
```

## Limiti

- La classe BIO è esclusa: ha troppo poche frasi per addestrarla e valutarla.
- Le entità più lunghe di 12 parole non possono essere predette (limite max_width di GLiNER): sono 8 in tutto lo split italiano.
- Le annotazioni di MultiNERD sono automatiche e la licenza del dataset è non
  commerciale (NC).
- MultiNERD non è dichiarato tra i dati del checkpoint, ma questo non prova che
  il modello non l'abbia visto.
- Le classi rare hanno pochi esempi di test e la F1 macro resta bassa.
- La F1 di validation, usata per scegliere le soglie, è leggermente ottimistica, perché soglie e lingua delle etichette sono scelte sullo stesso validation.
- Il tokenizer dell'encoder non è bloccato a una revisione: `gliner` non
  inoltra la revisione; quella letta dalla cache è registrata nei report.
- Lo speedup con i worker è sub-lineare.
- Il batch 8 non è quello ottimo nelle misure.
- Il container gira come root.
- Il checkpoint viene scaricato in due formati.
- Il download dalla Release non ha timeout.
- I test non sono stati eseguiti su Linux.
- Con 4 worker il consumo di memoria nel container non è stato misurato.

## Uso di LLM

Codice e test sono stati scritti con l'assistenza di Claude Code (Anthropic), su specifiche e decisioni mie; ho rivisto ogni modifica ed eseguito training e misure.

## Licenza

- Codice: MIT, vedi [LICENSE](LICENSE).
- Dataset MultiNERD: CC BY-NC-SA 4.0.
- Modello GLiNER: Apache-2.0.
