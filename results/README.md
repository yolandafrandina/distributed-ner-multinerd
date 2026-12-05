# Risultati

Snapshot dei file di `reports/` (ignorata da git) al commit `bdb152f`, copiati byte per byte.

Macchina (`benchmark_machine.json`): Windows-10-10.0.26300, Intel64 Family 6 Model 140,
4 core fisici / 8 logici, 20259 MiB di RAM, Python 3.11.14, torch 2.15.0+cpu, gliner 0.2.30.

Rigenerazione (PowerShell, dalla root):

    $env:PYTHONHASHSEED = "0"
    uv run python main.py evaluate    # metrics_*_test.json, comparison_test.csv
    uv run python main.py measure     # benchmark_*

    uv run python -m src.model_wrapper --model baseline    # *_validation (soglia)
    uv run python -m src.model_wrapper --model finetuned

I pesi usati da `evaluate` (`models/full`, non versionati) vengono dalla Release
`weights-v1` del repository, con verifica SHA-256.

I tempi (`benchmark_*`) variano con la macchina; le metriche sono deterministiche.

`figures/` non è una copia di `reports/`: è generata dai file di questa cartella con

    uv run --group plots python -m src.plots
