# Pipeline Sismologica Geospaziale

> 🚧 **Stato**: Work in Progress — pipeline operativa (Docker, MLflow, dashboard mobile), consolidamento in corso.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests](https://github.com/pietroscik/Pipeline-Sismologica-Geospaziale/actions/workflows/test.yml/badge.svg)](https://github.com/pietroscik/Pipeline-Sismologica-Geospaziale/actions/workflows/test.yml)

Questa repository contiene una pipeline in Python per acquisire, processare, versionare e analizzare dati sismologici, con particolare attenzione al contesto dei **Campi Flegrei**.

La struttura è stata generalizzata per lavorare con diverse aree geografiche e diverse reti sismiche, mantenendo un flusso univoco:

**`run_pipeline.py` → `mobile/monitor_campi_flegrei.py` → `data/` e `runs/` → `pages/alerts_dashboard.py`**

Il progetto produce output tabellari e cartografici compatibili con flussi GIS e con analisi operative su dashboard Streamlit.

## Indice

- [Architettura del Progetto](#architettura-del-progetto)
- [Interferometria dv/v e Regimi Strutturali](#interferometria-dvv-e-regimi-strutturali)
- [Requisiti di Sistema](#requisiti-di-sistema)
- [Installazione](#installazione)
- [Configurazione](#configurazione)
- [Flusso di Lavoro](#flusso-di-lavoro)
- [Analisi Mobile](#analisi-mobile)
- [Orchestrazione ed Esecuzione](#orchestrazione-ed-esecuzione)
- [Esecuzione Completa (Dayrun)](#3-esecuzione-completa-dayrun-giornaliero)
- [Interfaccia Web (Streamlit)](#interfaccia-web-streamlit)
- [Struttura del Progetto](#struttura-del-progetto)
- [Dataset ed Esempi](#dataset-ed-esempi)
- [Obiettivi e Scope](#obiettivi-e-scope)
- [Data Contract](#data-contract)
- [Model Governance](#model-governance)
- [Qualità e Testing](#qualità-e-testing)
- [Runbook Operativo e Troubleshooting](#runbook-operativo-e-troubleshooting)
- [Sicurezza e Configurazione Sensibile](#sicurezza-e-configurazione-sensibile)
- [Sviluppo](#sviluppo)
- [Changelog](#changelog)
- [Licenza](#licenza)

## Architettura del Progetto

### Flusso logico

Il cuore del sistema è l'orchestratore `run_pipeline.py`, che può essere controllato sia da riga di comando (CLI) che da un'interfaccia web (`app.py`). Ogni esecuzione (`run`) è isolata in una sua cartella per garantire riproducibilità.

```
flowchart TD
    subgraph "1. Configurazione"
        A[config.yaml / .env]
    end

    subgraph "2. Esecuzione"
        B(Web UI: app.py)
        C(CLI: run_pipeline.py)
    end

    A --> C
    B -.-> C

    subgraph "3. Pipeline di Elaborazione"
        C --> P0[Fase 0: Filtro Spaziale] --> P1[Fase 1: Download Dati] --> P2[Fase 2: Calcolo Delta] --> P3[Fase 3: Georeferenziazione] --> P4[Fase 4: Creazione Mappe/GIS]
        P4 --> P5[Opzionale: Analisi Mobile ML]
    end

    subgraph "4. Risultati"
        P5 --> R[runs/{nome_run}/]
    end
```

### Componenti principali

- `run_pipeline.py`: orchestrazione delle fasi
- `scripts/`: utility, analisi e generazione di mappe
- `mobile/`: training, monitoring, validazione, versioning
- `pages/alerts_dashboard.py`: visualizzazione Streamlit
- `data/`: input, intermedi e output canonici
- `runs/`: esecuzioni storiche e artefatti di run
- `mlruns/`: tracking MLflow

## Interferometria dv/v e Regimi Strutturali

La pipeline include il modulo di interferometria del rumore sismico ambientale
(`src/interferometry/`) per il monitoraggio delle variazioni di velocita'
sismica (dv/v) dei Campi Flegrei: cross-correlazione multi-coppia con cache
CCF incrementale, stretching causale sulla coda tardiva, decorrelazione
estratta e classificatore causale dei 4 regimi strutturali (Convergenza
Globale, Divergenza Spaziale, Divergenza Verticale, Divergenza Doppia).

- **Documentazione e risultati 2025-2026**:
  `docs/INTERFEROMETRY_REGIMES_2025_2026.md` (copertura 695/695 giorni,
  analisi SEA pre-evento M>=3.5, rischio prospettico 7g per regime, verifica
  out-of-sample al cutoff 2026-11-26)
- **Dataset derivati**: `data/derived/` (serie giornaliere dv/v, regimi
  strutturali, decorrelazione e statistiche di rete pronte per il ML)
- **Orchestratore**: `scripts/run_dvv_pipeline.py` (aggiorna anche
  `subsurface_regimes_daily` se la cache della banda superficiale 2.0-4.0 Hz
  e' presente, flag `--cache-surf-npz`)
- **Diagnostica**: `scripts/analyze_dvv_diagnostics.py`,
  `scripts/plot_divergence_regimes.py`, `scripts/plot_tomography_3d_drift.py`,
  `scripts/plot_tomography_3d_volumetric.py`

## Requisiti di Sistema

- Python 3.9 o superiore
- Windows 10/11 oppure ambiente Linux equivalente
- Git
- Ambiente virtuale Python
- Dipendenze scientifiche e geospaziali installate tramite `requirements.txt`

## Installazione

### Ambiente di sviluppo

```
git clone https://github.com/pietroscik/Pipeline-Sismologica-Geospaziale.git
cd Pipeline-Sismologica-Geospaziale
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-test.txt
pip install -e .
```

### Google Colab

```python
!git clone https://github.com/pietroscik/Pipeline-Sismologica-Geospaziale.git
%cd Pipeline-Sismologica-Geospaziale
!pip install -e .          # installa obspy e tutte le dipendenze da pyproject.toml
!pip install obspy         # fallback esplicito se obspy manca
```

### Verifica

```
pytest
```

### Avvio dashboard

L'interfaccia web è il modo più semplice per interagire con la pipeline.

```
streamlit run app.py
```

## Come Usare la Pipeline

Ci sono due modi principali per eseguire il progetto.

### 1. Tramite Interfaccia Web (Consigliato)

L'interfaccia grafica basata su Streamlit è il metodo più intuitivo. Permette di configurare tutti i parametri, avviare la pipeline e visualizzare i risultati senza usare la riga di comando.

```
streamlit run app.py
```

### 2. Tramite Riga di Comando

Per automazione e scenari avanzati, puoi usare direttamente `run_pipeline.py`.

**Esempio 1: Esecuzione base con dati di default**
```
# Esegue le fasi di default usando i dati presenti nella cartella /examples
python run_pipeline.py --run-name analisi_base --delta-csv examples/mobile_devices/scoperte_automatiche.csv.gz --stations-csv examples/mobile_devices/stations.csv
```

**Esempio 2: Download nuovi dati ed esecuzione completa**
```
# Scarica i dati per un periodo specifico e poi esegue tutte le fasi di analisi
python run_pipeline.py --run-name download_dati_giugno --run-download --download-start 2026-06-01 --download-end 2026-06-10
```

**Esempio 3: Esecuzione con analisi mobile (Machine Learning)**
```
# Esegue la pipeline standard e, al termine, avvia la sub-pipeline di analisi mobile per addestrare/usare modelli ML
python run_pipeline.py --run-name analisi_con_ml --mobile-analysis --mobile-min-stations 18
```

### 3. Esecuzione completa (Dayrun giornaliero)

Comando completo per un dayrun operativo: download forme d'onda + catalogo eventi INGV + analisi mobile + ingest automático in DuckDB.

```bash
python run_pipeline.py \
  --run-name "dayrun_$(date +%Y%m%d)" \
  --run-download \
  --download-start "$(date -d 'yesterday' +%Y-%m-%d)" \
  --download-end "$(date -d 'yesterday' +%Y-%m-%d)" \
  --download-events \
  --download-channels HHZ \
  --download-workers 4 \
  --stations-csv examples/mobile_devices/stations.csv \
  --dvv-analysis \
  --mobile-analysis \
  --mobile-generate-alerts \
  --auto-ingest
```

Flag principali:

| Flag | Descrizione |
|------|-------------|
| `--run-download` | Attiva Fase 1 (download MiniSEED da FDSN INGV) |
| `--download-start` / `--download-end` | Finestra temporale (YYYY-MM-DD) |
| `--download-events` | Scarica anche il catalogo eventi INGV (ground truth `Target_Allarme`) |
| `--download-channels` | Canali sismici (default: da `config.yaml`, es. `HHZ`) |
| `--download-workers` | Worker paralleli per il download (default: 4) |
| `--mobile-analysis` | Attiva la sub-pipeline ML mobile |
| `--mobile-generate-alerts` | Genera allarmi attivi durante l'analisi mobile. Scrive su `mobile/alerts/alerts_log.csv` e può triggerare notifiche (email/webhook/SMS) se `.env` è configurato |
| `--auto-ingest` | Ingest automatico dei risultati in `data/db/seismic_output.duckdb`. Idempotente (upsert su `run_id`). Ricrea la vista `ml_features_ready_view` con filtro bbox Campi Flegrei (PR #67) |
| `--skip-b-value` | Salta l'analisi b-value (eseguita di default con `--mobile-analysis`) |
| `--skip-noise-analysis` | Salta l'analisi del rumore antropico |
| `--dvv-analysis` | Attiva Fase 5: analisi dv/v (CCF, regimi, diagnostiche, tomografie) con output in `runs/<run>/reports/`. Cache CCF **centralizzata** in `data/ccf_cache/`, waveform da `runs/<run>/waveforms/`, `data/waveforms/`, `runs/real_ingv/waveforms/` |
| `--skip-dvv` | Salta la Fase 5 (dv/v) |

### 4. Esecuzione su Google Colab

```python
# 1. Clona il repository su Drive (o monta Drive e copia la cartella)
!git clone https://github.com/pietroscik/Pipeline-Sismologica-Geospaziale.git
%cd Pipeline-Sismologica-Geospaziale

# 2. Installa le dipendenze (obspy incluso)
!pip install -e .
!pip install -r requirements-test.txt

# 3. Verifica installazione
!python -c "import obspy; print('obspy OK')"

# 3b. Permessi: Google Drive non preserva i bit di esecuzione sui file,
#     alla prima esecuzione su cloud va esplicitamente settato chmod +x
#     sugli script eseguibili (altrimenti test_entrypoint_permessi fallisce)
!chmod +x scripts/docker/scheduler-entrypoint.sh

# 4. Lancia il dayrun (prima esecuzione: include --run-download per
#    scaricare e ingestire i dati del giorno precedente)
import datetime
ieri = (datetime.date.today() - datetime.timedelta(days=1)).strftime('%Y-%m-%d')
!python run_pipeline.py \
    --run-name "dayrun_{datetime.date.today().strftime('%Y%m%d')}" \
    --run-download \
    --download-start {ieri} \
    --download-end {ieri} \
    --download-events \
    --download-channels HHZ \
    --download-workers 4 \
    --stations-csv examples/mobile_devices/stations.csv \
    --dvv-analysis \
    --mobile-analysis \
    --mobile-generate-alerts \
    --auto-ingest
```

> **Nota Colab**: se `obspy` non viene trovato, installare esplicitamente:
> ```python
> !pip install obspy
> ```

### Report post-run (grafici e diagnostiche)

La cache CCF è **centralizzata** in `data/ccf_cache/` (cumulativa tra i run). I report della singola run vanno in `runs/<run>/reports/`:

```bash
RUN="runs/dayrun_$(date +%Y%m%d)"
python scripts/analyze_dvv_diagnostics.py --db-path data/db/seismic_output.duckdb --out-dir "$RUN/reports"
python scripts/plot_divergence_regimes.py --db-path data/db/seismic_output.duckdb --out-dir "$RUN/reports"
python scripts/plot_tomography_3d_drift.py --db-path data/db/seismic_output.duckdb --out-dir "$RUN/reports"
python scripts/plot_tomography_3d_volumetric.py \
    --db-path data/db/seismic_output.duckdb \
    --cache-deep data/ccf_cache/ccf_6pairs_0.5_2.0Hz.npz \
    --cache-surf data/ccf_cache/ccf_6pairs_2.0_4.0Hz.npz \
    --out-dir "$RUN/reports"
python scripts/plot_delta_timeseries.py --db-path data/db/seismic_output.duckdb --out-dir "$RUN/reports"
python scripts/geodetic_coverage_census.py --db-path data/db/seismic_output.duckdb
```

### 5. Manutenzione DB (post-guardia bbox PR #67)

Dopo l'aggiornamento alla guardia bbox Campi Flegrei, pulire gli eventi nazionali eventualmente presenti nel DB di produzione:

```bash
# Dry-run (default): report senza modifiche
python scripts/clean_catalog_events_bbox.py

# Applica la pulizia con backup verificabile (manifesto JSON + backup CSV + sha256)
python scripts/clean_catalog_events_bbox.py --apply

# Ripristino da backup: il nome file esatto e lo sha256 sono nel manifesto JSON
# persistito in reports/ prima della delete (es. reports/manifest_<timestamp>.json)
python scripts/clean_catalog_events_bbox.py --restore reports/backup_catalog_<timestamp>.csv
```

### 6. Censimento coperture serie di stato crostale (D3-G.0)

```bash
python scripts/geodetic_coverage_census.py --db-path data/db/seismic_output.duckdb
# Con intersezione b-value:
python scripts/geodetic_coverage_census.py --db-path data/db/seismic_output.duckdb --bvalue-csv <bvalue.csv>
```

## Configurazione

### File principali

- `config.yaml`: configurazione generale della pipeline
- `.env`: variabili d’ambiente locali
- `.env.example`: template sicuro
- `mobile/config/*.yaml`: configurazioni del sistema mobile, monitor e alert

### Priorità di configurazione

L'applicazione segue questa priorità (dal più alto al più basso):

1. Variabili d'ambiente
2. File di configurazione specifici per ambiente (`alert_config.{environment}.yaml`)
3. File di configurazione generale (`alert_config.yaml`)
4. Valori di default codificati

### Directory principali

- `data/`: input grezzi e stabili (es. catalogo stazioni principale).
- `runs/`: contiene gli output di ogni singola esecuzione, garantendo isolamento e riproducibilità.
- `mobile/models/`: modelli locali versionati.
- `mlruns/`: tracking degli esperimenti di ML con MLflow.

## Flusso di Lavoro

La pipeline è suddivisa in fasi sequenziali, ognuna eseguita da uno script specializzato.

*   **Fase 0: Selezione Spaziale**
    Filtra le stazioni sismiche all'interno di un'area geografica definita (es. un cerchio con raggio di 20km).
*   **Fase 1: Acquisizione Dati**
    Scarica le forme d'onda grezze (file MiniSEED) dai server FDSN (es. INGV) per le stazioni e il periodo temporale selezionati.
*   **Fase 2: Calcolo Delta e Statistiche**
    Processa i dati grezzi per calcolare i "delta temporali" (anticipi/ritardi) e aggrega le statistiche per ogni stazione.
*   **Fase 3: Georeferenziazione**
    Aggiunge le coordinate geografiche e metriche (UTM) ai dati elaborati, preparando il dataset per l'analisi spaziale.
*   **Fase 4: Creazione Mappe e Output GIS**
    Genera mappe di interpolazione, grafici e file standard GIS (GeoTIFF, Shapefile) per l'analisi in software come QGIS.

### Output

Gli output di ogni esecuzione vengono salvati in una cartella dedicata in `runs/{nome_run}/`. I file principali generati sono:

- `runs/{nome_run}/processed/deltas_spatial.csv`
- `runs/{nome_run}/processed/station_stats.csv`
- `runs/{nome_run}/maps/delta_interpolated.png`

## Analisi Mobile

Il modulo `mobile/` gestisce:

- validazione dati
- monitoring
- alerting
- training del modello di rischio
- versioning locale e tracking MLflow

### Componenti principali

- `mobile/data_validator.py`
- `mobile/alert_system.py`
- `mobile/monitor_campi_flegrei.py`
- `mobile/train_risk_model.py`
- `mobile/model_versioning.py`

## Interfaccia Web (Streamlit)

L’interfaccia Streamlit (`app.py`) consente di:

- Configurare ed eseguire la pipeline in modo visuale.
- Visualizzare i dati di monitoraggio e i risultati delle esecuzioni.
- Ispezionare le statistiche di stazione e le mappe generate.
- Esportare i risultati di un'intera esecuzione in un file ZIP.

## Struttura del Progetto

```
Pipeline-Sismologica-Geospaziale/
├── app.py
├── config.yaml
├── data/
│   └── raw/
├── examples/
│   └── mobile_devices/
├── mobile/
│   ├── alert_system.py
│   ├── data_validator.py
│   ├── model_versioning.py
│   ├── monitor_campi_flegrei.py
│   └── train_risk_model.py
├── pages/
│   ├── alerts_dashboard.py
│   └── mobile_analysis_viewer.py
├── runs/
├── scripts/
├── tests/
├── mlruns/
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## Dataset ed Esempi

La cartella `examples/mobile_devices/` contiene un dataset "legacy" utile per testare rapidamente la pipeline senza dover scaricare nuovi dati.

### `data/` vs `runs/`

- **`data/`**: Contiene dati di input "stabili" e condivisi, come il catalogo principale delle stazioni. È la "libreria" di base del progetto.
- **`runs/`**: Contiene gli output di ogni singola esecuzione. Ogni sottocartella è un "esperimento" archiviato, con i suoi dati, log e mappe, garantendo isolamento e riproducibilità.

## Obiettivi e Scope

### Obiettivi principali

- Automatizzare il processing sismologico su batch/runs.
- Produrre output tabellari e mappe geospaziali riproducibili.
- Supportare monitoraggio operativo con dashboard Streamlit.
- Versionare e tracciare i modelli di rischio.

### Fuori scope (attuale)

- Early warning real-time certificato.
- Sostituzione di sistemi ufficiali di Protezione Civile.

## Data Contract

### Input minimi
La pipeline può operare con diversi tipi di input, ma i più comuni sono un file di stazioni (`stations.csv`) e dei dati di eventi (`events.csv` e `picks.csv`) o un file di delta pre-calcolati.

### Output canonici (pipeline)
Ogni esecuzione produce una cartella in `runs/` contenente, tra gli altri:
- `runs/{nome_run}/processed/deltas_spatial.csv`
- `runs/{nome_run}/processed/station_stats.csv`
- `runs/{nome_run}/maps/*.png`

### Output monitor/alert

- `mobile/alerts/alerts_log.csv`
- `mobile/alerts/alerts_log.jsonl`

> Nota: la dashboard allarmi è pienamente operativa solo in presenza di un feed alert con campi temporali coerenti (`timestamp` o equivalente).

## Model Governance

### Versionamento

- Artefatti modello locali: `mobile/models/`
- Manifest registry: `models/registry/*.json`
- Tracking esperimenti: `mlruns/` (MLflow)

### Regole operative

- Ogni training produce metadata e metriche salvate.
- Il modello “corrente” deve essere identificabile in modo univoco.
- Il rollback è consentito selezionando una versione precedente valida.

## Qualità e Testing

### Suite test

- Unit/integration: cartella `tests/`
- Coverage HTML: `htmlcov/`

### Comandi

```
pytest
pytest --maxfail=1 -q
```

## Runbook Operativo e Troubleshooting

### Esecuzione standard
Il modo più semplice per iniziare è lanciare l'interfaccia web.

```
streamlit run app.py
```

### Problemi frequenti

1. **Dashboard vuota o timeline incoerente**
   - Verificare che sia stata completata almeno un'esecuzione e che la cartella `runs/{nome_run}` contenga dei file.
   - Verificare le colonne disponibili nei CSV caricati.
2. **Conflitti git dopo pull**
   - Risolvere file in stato `unmerged`, poi `git add` e `git commit`.

## Sicurezza e Configurazione Sensibile

- Non committare credenziali in chiaro.
- Usare `.env` locale e mantenere `.env.example` come template.
- Escludere artefatti sensibili/temporanei tramite `.gitignore`.

### Variabili d'ambiente

Il sistema supporta le seguenti categorie di variabili d'ambiente:

#### Database
- `POSTGRES_HOST` o `DB_HOST`: Host del database PostgreSQL
- `POSTGRES_PORT` o `DB_PORT`: Porta del database (richiesta)
- `POSTGRES_DB` o `DB_NAME`: Nome del database (richiesto)
- `POSTGRES_USER` o `DB_USER`: Utente del database (richiesto)
- `POSTGRES_PASSWORD` o `DB_PASSWORD`: Password del database (richiesta)

#### Email e Notifiche
- `EMAIL_ENABLED`: Abilita/disabilita notifiche email (true/false)
- `SMTP_SERVER`: Server SMTP per l'invio email
- `SMTP_PORT`: Porta del server SMTP
- `SMTP_USERNAME`: Nome utente per autenticazione SMTP
- `SMTP_PASSWORD`: Password per autenticazione SMTP
- `SMTP_FROM`: Indirizzo email mittente
- `EMAIL_TO`: Lista di indirizzi destinatari (separati da virgola)

#### Webhook e Altre Notifiche
- `WEBHOOK_ENABLED`: Abilita/disabilita notifiche webhook (true/false)
- `WEBHOOK_URL`: URL per le chiamate webhook
- `SMS_ENABLED`: Abilita/disabilita notifiche SMS (true/false)
- `TELEGRAM_ENABLED`: Abilita/disabilita notifiche Telegram (true/false)

> Nota: Le variabili d'ambiente hanno precedenza sui file di configurazione YAML. Il sistema non supporta più i vecchi prefissi ALERT_*; utilizzare i prefissi standard SMTP_*, EMAIL_*, WEBHOOK_*, ecc.

## Sviluppo

### Test

```
pytest
```

### Formattazione

```
black .
```

### Controllo statico

```
ruff check .
```

## Changelog

Per il dettaglio delle modifiche vedere `CHANGELOG.md`.

## Licenza

Progetto distribuito sotto licenza MIT.