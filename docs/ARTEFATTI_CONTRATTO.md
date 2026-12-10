# Contratto degli Artefatti — Pipeline-Sismologica-Geospaziale (Fase B)

> **Natura di questo documento:** contratto architetturale diagnostico. Nessun artefatto è stato
> modificato, eliminato, spostato o migrato per produrlo. Questo documento e lo strumento di
> censimento (`scripts/artifact_inventory.py`) sono le uniche aggiunte.

**Data redazione:** 2026-12-10 · **Base:** `main` (post-merge #54–#57) · **Stato:** Fase B completata in forma diagnostica.

---

## 1. Scopo e principi

La Fase B nasce da un principio architetturale: **gli artefatti non sono residui da pulire, sono
componenti del sistema operativo**. Un daily/nightly run differito dipende da artefatti persistenti
(cache, database, modelli, registri) per non ricostruire tutto da zero; i report geotodici
comunicano lo stato del sistema a una data di riferimento.

Per questo:

1. **Nessuna cancellazione, migrazione o sostituzione** di artefatti prima di aver dimostrato che
   produttori e consumatori sono preservati (mappa §3–§9).
2. **Il daily run deve sapere** quali artefatti esistono, quali sono aggiornati, quali sono
   incompleti e quali devono essere rigenerati (contratto di stato, §2).
3. **Data di produzione ≠ data di validità geotodica**: ogni artefatto dichiara entrambe.
4. La classificazione è per **funzione**, non per formato (§2).

---

## 2. Contratto di stato e doppia data

Ogni artefatto persistente è censito con i seguenti campi obbligatori:

| Campo | Significato |
|---|---|
| `id` | Identificatore stabile dell'artefatto |
| `categoria` | Una delle 6 classi funzionali (Tab. 2.1) |
| `percorso` / `formato` | Posizione (anche fuori da Git) e formato |
| `produttore` | Script/funzione/job che lo genera |
| `consumatori` | Job, dashboard, modello o report che lo leggono |
| `chiave_temporale` | Chiave temporale e periodo coperto |
| `data_produzione` | Quando l'artefatto è stato scritto (mtime) |
| `data_validita` | Data dell'ultimo dato *effettivamente acquisito* descritto |
| `stato` | `SUCCESS` / `PARTIAL` / `FAILED` / `STALE` / `MISSING` |
| `provenienza` | Sorgente dei dati e, dove disponibile, checksum/hash |
| `retention` / `rigenerabile` | Politica di conservazione e possibilità di ricostruzione |

**Tab. 2.1 — Le 6 categorie funzionali**

| Categoria | Funzione | Trattamento |
|---|---|---|
| 1. Input acquisiti | Dati ufficiali INGV (catalogo FDSN, waveform MiniSEED), stazioni, dati geospaziali | Conservare con provenienza e integrità |
| 2. Artefatti intermedi | Cache CCF npz, CSV di run (`runs/*/interim`, `processed`), scratch | Conservare secondo dipendenze e retention |
| 3. Artefatti persistenti | DuckDB, dataset derivati `data/derived/`, modelli serializzati, registry | Versionare e rendere riproducibili |
| 4. Artefatti operativi | Manifest/registry modelli, `catalog_sync_log`, log, allarmi | Preservare: alimentano i job |
| 5. Artefatti geotodici | Serie dv/v, regimi, tomografie, mappe GIS, report, figure | Collegare a elaborazione + data di riferimento |
| 6. Artefatti dimostrativi | Fixture, dataset sintetici/didattici in `examples/` | Separare nettamente dai risultati ufficiali |

**Semantica degli stati OPERATIVI (contratto):**

- `SUCCESS`: esiste, prodotto con esito verificato, coerente con la finestra attesa.
- `PARTIAL`: prodotto ma incompleto (copertura parziale del periodo, subset di stazioni/coppie).
- `FAILED`: l'ultimo tentativo di produzione ha fallito in modo registrato.
- `STALE`: esiste ma la sua `data_validita` è precedente alla data di riferimento del run
  (es. cache CCF ferma a `2026-11-26` mentre il run parte il `2026-12-10`).
- `MISSING`: assente dal filesystem.

**Stati OSSERVATIVI (strumento di censimento §7):** lo strumento verifica solo la
presenza fisica sul filesystem e riporta `PRESENT` / `MISSING`. `PRESENT` **non è** una
certificazione di completezza, freschezza o di esito del produttore: gli stati operativi
`SUCCESS/PARTIAL/FAILED/STALE` richiedono evidenze verificabili (manifest dei run, log di
produzione, copertura temporale dichiarata) e restano fuori dallo scope diagnostico della
Fase B; sono la base del futuro manifest operativo (§8).

---

## 3. Matrice produttore → consumatore (artefatti tracciati in Git)

| ID | Percorso / formato | Categoria | Produttore | Consumatori | Chiave temporale | Retention / Rigenerabile |
|---|---|---|---|---|---|---|
| T-01 | `data/derived/subsurface_dvv_daily_*.csv` | 5 (geotodico) | `scripts/run_dvv_pipeline.py` | `scripts/plot_divergence_regimes.py`, analisi SEA | `date` (giornaliera, 2025-01-01→2026-11-26) | Snapshot congelato del cutoff; rigenerabile da cache CCF + DuckDB |
| T-02 | `data/derived/subsurface_dvv_pairs_*.csv` | 5 | `scripts/run_dvv_pipeline.py` | `scripts/plot_tomography_3d_*.py` | `date, pair` | come T-01 |
| T-03 | `data/derived/subsurface_regimes_daily_*.csv` | 5 | `src/interferometry/regimes.py` (`run_regimes_from_caches`) | `plot_divergence_regimes.py`, `evaluate_regime_synoptic_risk` | `date` | come T-01 |
| T-04 | `data/derived/sea_and_synoptic_risk_*.csv` | 5 | analisi SEA/rischio prospettico | `docs/INTERFEROMETRY_REGIMES_2025_2026.md` | `date` + finestre `[-10d,-1d]` | snapshot di studio |
| T-05 | `data/derived/dvv_decorrelation_daily_*.csv` | 5 | `scripts/extract_coda_decorrelation.py` | report geotodici | `date` | snapshot di studio |
| T-06 | `docs/figures/*.png` (4 figure) | 5 | script di plotting | `docs/INTERFEROMETRY_REGIMES_2025_2026.md` | data di validità = cutoff 2026-11-26 | rigenerabili dagli script |
| T-07 | `runs/mappe_scoperte_automatiche/delta_*.{tif,png,shp,…}` | 5 (GIS storico) | pipeline mobile storica | consultazione/QGIS; **nessun job schedulato dipende da questi file** | run 30gg storico | conservare come prodotto scientifico versionato; non rigenerabili (run originale perso) |
| T-08 | `mobile/models/best_xgboost_modello_rischio_*.pkl` (5 file) | 3 (modello) | `scripts/train_risk_model.py` / `mobile/train_risk_model.py` | `scripts/nightly_job.py` (fallback per mtime!), `scripts/predict_risk.py` | data nel nome file (UTC) | **cancellarli romperebbe il fallback del nightly job**; sostituibili solo dopo Fase D |
| T-09 | `mobile/models/classifica_modelli.csv`, `modello_*_meta.json` | 4 (manifest) | training/retraining | audit modelli | timestamp nel nome | conservare |
| T-10 | `models/registry/risk_model_*.json` | 4 (registry) | `mobile/model_versioning.py` (ModelVersionManager) | `scripts/nightly_job.py` (`select_model`: registry → fallback mtime) | versione nel nome | **preservare obbligatoriamente**: è il canale primario di selezione modello |
| T-11 | `examples/mobile_devices/dataset_ml_sismico.csv` | 6 (dimostrativo) | export storico | `scripts/nightly_job.py` (`DEMO_DATA_CSV`, bloccato da guardia `--allow-demo-data`), `monthly_retrain_job.py` | snapshot storico | demo; il nightly job deve rifiutarlo senza flag esplicita |
| T-12 | `examples/mobile_devices/*.geojson`, `output_eventi_georeferenziati.csv.gz`, `scoperte_automatiche.csv.gz`, xlsx | 6 | analisi mobile storica | pagine Streamlit (`pages/`) | snapshot | dimostrativi; non usati dai job |
| T-13 | `scripts/CampiFlegrei_StationXML.xml` | 1 (input) | export FDSN stazioni | download waveform (`--stations-csv` non richiesto), riferimento di rete | snapshot metadati stazioni | rigenerabile da FDSN |
| T-14 | `test_results/workflow_test_20260630_171015.json` | 4 (log test) | `scripts/test_workflow.py` | nessun consumatore di runtime | timestamp | eliminabile a piacere; **non eliminare gli altri JSON in `test_results/` (non tracciati, §5)** senza audit |

---

## 4. Matrice produttore → consumatore (artefatti runtime fuori da Git)

Percorsi **fondamentali per i job**; assenti nella sandbox di CI, presenti su Colab/locale.

| ID | Percorso / formato | Categoria | Produttore | Consumatori | Note di stato |
|---|---|---|---|---|---|
| R-01 | `data/db/seismic_output.duckdb` | 3 | `ingest_runs_to_db.py`, `scripts/sync_ingv_catalog.py`, `scripts/run_dvv_pipeline.py` | training (`ml_features_ready_view`), b-value (`catalog_events`), nightly job (migrazione attesa in Fase D) | archivio consolidato canonico; la sua assenza rende non certificabili catalogo e target |
| R-02 | `catalog_events` (tabella in R-01) | 1 | `sync_ingv_catalog.py` (stati OK/EMPTY/FAILED, PR #56) | b-value, vista ML (`eventi_catalogo_6h`), diagnostica dv/v | `catalog_max_ts` in `catalog_sync_log` = data di validità |
| R-03 | `catalog_sync_log` (tabella) | 4 | `sync_ingv_catalog.py` | futura selezione etichette negative (backlog) | registro di certificazione della copertura |
| R-04 | `runs/<run_name>/waveforms/*.mseed` | 1 | `run_pipeline.py` / download FDSN | `compute_mseed_deltas.py`, `src/interferometry/dvv.py` (lista ordinata di directory) | nome `*_{STATION}_{CHANNEL}.mseed`, data `YYYYMMDDT000000` |
| R-05 | `runs/<run_name>/interim/catalog_events.csv` | 2 | `run_pipeline.py` (download catalogo del run) | fallback b-value (unico fallback ammesso, PR #55) | valido solo per la finestra del run |
| R-06 | `runs/<run_name>/{interim,processed,maps,mobile_analysis}/` | 2 | `run_pipeline.py` (`setup_run_directory`) | ingest DuckDB, analisi mobile | `cleanup_run_directory` fa `rmtree` del run: **i consumatori a valle devono aver già ingerito** |
| R-07 | `runs/real_ingv/ccf_cache/ccf_6pairs_{fmin}_{fmax}Hz.npz` | 2/3 | `src/interferometry/dvv.py` (`compute_or_update_ccf_cache`, salvataggio atomico) | `compute_network_dvv`, `run_regimes_from_caches`, diagnostica | cache incrementale; **senza manifest parametri** (backlog Fase C: una cache non conforme all'attuale banda viene riutilizzata) |
| R-08 | `runs/real_ingv/reports/*.csv/png` | 5 | `run_dvv_pipeline.py`, `analyze_dvv_diagnostics.py` | report geotodici | la data di validità è l'ultimo giorno della cache CCF, non la data del file |
| R-09 | `subsurface_dvv_daily`, `subsurface_dvv_pairs`, `subsurface_regimes_daily` (tabelle R-01) | 3/5 | `run_dvv_pipeline.py` (upsert idempotente), `regimes.py` | vista ML (LEFT JOIN su data con lag causale), diagnostica, tomografia | `is_baseline` presente; escludere dal training (backlog Fase C) |
| R-10 | `mobile/alerts/alerts_log.{csv,jsonl}` | 4 | `mobile/alert_system.py` (append) | audit allarmi, dashboard | append-only; `.gitignore` li esclude ma la directory esiste |
| R-11 | `mobile/models/*.pkl` runtime (nuovi retraining) | 3 | `monthly_retrain_job.py` → `examples/mobile_devices/train_modello.py` | `nightly_job.py` fallback mtime | il job mensile scrive nel path che il nightly legge: catena da preservare |
| R-12 | `logs/pipeline.log`, `mobile/logs/*.log` | 4 | logger pipeline | diagnosi | `.gitignore`: `logs/` |
| R-13 | `test_results/workflow_test_*.json` (non tracciati) | 4 | `scripts/test_workflow.py` | nessuno | log di esecuzione; nessun job li consuma |
| R-14 | `mlflow.db` | 4 | tracciamento esperimenti | nessun job schedulato | `.gitignore` lo esclude dal repo |
| R-15 | `/content/tmp_waveforms/` (scratch SSD Colab) | 1/2 | download su runtime Colab | `dvv.py` (seconda directory di ricerca) | effimero: il daily run deve tollerarne l'assenza |
| R-16 | `mlruns/` (artefatti per run MLflow) | 4 | tracciamento esperimenti | nessun job schedulato | `.gitignore` la esclude; rigenerabile solo rieseguendo gli esperimenti |

Nota: gli artefatti tabellari R-02, R-03 e R-09 vivono nel file DuckDB R-01: il censimento ne verifica l'esistenza tramite il file contenitore (suffisso `#tabella` nel registro); la loro validità e' certificata dai registri interni (`catalog_sync_log`), non dal filesystem. **R-09 e' un unico GRUPPO di artefatti** che rappresenta le tre tabelle `subsurface_dvv_daily`, `subsurface_dvv_pairs` e `subsurface_regimes_daily` (stesso produttore e contratto): il censimento verifica SOLO il contenitore, non l'esistenza delle singole tabelle (verifica dinamica rimandata alla Fase D). R-06 e' un artefatto di directory (le sottodirectory di ciascun run); il censimento espone contatori separati `n_matches`, `n_files` e `n_directories`.

---

## 5. Verifica: nessun job dipende da artefatti fragili

Controllo incrociato richiesto dall'audit («nessun daily/nightly run o report dipenda da artefatti
cancellabili»), verificato con `grep` sui job schedulati e sui report:

**Tipo di verifica dichiarata:** tutte le dipendenze della tabella seguente sono verificate **staticamente** (lettura del codice dei job e dei report). Nessuna dipendenza e' stata verificata **mediante esecuzione end-to-end** su un runtime reale con dati INGV vivi: limite esplicito ripreso in §5.1.

| Job / report | Artefatti letti | Esito verifica |
|---|---|---|
| `scripts/nightly_job.py` | `models/registry/*.json` (T-10) → fallback `mobile/models/*.pkl` (T-08/R-11); `examples/mobile_devices/dataset_ml_sismico.csv` (T-11, **guardia `--allow-demo-data`**); `--stations-csv` (R-04, fix PR #56) | ⚠️ **Dipendenza critica**: il fallback richiede che `mobile/models/*.pkl` e il registry NON siano mai cancellati. Nota: `live_data_csv` punta ancora a `DEMO_DATA_CSV` (legacy, migrazione DuckDB prevista in Fase D) |
| `scripts/monthly_retrain_job.py` | `examples/mobile_devices/dataset_ml_sismico.csv` (T-11, dimostrativo), `examples/mobile_devices/train_modello.py`; scrive in `mobile/models/` | ⚠️ Il retraining usa un dataset dimostrativo: coerenza da ridefinire in Fase D; l'artefatto T-11 non va eliminato prima di quella fase |
| `scripts/continuous_ingestion.py` | `--stations-csv`, waveform dei run; scrive su R-01 | ✔️ nessuna dipendenza da artefatti cancellabili (i run ingeriti possono poi essere puliti) |
| `run_pipeline.py` | catalogo INGV FDSN, waveform (R-04), `runs/<run>/…`; cleanup finale del run | ✔️ ordine corretto: ingest a valle del download prima del cleanup |
| `run_dvv_pipeline.py` / regimi | cache CCF (R-07), DuckDB (R-01), scrive tabelle R-09 + report R-08 | ⚠️ R-07 è l'unica dipendenza non autosufficiente: rigenerabile dalle waveform (R-04), ma la cache è incrementale e senza manifest (Fase C) |
| Report geotodici (`docs/`, `data/derived/`) | T-01…T-06 | ✔️ snapshot congelati al cutoff 2026-11-26; la loro validità geotodica è dichiarata nel nome file |

**Conclusione della verifica:** sulla base della sola verifica statica, nessun artefatto
identificato e' oggi eliminabile in sicurezza; i candidati teorici a pulizia futura (T-07,
T-12, T-14, R-13, R-16) o non hanno consumatori di runtime o sono già esclusi da Git.
Questa conclusione **non equivale** a una verifica end-to-end dei flussi: le dipendenze
segnate con ⚠️ devono essere riesaminate su runtime reale prima di ogni intervento, e nessun
artefatto va dichiarato eliminabile sulla sola base della sua assenza dai job schedulati.
Ogni intervento dovra' passare per questa matrice.

### 5.1 Limiti espliciti della verifica statica

- La ricerca testuale nei job **non esegue** i flussi: percorsi condizionali, fallback e percorsi
  legacy (es. `DEMO_DATA_CSV` in `nightly_job.py`) possono attivarsi solo a runtime.
- Le criticita' già note restano **aperte** e non sono risolte da questa fase: il riferimento
  legacy al dataset dimostrativo nel nightly job (migrazione DuckDB in Fase D2), il retraining
  mensile su dataset dimostrativo (Fase D3), la cache CCF senza manifest parametri (Fase C),
  la doppia via registry/fallback nella selezione modello (Fase D2).
- Una verifica dinamica (esecuzione dei job in ambiente controllato con artefatti pilota) e'
  pianificata come parte della Fase D, quando i flussi verranno comunque modificati.

---

## 6. Doppia data: esempi concreti

- `runs/real_ingv/reports/subsurface_dvv_*.csv` rigenerato il 2026-12-10 ha
  **data di produzione 2026-12-10** ma **data di validità 2026-11-26** se la cache CCF si ferma
  lì: il report deve dichiararlo, altrimenti comunica uno stato geotodico non aggiornato.
- Un report generato da un run `FAILED`/`PARTIAL` deve dichiarare copertura incompleta e ultima
  osservazione valida (contratto di stato §2), non simulare uno stato aggiornato.
- Il `catalog_sync_log` (PR #56) fornisce `catalog_max_ts`: è la **data di validità** canonica del
  catalogo per il target ML e per le etichette negative (backlog §8).

---

## 7. Strumento di censimento verificabile

`scripts/artifact_inventory.py` implementa il contratto §2 come **registro dichiarativo in codice**
(`ARTIFACTS`: un record per ogni artefatto di §3–§4) e un censimento del filesystem che riporta,
senza modificare nulla, per ciascun artefatto: esistenza, dimensione, mtime (data di produzione) e
stato osservato (`SUCCESS`/`MISSING`/`PARTIAL` per pattern con wildcard). Il registro è validato da
test (`tests/test_artifact_inventory.py`): ogni ID è unico, ogni categoria è una delle 6 ammesse,
ogni record ha produttore e consumatori. Il censimento è pensato come base per il manifest dei run
(futura estensione operativa, fuori dal perimetro di questa fase).

```bash
# Censimento (diagnostico, non tocca alcun file):
python scripts/artifact_inventory.py --json censimento.json
python scripts/artifact_inventory.py            # report tabellare su stdout
```

**Corrispondenza documento ↔ registro imposta da test:**
`tests/test_artifact_inventory.py::TestCoperturaDocumento` estrae gli ID `T-*`/`R-*` da questo
documento e verifica che il registro Python li copra **tutti e soli** quelli: un'unica fonte
dichiarativa coerente, senza far coincidere artificialmente i conteggi.

Lo stato osservato dallo strumento e' `PRESENT`/`MISSING` (sola presenza fisica, §2); gli stati
operativi del contratto richiedono manifest dei run ed evidenze di produzione e restano la base
della futura interfaccia di stato dei report geotodici (§8).

---

## 8. Collegamenti con il piano delle fasi

- **Fase D (ML)**: userà questa matrice per definire bundle training/inferenza coerenti
  (registry T-10 + bundle `.pkl` PR #49) e migrare `nightly_job.py` da `DEMO_DATA_CSV` al DuckDB.
- **Fase C (interferometria)**: aggiungerà il manifest parametri alla cache R-07 e l'esclusione
  `is_baseline` dal training; censura dell'orizzonte 7g nel rischio prospettico.
- **Etichette negative**: useranno `catalog_sync_log`/`catalog_max_ts` (R-03) come confine di
  validità del target.
- **Ricalcolo ML**: solo dopo le fasi precedenti, come da piano.

---

## 9. Registro delle decisioni

| # | Decisione | Motivo |
|---|---|---|
| B-1 | Nessuna cancellazione in Fase B | mappa produttore→consumatore incompleta fino a Fase D; rischio di rompere nightly job |
| B-2 | `mobile/models/*.pkl` e `models/registry/` sono artefatti operativi critici (T-08/T-10) | il nightly job li legge come canale primario e fallback |
| B-3 | `examples/mobile_devices/dataset_ml_sismico.csv` resta invariato finché `monthly_retrain_job.py` non migrato (Fase D) | il job mensile ne dipende per esistenza |
| B-4 | `runs/mappe_scoperte_automatiche/` conservato come prodotto geotodico storico non rigenerabile | nessun consumatore runtime, valore scientifico documentato |
| B-5 | Il contratto di stato (§2) è la base del futuro manifest dei run | il daily run deve conoscere SUCCESS/PARTIAL/FAILED/STALE/MISSING |
