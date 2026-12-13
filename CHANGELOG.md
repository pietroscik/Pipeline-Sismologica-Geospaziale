CHANGELOG
=======
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Fixed
- **D3-G.0 — bug su dati reali (post-merge PR #68, scoperto in Colab
  2026-12-12)**: il confronto b-value falliva con `TypeError: Invalid
  comparison between dtype=datetime64[ns, UTC] and Timestamp` perche' i
  timestamp del CSV b-value sono TZ-AWARE UTC (la griglia del modulo e'
  obbligatoriamente tz-aware, contratto D3-A) mentre le serie del DB
  sono NAIVE-UTC (convenzione TIMESTAMP DuckDB della pipeline). Il lato
  CSV viene ora normalizzato a naive-UTC — la STESSA convenzione
  interna di `bvalue_series.compute_bvalue_rolling` — prima di ogni
  confronto. I test sintetici usavano CSV naive e non intercettavano il
  caso. 2 test nuovi (CSV tz-aware accettato con intersezioni corrette,
  non-regressione CSV naive). Corretto anche un commento malformato
  nella sezione b-value (residuo di una sostituzione, finito nel merge).

- **Audit 2026-12-11, P0 qualita' dati — catalogo eventi NAZIONALE nel DB
  dei Campi Flegrei**: il DB reale conteneva 5246 eventi di cui 3892 (74%)
  FUORI dal bbox flegreo (lat 35-47, lon 6-36: Appennino, Tirreno, ecc.),
  ingeriti storicamente da un CSV interim scaricato senza filtro
  geografico; 48 con M>=3.5 inquinavano fino a 43 ore di Target_Allarme.
  Difesa in profondita' a tre livelli:
  1. `ingest_catalog_events` ESCLUDE con audit esplicito (contatore nel
     log, mai silenzioso) gli eventi fuori dal bbox canonico (stazioni C*
     + margine, regola unica `resolve_bbox` di sync_ingv_catalog);
  2. la vista `ml_features_ready_view` filtra sul bbox sia
     `catalog_hourly` (feature catalog_n/catalog_max/eventi_catalogo_6h/
     magnitudo_max_6h) sia la generazione del `Target_Allarme`: un evento
     grave nazionale NON genera allarme per i Campi Flegrei;
  3. `scripts/clean_catalog_events_bbox.py` rimuove con REPORT DI AUDIT
     (dry-run di default, `--apply` idempotente, report JSON in reports/)
     gli eventi fuori bbox gia' presenti nel DB di produzione.
  Scoperta emersa dalla validazione D3-B della serie b-value (PR #66): le
  finestre " mancanti" nel periodo 2026-09/11 erano il bbox di load_catalog
  che escludeva correttamente il catalogo nazionale. 7 test nuovi
  (`TestGuardiaBboxCatalog`, `tests/test_clean_catalog_bbox.py`).
- **Revisione PR #67 — irrigidimento su cinque punti**: (1) coordinate
  NULL nello script di pulizia: classificazione a tre vie (`in_bbox`,
  `fuori_bbox`, `null_coords`) con lo STESSO predicato SQL in audit,
  conteggi e DELETE; le coordinate mancanti NON sono eliminabili (non
  verificabili spazialmente) e vengono segnalate per revisione manuale;
  (2) test della vista con evento fuori bbox inserito DIRETTAMENTE in
  catalog_events (bypass della guardia ingest): la vista ricreata NON lo
  fa contribuire a Target_Allarme ne' alle feature; anche un evento con
  coordinate NULL resta invisibile alla vista; (3) audit PERSISTENTE
  prima di ogni cancellazione: backup completo CSV + sha256 verificato
  + coerenza backup/eliminati + procedura di ripristino verificabile
  (`--restore <backup.csv>`, idempotente sulla chiave event_id);
  (4) il ramo CSV di `load_catalog()` ora applica il filtro spaziale
  (bbox canonico, coordinate mancanti escluse come nel ramo DB) e
  RIFIUTA un CSV privo di latitude/longitude: nessun bypass del bbox;
  (5) coerenza verificata del bbox: fallback IDENTICO in ingest, vista,
  sync e load_catalog (`FALLBACK_BBOX == DEFAULT_BBOX`), confini
  INCLUSIVI sia in pandas (guardia) sia in SQL (BETWEEN) con test su
  eventi esattamente sul bordo. 10 test nuovi.
- **Seconda revisione PR #67 — integrita' operativa della pulizia**:
  (1) MANIFESTO JSON (bbox effettivo, conteggi, elenco event_id, percorso
  e sha256 del backup) persistito e VERIFICATO dal disco PRIMA della
  DELETE: se il processo si interrompe, il manifesto esiste gia'; (2)
  ATOMICITA' backup/cancellazione: UNA connessione, UNA transazione — il
  set degli event_id da eliminare viene CONGELATO leggendolo dentro la
  transazione, la DELETE agisce sull'esatto set congelato e il numero di
  righe e' verificato PRIMA del commit (mismatch -> ROLLBACK, DB intatto,
  backup+manifesto restano come prova); (3) `--restore` verificabile dal
  MANIFESTO: sha256 del backup vs manifesto, schema e coerenza degli
  event_id, conflitti con righe presenti ma di contenuto DIVERSO
  RIFIUTATI esplicitamente (nessuna sovrascrittura silenziosa), righe
  identiche gia' presenti saltate senza duplicazione. 5 test nuovi
  (rollback su cancellazione parziale, abort su backup alterato,
  restore rifiutato per sha/conflitto/backup assente, idempotenza).

### Added
- **Fase D3-G.0 — censimento delle coperture delle serie di stato
  crostale** (linea di ricerca D3-G: integrazione geodetico-sismologica,
  aperta alla chiusura di D3-B.1/.2/.3): `scripts/geodetic_coverage_census.py`
  inventaria in READ-ONLY le tabelle temporali del DuckDB (raw_deltas,
  subsurface_dvv_*, dvv_decorrelation_*, waveform_energy_*, anomalies,
  catalog_events) dichiarando per ognuna: estremi, risoluzione inferita
  (oraria/giornaliera), completezza, numero di buchi e buco piu' lungo;
  intersezioni di copertura col catalogo sismico e, via `--bvalue-csv`,
  con le finestre b-value stimate di D3-B. Tabelle assenti/vuote/senza
  colonna temporale: dichiarate, MAI saltate in silenzio. Motivazione
  (scoperta 2026-12-12): le serie di stato crostale coprono ~2026-09 ->
  2026-12 mentre gli episodi sismici con b-value stimabile sono
  2025-02/2025-09/2026-08: l'analisi sincronizzata e' oggi impossibile,
  e il censimento lo dichiara con numeri verificabili. Perimetro FASE A:
  nessun dato nuovo, nessuna modifica a contratto D1/vista ML/consumer.
  7 test (`tests/test_geodetic_coverage_census.py`).
- **Revisione PR #68 — copertura OSSERVATA, non solo envelope**: (1)
  l'intersezione col catalogo distingue la sovrapposizione degli ESTREMI
  (envelope) dai GIORNI OSSERVATI IN COMUNE (griglie effettivamente
  osservate: un evento dentro l'envelope ma su un giorno di buco NON
  conta come sovrapposizione); l'intersezione col b-value distingue
  TRE livelli: dentro envelope, stima con osservazione allo STESSO
  PASSO, finestra [t-72h, t) INTERAMENTE coperta da osservazioni
  geodetiche; (2) risoluzione inferita dalle DIFFERENZE tra timestamp
  distinti (mediana, quantili 25/75/90, intervallo dominante,
  regolarita%): classificazione oraria/giornaliera SOLO se dominante e
  mediana concordano, altrimenti dichiarata IRREGOLARE, mai forzata;
  (3) AUDIT righe: totali, con timestamp NULL, distinti, duplicate sul
  timestamp; (4) --bvalue-csv inesistente = ERRORE esplicito (rc=2),
  mai un report apparentemente completo senza la verifica richiesta.
  9 test (aggiunto il caso chiave: envelope > 0 ma giorni osservati
  comuni = 0).
- **Seconda revisione PR #68 — semantica della copertura**: (1) la
  copertura della finestra b-value [t-72h, t) distingue TRE semantiche:
  ORARIA CONTINUA (serie orarie: tutti i 72 passi osservati, campo
  `finestre_72h_interamente_coperte`), GIORNALIERA CAMPIONATA (serie
  giornaliere: campo SEPARATO `finestre_con_tutti_i_giorni_osservati`
  + `giorni_osservati_per_finestra_mediana` — tre campioni/giorno NON
  sono copertura continua e NON vengono MAI chiamati '72h interamente
  coperte'), IRREGOLARE (non valutabile); (2) le serie IRREGOLARI non
  ricevono piu' una griglia giornaliera forzata: le metriche su
  griglia regolare (completezza, buchi, passi attesi) sono dichiarate
  `non_valutabile_risoluzione_irregolare`, la copertura si misura sui
  timestamp effettivi (`giorni_osservati`); (3) il confronto b-value e'
  INDIPENDENTE dalla presenza di catalog_events (vincolo `and cat`
  rimosso: il confronto CSV<->serie non richiede il catalogo). 10 test
  (rifiuto della falsa copertura continua, serie irregolari senza
  griglia forzata, b-value senza catalogo).
- **Terza revisione PR #68 — confini della finestra civile**: la
  copertura ORARIA CONTINUA della finestra [t-72h, t) verifica ogni
  bucket orario INTERSECATO dalla finestra — inclusi i bucket PARZIALI
  ai bordi quando t non e' allineato all'ora (es. t=05:30: 73 bucket,
  due mezzi). Prima il controllo usava solo 72 chiavi allineate e
  poteva dichiarare copertura integrale con confini non verificati.
  3 test nuovi: t non allineato con copertura intera, bucket parziale
  di confine MANCANTE -> copertura rifiutata (0), t allineato che non
  vede il bucket oltre il confine (t escluso, come da contratto).
  NOTA di coerenza: i conteggi test nelle voci precedenti (7, 9) si
  riferiscono allo stato al momento di ciascuna revisione; la suite
  finale della PR e' di 13 test.
- **Quarta revisione PR #68 — bucket != copertura temporale**: la
  metrica unica 'finestre_72h_interamente_coperte' (copertura di
  BUCKET: un'osservazione QUALUNQUE nel bucket intersecato lo copre) e'
  SOSTITUITA da DUE metriche con semantiche distinte, mai equiparate:
  'finestre_72h_copertura_bucket' (bucket intersecati con almeno
  un'osservazione) e 'finestre_72h_copertura_temporale_continua'
  (regola di validita' ESPLICITA: un'osservazione oraria al timestamp
  o rappresenta l'ora SEGUENTE, validita' [o, o+1h); la finestra
  [t-72h, t) e' coperta se l'unione degli intervalli la copre
  interamente — un'osservazione alle 05:45 NON copre la porzione
  [05:00, 05:30) della finestra, mentre il bucket risulterebbe
  'coperto'). 4 test: allineata (entrambe 1), osservazione nel bucket
  ma fuori dalla porzione parziale (bucket 1, temporale 0 — il caso
  della revisione), osservazione prima della finestra con validita'
  che copre il bordo sinistro (entrambe 1), bucket mancante (entrambe
  0). Suite finale: 14 test.
- **Riserva scientifica (quinta revisione PR #68) — validita'
  oraria ASSUNTA, non dimostrata**: la regola [o, o+1h) (un'osservazione
  puntuale rappresenta l'ora SEGUENTE) e' esplicita e coerente ma NON e'
  ancora una proprieta' dimostrata delle misurazioni geodetiche del DB.
  La metrica e' quindi qualificata STIMATA: campo rinominato
  'finestre_72h_copertura_temporale_continua_STIMATA', il report JSON
  riporta 'regola_validita_osservazione' con la dichiarazione
  esplicita dell'assunzione NON dimostrata, la docstring del modulo
  contiene la RISERVA SEMANTICA e la verifica della semantica fisica
  dei timestamp (provenienza e regola di validita' dell'acquisizione)
  e' demandata a D3-G.1 (censimento provenienze). Nessuna modifica
  agli algoritmi: solo qualificazione onesta della metrica.
- **Fase D3-A — serie sperimentale del b-value rolling** (feature
  engineering, feature RISERVATA invariata nel contratto D1):
  `src/bvalue_series.py` implementa `compute_bvalue_rolling` con finestra
  causale W_t = [t-24h, t), riusando l'estimatore rigoroso della PR #55
  (detect_mag_resolution, MAXC con **bordo inferiore del bin** e Utsu dM/2
  applicati a OGNI finestra, non ereditati: MAXC ricalcolato localmente),
  soglie motivate statisticamente (MAXC >= 50 eventi per la stabilita'
  dell'estimatore, AML >= 30), NULL dichiarati (MAI zero o imputati),
  dedup per event_id, indipendenza dall'ordine di acquisizione e
  invarianza a eventi futuri rispetto a t. `scripts/compute_bvalue_series.py`
  produce l'artefatto SPERIMENTALE (CSV + meta con provenienza e copertura).
  NESSUNA modifica a vista ML, contratto, predict_live, bundle, selettore,
  baseline shadow. 15 test (`tests/test_bvalue_series.py`) su tutti i casi
  della revisione D3 (finestra esatta, limiti inclusi/esclusi, leakage,
  soglie, duplicati, permutazione, riproducibilita', Mc per finestra,
  catalogo vuoto, feature ancora riservata).

### Fixed (lineage documentata, nessun codice runtime toccato)
- Scoperto che `calculate_rolling_b_value` in `train_risk_model.py` e'
  CODICE MORTE (zero chiamate): segnaposto degenerato (proxy di magnitudo,
  Mc fisso al minimo osservato, fillna(0)) che documenta l'intenzione
  "la calcoleremo in Python" mai realizzata. Inoltre: la colonna
  bvalue_rolling_24h NULL viene imputata a 0 dal training
  (ffill().fillna(0)) -> i bundle esistenti sono addestrati con una
  colonna costante-zero dichiarata nei metadati (lineage 211536/125753).


### Fixed
- **Fase D2 — revisione post-merge della shadow selection** (nessuna
  modifica runtime): lo stato della selezione attuale in
  `shadow_model_selection.py` non accorpera' piu' in LEGACY_UNCERTIFIED i
  casi diversi: ora usa `deployment_state_for()` dell'audit D2 (regola
  canonica a QUATTRO stati, unica implementazione, riusata anche da
  `build_report` dell'audit: CERTIFIED / LEGACY_UNCERTIFIED /
  UNVERIFIED_COMPATIBILITA / NO_USABLE_MODEL).

### Added
- Robustezza del selettore shadow: **SHA-256** degli artefatti selezionati
  (riproducibilita' tra copie del repository, oltre l'mtime),
  ordinamento stabile a parita' di mtime (tie-break lessicografico),
  tolleranza a file rimossi/modificati durante la scansione (registrati in
  `errori_lettura`), distinzione tra **divergenza dell'artefatto** e
  **divergenza dello stato**, e `policy_version` tracciata.
- **Shadow execution persistente**: `--log-jsonl PATH` appende una riga
  JSON per run (timestamp UTC, run_id, hash SHA-256, selezione legacy e
  contrattuale, stato D1, compatibilita' consumatore, divergenze,
  motivazione, versioni contratto/policy, errori) — osservazione
  append-only senza interferire col job operativo. Corretto il caso
  degradato: con candidati presenti ma NESSUN modello selezionabile
  (`NO_USABLE_MODEL`) la registrazione NON si interrompe piu'
  (StopIteration) e la compatibilita' e' `null`.
- Robustezza filesystem completa della catena hash/ordinamento:
  `_sha256` con `os.fstat()` PRIMA e DOPO la lettura SUL FILE DESCRIPTOR
  effettivamente letto (nessuna riapertura del percorso): confronta
  st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns — intercetta anche la
  sostituzione same-size con timestamp ripristinato. Artefatto modificato
  durante l'hash -> errore registrato e hash NON dichiarato (nessuna
  riproducibilita' garantita su contenuto non verificato; nota esplicita:
  l'hash certifica i byte letti nello snapshot, NON l'identita' col
  contenuto classificato dall'audit in un istante diverso).
  `_sort_key` tollerante a file rimossi prima dell'ordinamento; errori
  sempre in `errori_lettura`.


### Added
- **Fase D2 — selezione modello in SHADOW MODE** (nessuna modifica al
  runtime): `scripts/shadow_model_selection.py` esegue in parallelo la
  selezione ATTUALE (replicata fedelmente dall'audit D2: registry
  xgboost -> fallback mtime) e la selezione NUOVA del contratto D1
  (deterministica e tracciabile: 1) bundle CERTIFIED piu' recente per
  mtime con tie-break sul nome; 2) LEGACY_UNCERTIFIED compatibile per
  politica transitoria esplicita; 3) NON_VERIFICATA; 4) NO_USABLE_MODEL),
  producendo il confronto prima/dopo con divergenza, motivazione e
  continuita' misurata. La conformita' D1 e la compatibilita' col
  consumatore attuale sono riportate SEPARATAMENTE (un bundle CERTIFIED
  non e' caricabile dal consumatore attuale: l'adozione reale richiedera'
  la migrazione del consumatore). Riusa integralmente l'audit D2 e il
  contratto D1 (nessuna regola replicata). 13 test
  (`tests/test_shadow_model_selection.py`).
  **Risultato misurato (2026-12-10): DIVERGENZA NO** — il selettore
  contratto sceglierebbe oggi lo stesso Booster grezzo via policy
  transitoria (nessun bundle CERTIFIED esiste): l'introduzione in shadow
  non cambia la selezione operativa finche' il retraining (D3) non
  produrra' bundle conformi.


### Added
- **Fase D2 — audit iniziale della deployment ML** (read-only, nessun
  cambiamento comportamentale): `scripts/audit_ml_deployment.py` ricostruisce
  la catena EFFETTIVA `nightly_job.py -> select_model() -> predict_live.py`
  (consumatore legacy) DISTINTA dall'inferenza standard
  `predict_risk.py -> load_artifact()`, e per ogni artefatto riporta
  separatamente: conformita' D1 (riusando `validate_bundle`, nessuna regola
  replicata), compatibilita' col consumatore legacy, compatibilita'
  dell'inferenza standard, compatibilita' semantica (NON_VERIFICATA
  staticamente, mai assunta). La selezione simulata replica ESATTAMENTE la
  risoluzione di `select_model`: registry del selettore
  `mobile/models/xgboost/current/model.joblib` (non random_forest) ->
  fallback mtime. Tre registri distinti e mai confusi: registry del
  selettore, manifest JSON `models/registry/` (non operativo), tracking
  MLflow (nessun job lo consulta). Lo stato del deployment dipende dal
  modello SELEZIONATO e dalla sua compatibilita' col consumatore effettivo,
  non dalla sola esistenza di bundle conformi non selezionati. La
  continuita' del monitoraggio NON e' dichiarata garantita: il report
  misura i 4 punti `sys.exit(1)` di `nightly_job.py`; la continuita' senza
  previsione ML e' requisito FUTURO di D2. Compatibilita' del consumatore
  effettivo a tre stati (`SI`/`NO`/`NON_VERIFICATA`, criterio runtime
  esatto `"xgboost" in str(type(model))`; `.pth` mai ispezionato con joblib
  e sempre `NON_VERIFICATA`) e stato deployment a quattro stati
  (`CERTIFIED` / `LEGACY_UNCERTIFIED` / `NO_USABLE_MODEL` = incompatibilita'
  VERIFICATA / `UNVERIFIED_COMPATIBILITA` = incertezza non accertata).
  Test in `tests/test_audit_ml_deployment.py` (Booster reale vs falso
  Booster, .pth non deserializzabile da joblib, stati separati
  artefatto/selezione/deployment).
  **Baseline misurata (2026-12-10, corretta)**: registry del selettore
  assente (`xgboost/current/model.joblib` non esiste) -> selezione via
  fallback mtime -> Booster XGBoost grezzo -> **caricabile dal consumatore
  effettivo `predict_live.py`** (ramo xgboost), NON conforme D1, rifiutato
  dall'inferenza standard. Manifest JSON: regressore legacy su dataset
  dimostrativo con artifact_path Windows non portabile. Stato deployment:
  `LEGACY_UNCERTIFIED`; continuita' attuale: NON GARANTITA.


### Changed
- **Fase B — revisione correttiva della PR #58 (post revisione indipendente)**:
  - registro `ARTIFACTS` allineato ALLA MATRICE DOCUMENTALE (T-01…T-14,
    R-01…R-16 senza buchi: aggiunti T-14, R-02/R-03/R-09 tabellari via
    suffisso `#tabella`, R-06 come artefatto di directory, R-15 scratch
    Colab assoluto, R-16 `mlruns/` separato da `mlflow.db`); la
    corrispondenza documento ↔ registro e' ora imposta dal test
    `TestCoperturaDocumento` (un'unica fonte dichiarativa);
  - `_match()` riscritto con glob completo: wildcard nel nome file E nelle
    directory intermedie (caso `runs/*/waveforms/*.mseed`), gruppi `{a,b}`,
    percorsi relativi e assoluti, deduplicazione dei match;
  - semantica degli stati chiarita: il censimento riporta stati OSSERVATIVI
    `PRESENT`/`MISSING` (sola presenza fisica), distinti dagli stati operativi
    del contratto `SUCCESS/PARTIAL/FAILED/STALE/MISSING` che richiedono
    manifest/evidenze; `ObservedArtifact` espone anche la
    `data_validita_dichiarata`;
  - documento §5: verifica delle dipendenze dichiarata STATIC_ONLY con nuovi
    §5.1 «Limiti espliciti della verifica statica»; corretto l'esempio CLI
    `--json censimento.json`.

### Changed
- **Fase B — micro-revisione finale della PR #59**: R-09 dichiarato
  esplicitamente GRUPPO di tre tabelle (`subsurface_dvv_daily/pairs`,
  `subsurface_regimes_daily`) con controllo solo sul contenitore DuckDB
  (verifica dinamica in Fase D); `ObservedArtifact` espone `n_matches`,
  `n_files` e `n_directories` separati (il nome `n_files` non conta più le
  directory); il test sulle duplicazioni ora e' effettivo (due alternative
  `{a,b}` che intercettano lo stesso file → 1 solo match).

### Added
- **Fase D1: contratto ML unificato** (`src/ml_contract.py` + `docs/CONTRATTO_ML.md`):
  fonte dichiarativa UNICA per il contratto temporale (istante di previsione
  = inizio ora t, finestre strettamente passate 6/12/24/48h, istantanee
  LAG 1h, target (t, t+6h], imputazione causale ffill+0), lo schema delle
  feature di `ml_features_ready_view` con tipi e finestre (32 colonne censite:
  31 AMMESSE in `MODEL_FEATURE_NAMES` + riservata `bvalue_rolling_24h` in
  `RESERVED_FEATURE_NAMES`, rifiutata dai bundle, esclusa da imputazione e
  ordine canonico; coerenza con la proiezione reale della vista SQL imposta
  da test bidirezionale), il contratto del bundle di inferenza (chiave
  obbligatoria `contract_version` — i bundle legacy senza versione NON sono
  automaticamente conformi — piu' chiavi optional tra cui `dataset_max_ts`
  come data di validita' geotodica del training) e le validazioni
  `validate_bundle`/`validate_feature_frame` con 46 test (incluse: UTC
  obbligatorio, duplicati rifiutati, stage pre/post imputazione,
  precondizioni causali dell'imputazione: ffill solo su input ordinato).
  Puramente additivo: D2 (inferenza live) e D3 (retraining) adotteranno il
  contratto senza definire validazioni parallele.


### Added
- **Fase B (audit 2026-12-10): contratto architetturale degli artefatti**
  — nuovo documento `docs/ARTEFATTI_CONTRATTO.md`: matrice completa
  produttore → consumatore per artefatti tracciati in Git E runtime fuori da
  Git (`runs/`, cache CCF, DuckDB, `mobile/models/`, registry, log, allarmi,
  scratch Colab), classificati nelle 6 categorie funzionali (input acquisiti /
  intermedi / persistenti / operativi / geotodici / dimostrativi) con contratto
  di stato `SUCCESS/PARTIAL/FAILED/STALE/MISSING`, doppia data (produzione vs
  validità geotodica), retention e rigenerabilità. Verificata l'assenza di
  job schedulati o report che dipendano da artefatti cancellabili in sicurezza.
- Nuovo strumento di censimento `scripts/artifact_inventory.py`
  (registro dichiarativo + verifica diagnostica del filesystem, nessuna
  modifica agli artefatti) con test dedicati
  `tests/test_artifact_inventory.py`.

### Fixed
- **Fase C critica (audit 2026-12-10 sez 3.1, P0): causalita' del target ML**
  — CONTRATTO TEMPORALE esplicito nella vista `ml_features_ready_view`:
  l'istante di previsione e' l'INIZIO dell'ora t; a quell'istante l'ora t e'
  in corso e NON osservabile. Pertanto:
  - finestre mobili strettamente PASSATE: `ROWS BETWEEN N PRECEDING AND
    1 PRECEDING` (era `... AND CURRENT ROW`) — 6/12/24/48 ore e le finestre
    catalogo contano SOLO ore t-1 e precedenti
  - colonne istantanee (numero_eventi, energia_*, is_data_complete,
    net_rms_*, n_stations_energy, frac_*) LAGGATE di 1 ora: espongono il
    valore dell'ora PRECEDENTE, chiusa e osservabile (stessi nomi di
    colonna, semantica documentata nello SQL)
  - il target resta (t, t+6h]: ora genuinamente FUTURO
  - PRIMA: un evento delle 10:35 era nelle feature della riga 10:00
    (`CURRENT ROW` + aggregazione `date_trunc('hour')`) E nel target della
    stessa riga — il modello leggeva il futuro (tutti i numeri
    MCC/PR-AUC prodotti finora vanno considerati non attendibili e
    ricalcolati dopo questo fix)
- Test anti-leakage AL BIT (`TestAntiLeakageOrCorrente`): iniezione di un
  evento alle 10:30 -> le feature della riga 10:00 restano identiche, cambia
  solo il target; la finestra eventi_catalogo_6h alla riga t non contiene MAI
  l'ora t; test di completezza/energia aggiornati alla semantica causale
### Added
- **Suite di interferometria del rumore sismico ambientale (dv/v)** per i
  Campi Flegrei, con requisito di causalita' stretta (zero data leakage):
  ogni stack, riferimento e normalizzazione dipende solo da giorni <= t e
  le statistiche z-score sono stimate esclusivamente sulla finestra
  `is_baseline`
  - `src/interferometry/dvv.py` (nuovo package): preprocessing giornaliero
    (merge/demean/resample 20 Hz, scarto per gap >50%, Butterworth 4o
    zero-phase, finestre 1800 s con scarto >10% gap, 1-bit + spectral
    whitening, FFT complex64), CCF multi-coppia (6 coppie azimutali su
    6 stazioni IV HHZ, coda +/-25 s, L2 per finestra), cache incrementale
    npz atomica con `gc.collect()` + `malloc_trim(0)` periodici
    (ritenzione heap glibc su Colab), stretching su coda tardiva (griglia
    321 punti +/-0.8%, interpolazione lineare, Pearson cc), baseline
    statica o mobile causale (90 giorni, ref_end = i - stack_days + 1),
    aggregazione di rete (dv_v_med/q25/q75/iqr, cc_med, n_pairs) e feature
    causali `dv_v_grad_5d`, `dv_v_zscore`
  - `scripts/sync_ingv_catalog.py`: sync idempotente del catalogo INGV
    (format=text a blocchi semestrali, anti-HTTP 413; dedup per event_id
    E prossimita' spazio-temporale 2 s / 0.1 M; bbox auto dalle stazioni
    flegree con fallback)
  - `scripts/run_dvv_pipeline.py`: CLI orchestratore; tabelle
    `subsurface_dvv_daily` (PK date) e `subsurface_dvv_pairs` (PK
    date+pair) upsert idempotenti; `--update-ml-view` estende
    ml_features_ready_view in modo auto-consistente (body inline, nessuna
    vista temporanea) con 7 colonne dv/v in LEFT JOIN su date
  - `scripts/analyze_dvv_diagnostics.py`: confronto multi-banda
    (0.5-2.0 vs 2.0-4.0 Hz), tomografia per raggio (TwoSlopeNorm RdBu),
    regimi sismici vs asismici (proxy energetico sum 10^1.5M), lead-lag
    nei 10 giorni prima di eventi M>=3.5 (escluso il baseline)
  - `tests/test_dvv_pipeline.py`: recupero del stretching noto
    (-0.25% +/-0.01, cc>0.99), anti-leakage al bit (150 giorni, alterazione
    dal giorno 120: passato invariato con baseline statica E mobile),
    z-score solo da is_baseline, idempotenza DuckDB (dv/v e catalogo),
    preprocessing whitened 1-bit
### Fixed
- **Ricetta di tuning completa**: `format_train_command` ora include TUTTI e
  cinque gli iperparametri ottimizzati (nuovi flag CLI `--dropout`,
  `--d-model`, `--weight-decay` in `train_risk_model.py`, prima assenti).
  Il bug: il comando stampato da `tune_transformer.py` riportava solo
  sequence-length e learning-rate, quindi il training finale della run
  reale 2026-11-28 avrebbe usato d_model=32 e dropout 0.3 di default invece
  dei vincitori d_model=16 / dropout 0.254 / wd 0.023
### Added
- **`scripts/tune_transformer.py`: ottimizzazione bayesiana (Optuna/TPE) degli
  iperparametri del Transformer** — lookback (6/8/12/24/48 ore, prima un
  default euristico mai tarato), learning rate (log-uniform 1e-5..1e-3),
  dropout (0.1..0.5), d_model (16/32/64), weight_decay (log-uniform
  1e-4..1e-1). L'objective e' il MCC sul validation interno (mai il test set:
  il test si valuta UNA sola volta con la configurazione vincitrice, comando
  `train_risk_model` pronto stampato a fine studio). CSV dei trial in
  `runs/tuning/optuna_trials.csv`. Dipendenza `optuna` aggiunta
- `train_temporal_transformer`: parametri `dropout`, `d_model`, `weight_decay`
  esposti nella firma (default invariati: 0.3/32/1e-2), documentati nei
  metadati del bundle
### Fixed
- **Transformer: regolarizzazione esplicita dopo lo StandardScaler (PR #49)**.
  Lo scaling causale ha rimosso la regolarizzazione implicita dello scaling
  grezzo: su ~1.400 finestre di training la rete memorizzava il train set in
  <10 epoche (run reale 2026-11-28: train loss 1.09->0.24 mentre val loss
  1.66->5.67; Transformer scivolato a PR-AUC test 0.094, sotto il caso).
  Interventi: learning rate default 1e-3 -> **2e-4**, **AdamW** con
  weight_decay=1e-2, **dropout 0.3** su embedding e encoder layer. Il
  checkpoint resta su MCC val (NON su -val_loss: il criterio loss aveva
  selezionato i pesi dell'epoca 1 nel caso reale 2026-11-27, val loss
  34.5->64.7 sotto pos_weight mentre la classificazione migliorava). Verifica
  sintetica: divergenza val loss ridotta (0.93->1.09, era 1.66->5.67) e il
  checkpoint MCC generalizza sul test (MCC 0.71)

- **Scaling causale in `train_temporal_transformer`**: `StandardScaler`
  fittato SOLO sul sub-train (primi 85%, coda del 15% riservata alla
  validation; zero leakage). Senza scaling le feature a scala larghissima
  (energia RMS in counts) schiacciavano i logit del Transformer in una banda
  strettissima (run reale 2026-11-28: [0.477, 0.489]) vanificando il
  checkpoint su MCC. Il medesimo scaler finisce nel bundle per l'inferenza
- **Bundle `.pkl` auto-consistente**: `main()` salva model + scaler +
  feature_names + threshold + lookback in un unico artefatto joblib.
  Train-serve skew azzerato: l'inferenza applica ESATTAMENTE lo stesso
  preprocessing del training
- **`scripts/predict_risk.py`**: inferenza standardizzata dal bundle (Transformer
  con finestre 3D lookback, XGBoost Booster/sklearn, Random Forest), con
  `--evaluate` (matrice di confusione su Target_Allarme) e `--output-csv`
- **Vista `waveform_energy_robust_hourly`**: energia RSAM-like normalizzata
  per stazione sulla mediana delle 168 ore PRECEDENTI (base settimanale
  causale, `ROWS ... 1 PRECEDING`: mai il presente). Log-rapporto log10
  immune a gain strumento e deriva non stazionaria; soglia 0.301 (~2x)
  marca le stazioni a energia raddoppiata
- **Feature robuste in `ml_features_ready_view`**: rimosse le 5 colonne non
  stazionarie (`rms_medio`, `rms_max`, `picco_max`, `rms_max_ultime_6h/24h`)
  e aggiunte 8 colonne causali: `net_rms_log_ratio_med`,
  `net_peak_log_ratio_med`, `n_stations_energy`, `frac_stations_2x_rms` +
  i rolling `net_rms_log_ratio_6h`, `net_rms_log_ratio_max_24h`,
  `frac_stations_2x_6h`, `frac_stations_2x_max_24h`. Storico
  retrocompatibile via ALTER TABLE

- **Feature energetiche dal MiniSEED (RSAM-like)**: `compute_mseed_deltas`
  estrae ora, per ogni finestra oraria e stazione, RMS e picco di ampiezza
  della traccia pre-processata (stessa banda di detection). L'energia REALE
  del segnale era assente nei soli conteggi di trigger (proxy delta_seconds
  degenere: banda 7.96-9.88 s, Moran 0.17). Output in
  `interim/station_energy_hourly.csv` (flag `--energy-csv`), parallelizzato
  con `--workers` come i trigger. Dopo questa estrazione i MiniSEED raw
  diventano ridondanti per la pipeline
- Nuova tabella DuckDB `waveform_energy_hourly` (PK stazione+canale+ora,
  ingest idempotente) con funzione `ingest_waveform_energy()`
- 5 feature nella vista ML: `rms_medio`, `rms_max`, `picco_max` (istantanee
  orarie, aggregate sulla rete) e `rms_max_ultime_6h`, `rms_max_ultime_24h`
  (finestre PASSATE, no data leakage). Storico retrocompatibile: colonne
  ALTER aggiunte, NULL per le run pre-energia

- `compute_mseed_deltas`: elaborazione parallela per file con
  `ProcessPoolExecutor` e nuovo flag `--workers` (0 = auto: min(4, CPU));
  l'elaborazione era single-thread (run reale 2026-11-28 su Colab: 2,6 GB
  di RAM usati su 51 disponibili e timeout della Fase 2 superato su 2.400
  file)
- `run_pipeline`: flag `--mseed-workers` per inoltrare i processi paralleli
  alla Fase 2

### Fixed
- `run_pipeline`: timeout della Fase 2 proporzionale al volume dei
  MiniSEED (`max(timeout*2, 5s/file)`) invece del fisso `timeout*2` (600s,
  superato dopo 10 minuti sulla run reale a 3 mesi)
- `run_pipeline`: con `--auto-ingest` l'ingest viene ANTICIPATA SEMPRE prima
  del training, non solo a DB assente. Un DB stantio su Drive (run
  precedente) lasciava al training una vista ML obsoleta (caso reale
  2026-11-28: 144 ore vecchie vs 618 nuove, target tutto a 0)
- `train_risk_model`: selezione del best model ora deterministica e basata su
  average precision sul test (tie-break: MCC, poi transformer >
  random_forest > xgboost). Il vecchio criterio `test_f1_score` con `>`
  stretto, con pareggi a 0.0, selezionava sempre il primo modello addestrato
  (XGBoost, il peggiore: ROC-AUC 0.089 inverso)

### Added
- **Target da catalogo eventi INGV (ground truth)**: `Target_Allarme = 1` se
  nelle prossime `horizon_hours` il catalogo contiene almeno un evento con
  `magnitude >= mag_threshold` entro 25 km. Tarato sul catalogo reale dei
  Campi Flegrei (950 eventi in 25 giorni, M 0.2-5.4): M>=3.5 con H=6h dà
  l'11.7% di ore positive. Sostituisce il proxy `max(delta_seconds) > 15.0`,
  degenere sui dati reali (banda 7.96-9.88 s senza segnale, 144 ore con
  target 0). Parametri ritarabili in `config.yaml` (sezione `catalog`)
- `scripts/download_cf_events.py`: downloader del catalogo con retry backoff
  (5/15/45s), 4xx permanenti senza retry, filtro geografico configurabile
- Feature esplicative dal catalogo: `eventi_catalogo_6h` e `magnitudo_max_6h`
  (solo finestre PASSATE, nessun data leakage)
- `run_pipeline.py`: flag passthrough `--download-channels/--download-workers/
  --download-stations-file/--download-block-days` e `--download-events`
  (catalogo per la finestra del download): il download non richiede più
  comandi separati dal notebook

### Fixed
- `compute_mseed_deltas.py`: il CSV di output crea le directory padre (run
  reale 2026-11-28: crash dopo 80s di elaborazione perché
  `runs/real_ingv/processed/` non esisteva)
- `run_pipeline.py`: con `--auto-ingest` su un database ancora inesistente
  l'ingest viene anticipata prima dell'analisi mobile (il training legge la
  vista ML dal DuckDB e falliva su runtime nuovi)
- Downloader FDSN: il client ObsPy cached il cui service discovery è fallito
  transitoriamente (rate-limit con worker paralleli) restava 'senza
  dataselect' per l'intera vita del thread, fallendo ogni task successivo
  (run reale 2026-11-27: 267/294 task failed). Ora il primo errore
  'does not have a dataselect service' invalida la cache e il retry rifà
  il discovery; se anche il client ricreato è senza dataselect, il
  fallimento è permanente e si passa al client successivo
- Test flaky del Transformer: aggiunto `torch.manual_seed` e allineato il
  range del check `best_threshold` alla griglia MCC [0.01, 0.95] (PR #41
  aveva esteso la griglia ma non l'assert del test)
- Downloader FDSN: il 204 "No data available" è ora trattato come esito
  permanente (`no_data`) senza retry né passaggio ai mirror — in precedenza
  ogni finestra vuota sprecava ~3-4 minuti di backoff inutili (run reale
  2026-11-27, 147 task HHZ)
- Downloader FDSN: l'errore "does not have a dataselect service" interrompe
  subito il client corrente senza retry (fallimento permanente del client)

### Changed
- `config.yaml`: rimossi i mirror IRIS/ORFEUS (URL senza servizio dataselect e
  senza dati della rete IV); il fallback manuale resta documentato nel config

## [0.2.0] - 2026-08-29

### Added
- Implemented complete mobile analysis pipeline with process_pipeline.py functionality
- Added command-line interface support to all mobile analysis scripts
- Added comprehensive environment variable documentation to README
- Added cryptography library to runtime dependencies in pyproject.toml

### Changed
- Refactored alert system to exclusively use standard environment variable prefixes (SMTP_*, EMAIL_*, WEBHOOK_*)
- Removed all ALERT_* prefix dependencies from mobile/alert_system.py _load_env_config() method
- Enhanced database configuration to support both DB_* and POSTGRES_* prefixes automatically
- Updated mobile analysis pipeline to properly chain all processing steps with correct file paths
- Standardized environment variable handling across all modules to align with .env.example and Docker configs

### Fixed
- Fixed empty process_pipeline.py file that was causing mobile analysis pipeline failures
- Fixed hardcoded file paths in associa_eventi.py and prepara_ml.py scripts
- Fixed environment variable mapping inconsistencies between code and deployment configurations
- Fixed module import issues and dependency resolution problems

---

## [0.1.1] - 2026-07-01

### Fixed
- Fixed `scripts/download_cf_waveforms.py` FDSN client discovery logic and URL normalization.
- Added support for `--clients` fallback list and ensured `--client`/config precedence is handled correctly.
- Defaulted `--block-days` to `1` to avoid large single requests rejected by INGV FDSN (`413`).
- Sanitized Windows filenames for wildcard channels such as `HN?` when writing MiniSEED output.
- Fixed syntax issues in `mobile/api/crud.py` and `scripts/analyze_trace.py` that prevented formatting with Black.
- Updated README and linting docs to exclude `venv` from `flake8` and document the correct FDSN download usage.

---

## [0.1.0] - 2026-05-29

### Added
- Added MIT license
- Added setup.py for package installation
- Added pyproject.toml (PEP 621 standard)
- Added GitHub Actions workflow for CI/CD
- Added tests/ directory with example test
- Added .pre-commit-config.yaml for automatic linting
- Updated requirements.txt with missing dependencies (shapely, contextily)
- Updated README.md with badges and Installation/Test sections

### Changed
- Improved project structure for professional standards

---

## [0.0.1] - 2026-05-29

### Added
- Initial version of the pipeline
- Scripts for geospatial seismic analysis (4 phases)
- Orchestration via Python and Bash
- Configuration via config.yaml
- Complete documentation in README.md