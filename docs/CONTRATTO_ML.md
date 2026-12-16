# Contratto ML — Fase D1

> **Perimetro:** questa fase definisce il contratto UNICO di dati e modelli ML.
> Non modifica training, inferenza, monitor live o retraining: l'adozione
> avviene in D2 (inferenza live) e D3 (retraining) con verifica di
> equivalenza o differenze documentate.

**Fonte dichiarativa in codice:** `src/ml_contract.py` (versione contratto `1.0.0-fase-d1`).
La corrispondenza tra questo documento e il contratto Python è imposta da
`tests/test_ml_contract.py`.

---

## 1. Contratto temporale (ereditato dalla Fase C, PR #57)

| Elemento | Regola |
|---|---|
| Istante di previsione | **inizio dell'ora `t`**: l'ora `t` è in corso e NON osservabile |
| Feature istantanee | `LAG(x) OVER (ORDER BY timestamp)`: valore dell'ora `t-1` (chiusa) |
| Finestre mobili | `ROWS BETWEEN N PRECEDING AND 1 PRECEDING` con `N ∈ {6, 12, 24, 48}`: mai `CURRENT ROW` |
| Target | `Target_Allarme`: esiste evento con `e.time > t AND e.time <= t + 6h` |
| Esclusione righe | `timestamp < max(arrival_iso) - INTERVAL '6' HOUR`: righe senza orizzonte completo NON etichettate |
| Timestamp | UTC, griglia oraria continua `date_trunc('hour', ...)`, ordinata in modo crescente |
| Valori mancanti | **Imputazione causale**: `ffill()` per-feature in ordine temporale, poi `fillna(0)`; validazione a due stadi: `pre` (NaN = warning, vanno imputati) e `post` (NaN residui = ERRORE, frame non idoneo al modello) |
| Timestamp (validazione) | tz-aware **UTC obbligatorio**: timestamp nativi o in altra timezone rifiutati; duplicati rifiutati |

**Regola anti-leakage (invariante):** nessun valore al giorno/ora `t` può dipendere
da dati a `t' > t`. Le colonne istantanee espongono `LAG 1h` con gli stessi nomi
della vista: la semantica è documentata qui e nel contratto Python.

## 2. Schema delle feature

Ordine canonico = **l'ordine della proiezione reale della vista** (ramo finale
della `UNION ALL` in `ingest_runs_to_db.py`): `train_risk_model.py` prende le
colonne della vista in quest'ordine, quindi è l'ordine di `feature_names` nei
bundle. Il test `test_schema_combacia_con_la_vista_sql_effettiva` lo impone in
**entrambe le direzioni: insieme E sequenza**. Raggruppamento logico:

- **Istantanee (LAG 1h):** `numero_eventi`, `energia_max`, `energia_media`, `energia_std`,
  `net_rms_log_ratio_med`, `net_peak_log_ratio_med`, `n_stations_energy`, `frac_stations_2x_rms`
- **Finestre 6/12/24/48h (strettamente passate):** `eventi_ultime_6h`,
  `energia_max_ultime_6h`, `energia_media_ultime_6h`, `eventi_ultime_12h`,
  `energia_max_ultime_12h`, `energia_media_ultime_12h`, `eventi_ultime_24h`,
  `energia_max_ultime_24h`, `energia_media_ultime_24h`, `eventi_ultime_48h`,
  `energia_max_ultime_48h`, `energia_media_ultime_48h`, `net_rms_log_ratio_6h`,
  `net_rms_log_ratio_max_24h`, `frac_stations_2x_6h`, `frac_stations_2x_max_24h`
- **Catalogo (finestra passata):** `eventi_catalogo_6h`, `magnitudo_max_6h`, `event_count_24h` (conteggio eventi M≥1.5 nel bbox in [t-24h, t], target continuo issue #81)
- **Completezza telemetria:** `is_data_complete` (1 se ≥95% delle stazioni attese ha trasmesso)
- **Calendario dell'ora `t`:** `ora_del_giorno`, `giorno_della_settimana`, `is_notte`, `is_weekend`
- **Riservata:** `bvalue_rolling_24h` — **sempre NULL nella vista, ESCLUSA dai modelli**:
  il contratto la separa esplicitamente (`MODEL_FEATURE_NAMES` = 31 feature ammesse,
  `RESERVED_FEATURE_NAMES` = riservate). Un bundle che la dichiara viene **rifiutato**
  da `validate_bundle()`; `apply_imputation()` e l'ordine canonico la ignorano;
  `validate_feature_frame()` la segnala come ERRORE se contiene valori non NULL

Colonne non-feature: `timestamp` (chiave temporale), `source` (provenienza),
`Target_Allarme` (target).

Il contratto Python contiene la lista ordinata completa con tipo
(`counter`/`statistic`/`flag`/`calendar`/`reserved`) e finestra; un bundle che
dichiara feature fuori contratto o riservate viene **rifiutato** dalla validazione.
La corrispondenza dello schema con la **proiezione reale** della vista SQL
(ramo finale della UNION in `ingest_runs_to_db.py`) è imposta dal test
`test_schema_combacia_con_la_vista_sql_effettiva`: intercetta sia colonne
mancanti sia aggiuntive, in entrambe le direzioni.

## 3. Contratto del bundle di inferenza

Chiavi **obbligatorie**: **`contract_version`** (versione del contratto ML con cui il
modello è stato addestrato: deve coincidere con `CONTRACT_VERSION`; un bundle legacy
senza versione NON è automaticamente conforme), `model_type` ∈ {`xgboost`,
`random_forest`, `transformer`}, `model`, `feature_names` (lista ordinata, ⊆
`MODEL_FEATURE_NAMES`, senza duplicati né riservate), `threshold` (float in [0, 1],
calibrata su validation con MCC).

Chiave **opzionali** (raccomandate): `scaler` (StandardScaler fit solo sul
sub-train 85%, PR #49 — deve esporre `.transform()`), `lookback` (int positivo o
None: finestre 3D del Transformer), `dataset_max_ts` (**data di validità
geotodica** del training set), `training_timestamp`, `optimal_threshold` (alias storico).

`validate_bundle()` in `src/ml_contract.py` è la validazione di riferimento:
D2 dovà usarla in inferenza, D3 in promozione dei modelli. Nessun modulo potrà
definire una seconda validazione parallela.

## 4. Preprocessing riproducibile

1. Selezione colonne nell'ordine del contratto (`feature_frame_in_contract_order`):
   **solo le 31 feature ammesse**.
2. Imputazione causale `ffill().fillna(0)` (`apply_imputation`): l'unica ammessa.
   **Precondizioni verificate** (mai riordino silenzioso): timestamp presente,
   tz-aware **UTC**, senza duplicati, in ordine strettamente crescente, su
   **griglia oraria continua** (ogni intervallo esattamente 1h) — l'`ffill`
   è causale SOLO su input ordinato e l'imputazione è definita solo sulla
   griglia del contratto: un input non conforme solleva `ValueError` in ogni
   caso, anche in chiamate isolate.
3. Scaling: **solo** lo `scaler` del bundle (mai un fit nuovo a serving).
4. Architetture: finestre 3D `[i-lookback+1 .. i]` per il Transformer
   (allineate a `create_temporal_sequences`); matrice tabellare per XGBoost/RF.

## 5. Adoption plan (nessuna interruzione operativa)

| Fase | Intervento | Condizione |
|---|---|---|
| D1 (questa) | Contratto + validazioni + test | puramente additivo |
| D2 | Monitor live legge SOLO bundle conformi al contratto; selezione modello deterministica (registry → fallback esplicito); report dello stato effettivo | nessun job perde continuità: prima di migrare ogni dipendenza si dimostra l'equivalenza (o si documentano le differenze) |
| D3 | Retraining separa definitivamente dataset dimostrativi da ufficiali; validazione temporale; promozione controlla `validate_bundle` + `dataset_max_ts` | come D2 |

**Vincolo trasversale**: nessun job daily/nightly e nessun report geotodico deve
perdere continuità durante la transizione (vedi `docs/ARTEFATTI_CONTRATTO.md` §5.1).
In particolare: rendere obbligatoria `contract_version` implica che i bundle già
presenti (privi di versione) NON sono conformi — D2 dovrà gestirli con un
**fallback esplicito e verificabile** (stato "non certificato", mai un'interruzione
del monitoraggio), e D3 li rigenererà col contratto in versione.
