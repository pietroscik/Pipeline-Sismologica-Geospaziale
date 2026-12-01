# Campi Flegrei — Interferometria Multi-Banda, Regimi Strutturali Causali e Tomografia Volumetrica 3D (2025–2026)

## 1. Sintesi Fisica e Architetturale
L'analisi del rumore sismico ambientale (`HHZ`, rete INGV: `CAAM`, `CAWE`, `CBAC`, `CBAG`, `CNIS`, `CPIS`) sull'intero arco continuo **2025-01-01 → 2026-11-26** (**695 giorni**, 601 classificati nei 4 regimi dopo warm-up e gap estivo 2025) dimostra che la caldera dei Campi Flegrei opera come un **sistema accoppiato a due livelli reologici**:

1. **Serbatoio idrotermale profondo (`0.5–2.0 Hz`, coda `8.0–20.0 s`, profondità `1.5–4.0 km`):** governa la preparazione sinottica delle crisi ($M \ge 3.5$) su scala di **5–14 giorni**. L'iniezione o pressurizzazione di fluidi riduce la velocità elastica profonda e disaccoppia la fase rispetto alla superficie.
2. **Copertura superficiale fratturata (`2.0–4.0 Hz`, coda `4.0–14.0 s`, profondità `0–1.0 km`):** risponde ai cicli termo-meteorici esterni e accumula danneggiamento strutturale permanente ($1 - CC_{\max}$) dopo gli sciami maggiori.
3. **Anisotropia azimutale (`spatial_iqr`):** la neutralità del contrasto radiale fisso (`core_rim_div`, $p = 0.984$) unita alla significatività della dispersione inter-tratta (`spatial_iqr`, $p = 0.0020$) conferma che la sovrappressione non deforma la caldera come un pistone simmetrico, ma migra lungo corridoi preferenziali tra l'asse Solfatara–Pisciarelli–Pozzuoli–Baia e il margine orientale di Bagnoli (`CBAG`).

---

## 2. Garanzie di Causalità (Zero Data Leakage)
* **Calendario giornaliero continuo (`freq='D'`):** tutte le serie vengono reindicizzate su calendario solare continuo prima del calcolo delle finestre mobili (`14g` per le correlazioni, `30g` per gli z-score), impedendo la compressione temporale attraverso i gap di acquisizione.
* **Soglie mediane espansive:** la classificazione nei 4 regimi al giorno $t$ confronta `spatial_conv_14d(t)` e `vert_conv_14d(t)` esclusivamente con le mediane espansive calcolate su $\tau \le t$.
* **Allineamento ML orario (`t - 1 giorno`):** l'integrazione nella vista `ml_features_ready_view` utilizza uno shift causale di 24 ore (`CAST(timestamp AS DATE) - INTERVAL 1 DAY`) per escludere qualsiasi look-ahead intra-giornaliero.

---

## 3. Risultati Empirici su 695 Giorni (`2025-01-01` → `2026-11-26`)

### 3.1 Superposed Epoch Analysis (`[-10d, -1d]` pre-$M \ge 3.5$, 21 sequenze declusterizzate)
| Indicatore | Background | Pre `[-10d, -1d]` | Pre `[-5d, -1d]` | Cliff's $\delta$ | $p$-value (MWU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Convergenza Verticale 14d (`r`)** | `0.2303` | `0.0169` | `0.0413` | `-0.2308` | `0.0001` |
| **Divergenza Verticale (`Δz 30d`)** | `-0.1505` | `+0.1758` | `+0.4099` | `+0.1976` | `0.0006` |
| **Spatial IQR tra tratte (`%`)** | `0.2287` | `0.2663` | `0.2800` | `+0.1766` | `0.0020` |
| **IQR Decorrelazione tratte** | `0.1023` | `0.1182` | `0.1243` | `+0.1223` | `0.0323` |

### 3.2 Stratificazione Prospettica del Rischio a 7 Giorni ($M \ge 3.5$)
| ID | Regime Strutturale | Giorni | Prob. Evento $M \ge 3.5$ (7d) | Baseline | Lift vs Base |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **4** | **Divergenza Doppia** (Crisi strutturale) | `182` | **29.3%** | `24.2%` | **1.21×** |
| **1** | **Convergenza Globale** (Forzante esterno) | `144` | **26.6%** | `24.2%` | **1.10×** |
| **3** | **Divergenza Verticale** (Pressurizz. profonda) | `93` | **26.3%** | `24.2%` | **1.09×** |
| **2** | **Divergenza Spaziale** (Localizzazione stress) | `182` | **16.4%** | `24.2%` | **0.68×** |

![Serie Temporali Regimi Strutturali](figures/divergence_regimes_timeseries.png)
![SEA e Focus Autunno 2026](figures/divergence_sea_and_zoom.png)

---

## 4. Tomografia Intra-Caldera e Inversione Volumetrica 3D (`0` → `-4.5 km`)
L'inversione volumetrica continua su 5 canali profondità-frequenza (coda precoce/intermedia/tardiva su `2.0–4.0 Hz` e `0.5–2.0 Hz`) al cutoff del **26 novembre 2026** evidenzia una struttura verticale a tre fasce lungo le sezioni ortogonali passanti per Solfatara–Pozzuoli:
* **Base crostale (`-3.5` → `-4.5 km`):** gradiente di drift positivo (`+3` / `+5 %/settimana`), indicativo di drenaggio post-sismico e recupero elastico avviato dopo la sequenza `M 5.5 – M 5.4`.
* **Sacca intermedia (`-2.2` → `-3.2 km`):** nucleo confinato di drift negativo (`-3` / `-5 %/settimana`) sotto l'asse Solfatara–Pisciarelli–Pozzuoli, corrispondente a una tasca di sovrappressione residua non ancora completamente scaricata.
* **Coperchio superficiale (`0` → `-1.5 km`):** edificio eterogeneo (`spatial_iqr = 0.6025%` al 26/11) con corridoi di danno residuo sui settori `CAWE` e `CBAG`.

![Tomografia 2D Evoluzione](figures/tomography_2d_drift_evolution.png)
![Tomografia Volumetrica 3D](figures/tomography_3d_volumetric_fence.png)

---

## 5. Validazione Out-of-Sample (`2026-11-27` → `2026-12-03` UTC)
* **Stato al cutoff (`2026-11-26`):** ingresso in `Regime 4 (Divergenza Doppia)` con `vert_conv_14d = -0.361`, `spatial_iqr = 0.6025%`, ma indice reologico negativo (`rheol_div_index = -1.239`, regime poroelastico reversibile).
* **Verifica intermedia (`2026-12-01 10:33 UTC`, `4.44 / 7.00` giorni):** **0 eventi $M \ge 2.0$** e **0 eventi $M \ge 3.5$** registrati dal catalogo FDSN INGV.
* **Chiusura definitiva finestra:** `2026-12-03T23:59:59 UTC`.

---

## 6. Dataset Derivati Inclusi nel Repository (`data/derived/`)
Per consentire repliche e sviluppi ulteriori senza il download dei tracciati grezzi (`102 GB`):
* `data/derived/subsurface_regimes_daily_20250101_20261126.csv`
* `data/derived/subsurface_dvv_daily_20250101_20261126.csv`
* `data/derived/subsurface_dvv_pairs_20250101_20261126.csv`
* `data/derived/dvv_decorrelation_daily_20250101_20261126.csv`
* `data/derived/sea_and_synoptic_risk_20250101_20261126.csv`
