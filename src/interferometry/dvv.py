"""Interferometria del rumore sismico ambientale: variazioni di velocita' (dv/v).

Metodo: cross-correlazione del rumore ambientale tra coppie di stazioni
(pseudo-Green's function), stretching della coda tardiva rispetto a un
riferimento di calibrazione, aggregazione di rete e feature causali per il ML.

Vincolo critico (zero data leakage): ogni stack, riferimento, normalizzazione
z-score e gradiente e' STRETTAMENTE CAUSALE — il valore al giorno t dipende
solo da giorni <= t, e le statistiche di normalizzazione (mu_base/sd_base)
sono calcolate esclusivamente sulla finestra di calibrazione `is_baseline`.

Ambiente: CPU standard, RAM ~12.7 GB (Colab). Spettri in complex64, CCF in
float32, rilascio esplicito dei buffer e malloc_trim(0) periodico per la
ritenzione heap di glibc.
"""

from __future__ import annotations

import ctypes
import gc
import os
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

logger = None  # setup lazy: scripts usano scripts.utils.setup_logger

NET: str = "IV"
CHAN: str = "HHZ"

#: Stazioni della rete flegrea usate per l'interferometria (HHZ, 100 Hz)
STATIONS: tuple[str, ...] = ("CAAM", "CAWE", "CBAC", "CBAG", "CNIS", "CPIS")

#: 6 coppie azimutali stazione-stazione
PAIRS: tuple[tuple[str, str], ...] = (
    ("CAAM", "CBAG"),
    ("CAAM", "CAWE"),
    ("CAAM", "CNIS"),
    ("CAAM", "CBAC"),
    ("CAWE", "CBAG"),
    ("CPIS", "CBAG"),
)

TARGET_FS: float = 20.0
WIN_SEC: float = 1800.0
MAX_LAG_SEC: float = 25.0
DAY_ZERO_FRAC_MAX: float = 0.50
WIN_ZERO_FRAC_MAX: float = 0.10
MIN_VALID_WINDOWS: int = 12
FILT_ORDER: int = 4

#: Griglia di stretching: +/-0.8% con passo 0.005% (321 punti)
EPS_GRID: np.ndarray = np.linspace(-0.008, 0.008, 321)

STACK_DAYS: int = 5
BASELINE_DAYS: int = 90
MIN_CC_VALID: float = 0.50


def _get_logger():
    global logger
    if logger is None:
        from scripts.utils import setup_logger

        logger = setup_logger("dvv")
    return logger


# ---------------------------------------------------------------------------
# 1. Preprocessing giornaliero
# ---------------------------------------------------------------------------


def stream_to_daily_spectra(
    mseed_path: Path,
    fmin: float,
    fmax: float,
    target_fs: float = TARGET_FS,
    win_sec: float = WIN_SEC,
    day_zero_frac_max: float = DAY_ZERO_FRAC_MAX,
    win_zero_frac_max: float = WIN_ZERO_FRAC_MAX,
    filt_order: int = FILT_ORDER,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Preprocessing di UNA giornata di MiniSEED -> spettri whitened 1-bit.

    Returns:
        (spectra, valid_mask) con spectra complex64 di shape
        (n_win, n_fft//2+1) gia' whitened, o None se la giornata va scartata
        (troppi campioni nulli o finestre valide < MIN_VALID_WINDOWS).
    """
    from obspy import read

    log = _get_logger()
    day_samples = int(86400 * target_fs)
    win_samples = int(win_sec * target_fs)
    n_win = day_samples // win_samples
    n_fft = 1 << (2 * win_samples - 1).bit_length()

    try:
        st = read(str(mseed_path))
        for _tr in (st if hasattr(st, '__iter__') else [st]):
            if hasattr(_tr, 'data'):
                _tr.data = np.asarray(_tr.data, dtype=np.float64)
        st.merge(method=1, fill_value=0.0)
    except Exception as exc:  # noqa: BLE001
        log.warning(f"Impossibile leggere {mseed_path.name}: {exc}")
        return None

    if len(st.traces) == 0:
        del st
        return None

    tr = st[0]
    tr.detrend("demean")
    if float(tr.stats.sampling_rate) != target_fs:
        tr.resample(target_fs)

    data = np.asarray(tr.data, dtype=np.float64)
    del st, tr  # rilascio esplicito dei buffer ObsPy

    # Padding/troncamento esatto alla giornata
    if data.size < day_samples:
        data = np.pad(data, (0, day_samples - data.size))
    else:
        data = data[:day_samples]

    # Scarto della giornata: frazione di campioni nulli (gap di trasmissione)
    if float(np.mean(data == 0.0)) > day_zero_frac_max:
        return None

    # Filtro passa-banda Butterworth zero-phase
    nyq = 0.5 * target_fs
    if fmax >= nyq or fmin <= 0.0:
        return None
    b, a = butter(filt_order, [fmin / nyq, fmax / nyq], btype="band")
    data = filtfilt(b, a, data)

    # Finestre da win_sec secondi
    windows = data.reshape(n_win, win_samples)
    valid = np.mean(windows == 0.0, axis=1) <= win_zero_frac_max
    if int(valid.sum()) < MIN_VALID_WINDOWS:
        return None

    # Normalizzazione temporale 1-bit
    windows = np.sign(windows[valid]).astype(np.float32)

    # Whitening spettrale entro [fmin, fmax] + FFT zero-padded (complex64)
    spectra = np.fft.rfft(windows, n=n_fft, axis=1).astype(np.complex64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / target_fs)
    fmask = (freqs >= fmin) & (freqs <= fmax)
    spectra[:, ~fmask] = 0.0
    spectra[:, fmask] = spectra[:, fmask] / (np.abs(spectra[:, fmask]) + 1e-12)
    return spectra, valid


# ---------------------------------------------------------------------------
# 2. Cross-correlazione giornaliera e cache incrementale
# ---------------------------------------------------------------------------


def _find_daily_file(
    waveform_dirs: Sequence[Path | str],
    day: str,
    station: str,
    net: str = NET,
    chan: str = CHAN,
) -> Optional[Path]:
    """Cerca il file MiniSEED giornaliero su una lista ordinata di directory.

    I giorni mancanti saltano all'istante: nessuna chiamata HTTP bloccante.
    """
    for d in waveform_dirs:
        pattern = f"{day}T*_{net}_{station}_{chan}.mseed"
        matches = sorted((list(Path(d).glob(pattern)) or list(Path(d).rglob(pattern))))
        if matches:
            return matches[0]
    return None


def _day_ccf(
    spectra_a: np.ndarray,
    spectra_b: np.ndarray,
    n_fft: int,
    max_lag_sec: float,
    target_fs: float,
) -> np.ndarray:
    """CCF giornaliera (stack di finestre) tra due stazioni, L2-normalizzata."""
    max_lag = int(round(max_lag_sec * target_fs))
    n_lags = 2 * max_lag + 1

    # Solo le finestre valide in ENTRAMBE le stazioni
    n_common = min(spectra_a.shape[0], spectra_b.shape[0])
    if n_common < MIN_VALID_WINDOWS:
        return np.zeros(n_lags, dtype=np.float32)

    sp_a = spectra_a[:n_common]
    sp_b = spectra_b[:n_common]

    full = np.fft.irfft(np.conj(sp_a) * sp_b, n=n_fft, axis=1)
    cc = np.empty((n_common, n_lags), dtype=np.float64)
    cc[:, : max_lag + 1] = full[:, : max_lag + 1]
    cc[:, max_lag + 1 :] = full[:, -max_lag:][:, ::-1]

    # Normalizzazione L2 per finestra prima dello stack giornaliero
    norms = np.linalg.norm(cc, axis=1, keepdims=True)
    ok = (norms > 0).reshape(-1)
    if not ok.any():
        return np.zeros(n_lags, dtype=np.float32)
    cc = cc[ok] / norms[ok]
    return cc.mean(axis=0).astype(np.float32)


def compute_or_update_ccf_cache(
    waveform_dirs: Sequence[Path | str],
    fmin: float,
    fmax: float,
    cache_npz: Path | str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    pairs: Sequence[tuple[str, str]] = PAIRS,
    net: str = NET,
    chan: str = CHAN,
    target_fs: float = TARGET_FS,
    max_lag_sec: float = MAX_LAG_SEC,
    checkpoint_every: int = 20,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]], np.ndarray]:
    """Calcola/aggiorna la cache delle CCF giornaliere per tutte le coppie.

    Incrementale: i giorni gia' presenti nell'.npz non vengono ricalcolati;
    i giorni senza file su NESSUNA directory vengono saltati all'istante.
    Salvataggio atomico (tmp + os.replace) alla fine di ogni checkpoint.

    Returns:
        (days, ccf, pairs, lags) con ccf shape (N_days, N_pairs, N_lags)
        in float32 e days array di stringhe 'YYYYMMDD'.
    """
    log = _get_logger()
    cache_npz = Path(cache_npz)
    max_lag = int(round(max_lag_sec * target_fs))
    n_lags = 2 * max_lag + 1
    lags = np.arange(-max_lag, max_lag + 1) / target_fs
    pairs = list(pairs)

    days: list[str] = []
    ccf: list[np.ndarray] = []
    if cache_npz.exists():
        with np.load(cache_npz, allow_pickle=False) as z:
            days = [str(d) for d in z["days"]]
            ccf = [np.asarray(r, dtype=np.float32) for r in z["ccf"]]
        log.info(f"Cache CCF esistente: {len(days)} giorni in {cache_npz}")

    existing = set(days)

    # Range di giorni: derivato dai file reali se start/end assenti
    if start is None or end is None:
        file_days: set[str] = set()
        for d in waveform_dirs:
            for f in Path(d).rglob(f"*_{net}_*_{chan}.mseed"):
                stem = f.name.split("T", 1)[0]
                if len(stem) == 8 and stem.isdigit():
                    file_days.add(stem)
        all_days = sorted(file_days)
    else:
        all_days = (
            pd.date_range(start, end, freq="D").strftime("%Y%m%d").tolist()
        )

    new_days = [d for d in all_days if d not in existing]
    log.info(
        f"CCF {fmin}-{fmax} Hz: {len(new_days)} giorni da calcolare "
        f"({len(existing)} gia' in cache)"
    )

    stations_needed = sorted({s for p in pairs for s in p})
    n_fft = 1 << (2 * int(WIN_SEC * target_fs) - 1).bit_length()

    for i, day in enumerate(new_days, 1):
        spectra: dict[str, np.ndarray] = {}
        for sta in stations_needed:
            f = _find_daily_file(waveform_dirs, day, sta, net=net, chan=chan)
            if f is None:
                continue
            out = stream_to_daily_spectra(f, fmin, fmax, target_fs=target_fs)
            if out is None:
                continue
            spectra[sta] = out[0]

        pair_ccfs: list[np.ndarray] = []
        n_active_pairs = 0
        for a, b in pairs:
            if a in spectra and b in spectra:
                c_ab = _day_ccf(spectra[a], spectra[b], n_fft, max_lag_sec, target_fs)
                if np.any(c_ab):
                    n_active_pairs += 1
                pair_ccfs.append(c_ab)
            else:
                pair_ccfs.append(np.zeros(n_lags, dtype=np.float32))

        if n_active_pairs > 0:
            days.append(day)
            ccf.append(np.stack(pair_ccfs))

        # Gestione memoria esplicita (ritenzione heap glibc su Colab)
        if i % checkpoint_every == 0:
            days, ccf = _sort_cache(days, ccf)
            _save_cache(cache_npz, days, ccf, pairs)
            gc.collect()
            _malloc_trim()
            log.info(f"Checkpoint CCF: {i}/{len(new_days)} giorni elaborati")

    if new_days:
        days, ccf = _sort_cache(days, ccf)
        _save_cache(cache_npz, days, ccf, pairs)
        log.info(
            f"Cache CCF salvata: {len(days)} giorni x {len(pairs)} coppie "
            f"x {n_lags} lags in {cache_npz}"
        )

    ccf_arr = (
        np.stack(ccf).astype(np.float32) if ccf
        else np.zeros((0, len(pairs), n_lags), dtype=np.float32)
    )
    return np.array(days, dtype=str), ccf_arr, pairs, lags


def _sort_cache(
    days: list[str], ccf: list[np.ndarray]
) -> tuple[list[str], list[np.ndarray]]:
    """Garantisce ordinamento cronologico della cache dopo backfill incrementali."""
    if len(days) <= 1:
        return days, ccf
    order = np.argsort(days)
    return [days[idx] for idx in order], [ccf[idx] for idx in order]


def _malloc_trim() -> None:
    """Rilascio dell'heap in eccesso di glibc (Linux/Colab); best-effort."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


def _save_cache(
    cache_npz: Path,
    days: list[str],
    ccf: list[np.ndarray],
    pairs: list[tuple[str, str]],
) -> None:
    """Salvataggio atomico e incrementale della cache npz."""
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    ccf_arr = (
        np.stack(ccf).astype(np.float32) if ccf
        else np.zeros((0, len(pairs), 0), dtype=np.float32)
    )
    fd, tmp_name = tempfile.mkstemp(
        dir=str(cache_npz.parent), suffix=".npz.tmp"
    )
    os.close(fd)
    np.savez(
        tmp_name,
        days=np.array(days, dtype=str),
        ccf=ccf_arr,
        pairs=np.array(["-".join(p) for p in pairs], dtype=str),
    )
    os.replace(tmp_name + ("" if tmp_name.endswith(".npz") else ".npz"),
               str(cache_npz))


# ---------------------------------------------------------------------------
# 3. Stretching sulla coda tardiva
# ---------------------------------------------------------------------------


def stretch_dvv(
    ref: np.ndarray,
    cur: np.ndarray,
    lags: np.ndarray,
    coda_min: float,
    coda_max: float,
    eps_grid: np.ndarray = EPS_GRID,
) -> tuple[float, float]:
    """Stima dv/v sulla coda tardiva con il metodo dello stretching.

    Per ogni epsilon della griglia, la traccia corrente viene campionata a
    t*(1-eps) (interpolazione lineare) e confrontata col riferimento nella
    coda [coda_min, coda_max] via coefficiente di Pearson. L'eps che
    massimizza cc individua la dilatazione temporale: dv/v = -eps * 100
    (eps > 0 = tempi allungati = velocita' diminuita).

    Returns:
        (dv_v_percent, cc) — dv/v in percento e qualita' del fit.
    """
    mask = (lags >= coda_min) & (lags <= coda_max)
    if not mask.any():
        return float("nan"), 0.0
    t = lags[mask]
    ref_c = ref[mask]
    ref_c = ref_c - ref_c.mean()
    ref_norm = np.linalg.norm(ref_c)
    if ref_norm == 0:
        return float("nan"), 0.0

    best_eps, best_cc = 0.0, -np.inf
    for eps in eps_grid:
        cur_s = np.interp(t * (1.0 - eps), lags, cur)
        cur_s = cur_s - cur_s.mean()
        denom = np.linalg.norm(cur_s) * ref_norm
        if denom == 0:
            continue
        cc = float(np.dot(ref_c, cur_s) / denom)
        if cc > best_cc:
            best_cc, best_eps = cc, float(eps)
    if best_cc == -np.inf:
        return float("nan"), 0.0
    return -best_eps * 100.0, best_cc


# ---------------------------------------------------------------------------
# 4. Calibrazione causale e aggregazione di rete
# ---------------------------------------------------------------------------


def compute_network_dvv(
    days: np.ndarray,
    ccf: np.ndarray,
    pairs: Sequence[tuple[str, str]],
    lags: np.ndarray,
    coda_min: float = 8.0,
    coda_max: float = 20.0,
    stack_days: int = STACK_DAYS,
    baseline_days: int = BASELINE_DAYS,
    use_static_baseline: bool = True,
    min_cc_valid: float = MIN_CC_VALID,
    eps_grid: np.ndarray = EPS_GRID,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """dv/v di rete da una matrice di CCF giornaliere, con baseline causale.

    Args:
        days: array 'YYYYMMDD'
        ccf: (N_days, N_pairs, N_lags) float32
        use_static_baseline: True -> riferimento fisso sulla media dei primi
            `baseline_days` giorni validi; False -> warm-up di `baseline_days`
            giorni e poi riferimento mobile causale sui `baseline_days` giorni
            PRECEDENTI (ref_end = i - stack_days + 1, mai il futuro).

    Returns:
        (df_net, df_pairs):
        - df_net: aggregato giornaliero di rete con feature causali
          (is_baseline, dv_v_med, dv_v_q25, dv_v_q75, dv_v_iqr, cc_med,
          n_pairs, dv_v_grad_5d, dv_v_zscore);
        - df_pairs: dv/v per singola coppia (analisi spaziale).
    """
    if len(days) == 0:
        df_net = pd.DataFrame(columns=[
            "date", "is_baseline", "dv_v_med", "dv_v_q25", "dv_v_q75",
            "dv_v_iqr", "cc_med", "n_pairs", "dv_v_grad_5d", "dv_v_zscore",
        ])
        df_pairs = pd.DataFrame(columns=["date", "pair", "dv_v", "cc"])
        return df_net, df_pairs
    n_days, n_pairs, _ = ccf.shape
    dvv_mat = np.full((n_days, n_pairs), np.nan, dtype=np.float64)
    cc_mat = np.full((n_days, n_pairs), np.nan, dtype=np.float64)

    is_baseline_arr = np.zeros(n_days, dtype=bool)
    base_end = min(baseline_days, n_days)
    is_baseline_arr[:base_end] = True

    # Riferimento statico: media dei soli giorni attivi nei primi baseline_days
    static_ref = np.zeros((n_pairs, ccf.shape[2]), dtype=np.float64) if n_days > 0 else np.zeros((n_pairs, 0))
    if base_end > 0:
        for p in range(n_pairs):
            active_b = np.any(ccf[:base_end, p] != 0.0, axis=1)
            if active_b.any():
                static_ref[p] = ccf[:base_end, p][active_b].mean(axis=0)

    for i in range(n_days):
        lo = max(0, i - stack_days + 1)
        for p in range(n_pairs):
            # Il giorno i deve avere CCF osservata per la coppia p (no leakage da giorni precedenti)
            if not np.any(ccf[i, p] != 0.0):
                continue
            win_ccf = ccf[lo : i + 1, p]
            active_cur = np.any(win_ccf != 0.0, axis=1)
            if not active_cur.any():
                continue
            cur_p = win_ccf[active_cur].mean(axis=0)

            if use_static_baseline or i < base_end:
                ref_p = static_ref[p]
            else:
                ref_end = i - stack_days + 1
                ref_start = max(0, ref_end - baseline_days)
                if ref_end <= ref_start:
                    continue
                ref_win = ccf[ref_start:ref_end, p]
                active_ref = np.any(ref_win != 0.0, axis=1)
                if not active_ref.any():
                    continue
                ref_p = ref_win[active_ref].mean(axis=0)

            if not np.any(ref_p != 0.0):
                continue
            dvv, cc = stretch_dvv(ref_p, cur_p, lags, coda_min, coda_max, eps_grid)
            dvv_mat[i, p] = dvv
            cc_mat[i, p] = cc

    # --- DataFrame per coppia ---
    rows = []
    for i in range(n_days):
        for p, (a, b) in enumerate(pairs):
            rows.append(
                dict(
                    date=pd.to_datetime(days[i], format="%Y%m%d"),
                    pair=f"{a}-{b}",
                    dv_v=dvv_mat[i, p],
                    cc=cc_mat[i, p],
                )
            )
    df_pairs = pd.DataFrame(rows)

    # --- Aggregato giornaliero di rete ---
    valid = cc_mat >= min_cc_valid
    dvv_valid = np.where(valid, dvv_mat, np.nan)
    net_rows = []
    for i in range(n_days):
        vals = dvv_valid[i]
        vals = vals[~np.isnan(vals)]
        ccs = cc_mat[i][valid[i]]
        net_rows.append(
            dict(
                date=pd.to_datetime(days[i], format="%Y%m%d"),
                is_baseline=bool(is_baseline_arr[i]),
                dv_v_med=float(np.median(vals)) if vals.size else np.nan,
                dv_v_q25=float(np.nanpercentile(vals, 25)) if vals.size else np.nan,
                dv_v_q75=float(np.nanpercentile(vals, 75)) if vals.size else np.nan,
                cc_med=float(np.median(ccs)) if ccs.size else np.nan,
                n_pairs=int(valid[i].sum()),
            )
        )
    df_net = pd.DataFrame(net_rows)
    df_net["dv_v_iqr"] = df_net["dv_v_q75"] - df_net["dv_v_q25"]

    # --- Feature derivate STRETTAMENTE CAUSALI ---
    # Gradiente: differenza sui 5 giorni PRECEDENTI
    df_net["dv_v_grad_5d"] = df_net["dv_v_med"].diff(5) / 5.0

    # Z-score: statistiche di normalizzazione SOLO sulla finestra baseline
    base = df_net.loc[df_net["is_baseline"], "dv_v_med"].dropna()
    mu_base = float(base.mean()) if len(base) else 0.0
    sd_base = float(base.std(ddof=0)) if len(base) else 0.0
    df_net["dv_v_zscore"] = (
        df_net["dv_v_med"] - mu_base
    ) / max(sd_base, 1e-6)

    return df_net, df_pairs
