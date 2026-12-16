import json
import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import duckdb
import numpy as np
import pandas as pd

# Aggiungiamo la root del progetto e la cartella mobile al path per risolvere le dipendenze

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(PROJECT_ROOT / "mobile"))

from mobile.alert_system import AlertSystem, get_alert_system
from mobile.data_validator import (DataValidationError, validate_csv_file,
                            validate_data)
from scripts.utils import setup_logger

# Configura logging

try:
    logger = setup_logger(__name__)

except Exception:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger = logging.getLogger(__name__)

logger.setLevel(logging.INFO)


# Costanti

DEFAULT_MODEL_TYPE = "xgboost"

DEFAULT_MIN_STATIONS = 18

DEFAULT_ALERT_THRESHOLD = 0.7
DUCKDB_PATH = PROJECT_ROOT / "data" / "db" / "seismic_output.duckdb"


def calculate_rolling_b_value(series: pd.Series, window_size: int) -> pd.Series:
    """
    Calcola il b-value su una finestra mobile (rolling).

    Args:
        series: Serie Pandas di "magnitudo" (proxy, es. numero di stazioni).
        window_size: Dimensione della finestra per il calcolo (es. 24 per 24 ore).

    Returns:
        Serie Pandas con il b-value calcolato per ogni punto.
    """
    b_values = []
    # Usiamo il metodo di Aki-Utsu: b = log10(e) / (mean_mag - min_mag_completeness)
    # Semplifichiamo assumendo che la magnitudo minima di completezza sia vicina alla minima osservata.
    min_mag_completeness = series[series > 0].min() if not series[series > 0].empty else 0.1

    rolling_windows = series.rolling(window=window_size, min_periods=1)

    for window in rolling_windows:
        if window.mean() > min_mag_completeness:
            # Evita divisione per zero
            denominator = window.mean() - min_mag_completeness
            if denominator > 0:
                b_value = np.log10(np.e) / denominator
                b_values.append(b_value)
            else:
                b_values.append(np.nan)
        else:
            b_values.append(np.nan)

    return pd.Series(b_values, index=series.index).ffill().fillna(0)

def load_data_from_db() -> pd.DataFrame:
    """
    Carica il dataset per il training esclusivamente dal database DuckDB.
    Utilizza la vista 'ml_features_ready_view' come unica fonte di verità.
    """
    logger.info(f"📖 Caricamento dataset dal database DuckDB: {DUCKDB_PATH}")
    if not DUCKDB_PATH.exists():
        raise FileNotFoundError(
            f"File database DuckDB non trovato: {DUCKDB_PATH}. "
            "Assicurarsi di aver eseguito la pipeline di ingestione dati."
        )

    try:
        con = duckdb.connect(database=str(DUCKDB_PATH), read_only=True)
        logger.info("   - Esecuzione query sulla vista 'ml_features_ready_view'...")
        df = con.execute("SELECT * FROM ml_features_ready_view").fetch_df()
        con.close()

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")

    except Exception as e:
        logger.error(f"❌ Errore durante la lettura dal database DuckDB: {e}")
        raise

    # Convert datetime index

    if "Tempo" in df.columns:

        df["Tempo"] = pd.to_datetime(df["Tempo"])

        df.set_index("Tempo", inplace=True)

    elif df.index.name is None or df.index.name == "Unnamed: 0":

        # Try to find datetime column

        datetime_cols = [
            col for col in df.columns if "time" in col.lower() or "tempo" in col.lower()
        ]

        if datetime_cols:

            df[datetime_cols[0]] = pd.to_datetime(df[datetime_cols[0]])

            df.set_index(datetime_cols[0], inplace=True)

        else:

            logger.warning("Nessuna colonna temporale trovata, uso indice numerico")

    # Sort by index

    df.sort_index(inplace=True)

    # Check for empty DataFrame

    if len(df) == 0:

        raise DataValidationError(
            "Dataset e' vuoto", errors=["Dataset contains no rows"]
        )

    # Check for valid target values

    if "Target_Allarme" not in df.columns:

        raise DataValidationError(
            "Colonna Target_Allarme non trovata", errors=["Target column missing"]
        )

    # Check class balance

    target_counts = df["Target_Allarme"].value_counts()

    logger.info(f"✅ Caricati {len(df)} record con {len(df.columns)} feature")

    logger.info(f"   Distribuzione target: {dict(target_counts)}")

    # Warn if dataset is too small

    if len(df) < 100:

        logger.warning(
            f"Dataset molto piccolo ({len(df)} record), risultati potrebbero non essere affidabili"
        )

    return df


def split_data_temporal(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """

    Suddivisione temporale dei dati (non casuale per mantenere l'ordine temporale).

    Args:

        df: DataFrame con indice temporale

        test_size: Percentuale di dati per il test (0-1)

        random_state: Seed per riproducibilità (non usato in split temporale)

    Returns:

        train, test: DataFrame di training e test

    Raises:

        DataValidationError: Se il dataset e' troppo piccolo

    """

    if len(df) == 0:

        raise DataValidationError(
            "Dataset vuoto, impossibile suddividere", errors=["Empty dataset"]
        )

    # Check test_size is valid

    if not 0 < test_size < 1:

        raise ValueError(
            f"test_size deve essere compreso tra 0 e 1, ricevuto: {test_size}"
        )

    # Calcola il punto di split

    split_idx = int(len(df) * (1 - test_size))

    if split_idx == 0:

        raise DataValidationError(
            "Dataset troppo piccolo per suddivisione",
            errors=[
                f"Dataset has only {len(df)} rows, need at least {int(1/test_size)}"
            ],
        )

    # Controllo bilanciamento classi per serie temporali fortemente sbilanciate

    target_col = "Target_Allarme"

    if target_col in df.columns:

        if df[target_col].iloc[:split_idx].nunique() < 2:

            logger.warning(
                "⚠️ Suddivisione temporale sbilanciata: il train set avrebbe una sola classe."
            )

            minority_class = df[target_col].value_counts().idxmin()

            minority_positions = np.where(df[target_col].values == minority_class)[0]

            if len(minority_positions) > 1:

                # Sposta lo split a metà delle occorrenze della classe di minoranza

                split_idx = minority_positions[len(minority_positions) // 2]

                logger.info(
                    f"🔄 Aggiustamento automatico dello split per includere anomalie nel training (nuovo test_size: {1 - split_idx/len(df):.2f})"
                )

    train = df.iloc[:split_idx].copy()

    test = df.iloc[split_idx:].copy()

    # Validate splits

    if len(train) == 0:

        raise DataValidationError("Train set vuoto dopo split")

    if len(test) == 0:

        raise DataValidationError("Test set vuoto dopo split")

    logger.info(f"📚 Train: {len(train)} record, Test: {len(test)} record")

    return train, test


def prepare_features(
    df: pd.DataFrame, target_column: str = "Target_Allarme", drop_columns: list = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """

    Prepara feature matrix (X) e target vector (y).

    Args:

        df: DataFrame con feature e target

        target_column: Nome della colonna target

        drop_columns: Colonne da escludere (es. timestamp, ID)

    Returns:

        X, y: Feature matrix e target vector

    Raises:

        DataValidationError: Se ci sono problemi con i dati

    """

    if drop_columns is None:

        drop_columns = []

    # Check target column exists

    if target_column not in df.columns:

        raise DataValidationError(
            f"Colonna target '{target_column}' non trovata",
            errors=[f"Target column '{target_column}' not found in DataFrame"],
        )

    # Aggiungi colonne da escludere

    exclude = drop_columns + [target_column]

    # Seleziona feature

    feature_columns = [col for col in df.columns if col not in exclude]

    if len(feature_columns) == 0:

        raise DataValidationError(
            "Nessuna feature disponibile dopo esclusione colonne",
            errors=["No features available after excluding target and drop columns"],
        )

    X = df[feature_columns].copy()

    y = df[target_column].copy()

    # Check for NaN in target

    if y.isna().any():

        nan_count = y.isna().sum()

        logger.warning(f"{nan_count} valori NaN nella colonna target, saranno rimossi")

        # Remove rows with NaN in target

        valid_idx = y.notna()

        X = X[valid_idx]

        y = y[valid_idx]

    # Check for NaN in features

    nan_features = X.isna().any()

    if nan_features.any():

        nan_cols = nan_features[nan_features].index.tolist()

        logger.warning(f"Colonne con NaN: {nan_cols}")

    logger.info(f"⚙️  Feature selezionate: {len(feature_columns)}")

    logger.debug(f"Feature: {feature_columns}")

    return X, y




def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    early_stopping_rounds: int = 10,
    eval_metric: str = "aucpr",
    class_weight: str = "balanced",
    random_state: int = 42,
) -> Tuple[Any, Dict]:
    """

    Addestra un modello XGBoost.

    Args:

        X_train: Feature matrix di training

        y_train: Target vector di training

        X_test: Feature matrix di test (opzionale, per early stopping)

        y_test: Target vector di test (opzionale, per early stopping)

        early_stopping_rounds: Numero di round senza miglioramento prima di fermarsi

        eval_metric: Metrica di valutazione

        class_weight: Pesi per classi sbilanciate

        random_state: Seed per riproducibilità

    Returns:

        model: Modello addestrato

        results: Dizionario con metriche e parametri

    Raises:

        ImportError: Se XGBoost non e' installato

        DataValidationError: Se ci sono problemi con i dati

    """

    try:

        import xgboost as xgb

    except ImportError:

        logger.error("XGBoost non installato. Installa con: pip install xgboost")

        raise ImportError("XGBoost library not installed")

    logger.info("🌲 Addestramento modello XGBoost...")

    # Check for empty data

    if len(X_train) == 0 or len(y_train) == 0:

        raise DataValidationError("Dati di training vuoti")

    # Check for single class

    if len(y_train.unique()) < 2:

        raise DataValidationError(
            "Solo una classe nel target",
            errors=[f"Target has only one class: {y_train.unique()}"],
        )

    # Converte in DMatrix (formato ottimizzato per XGBoost)

    dtrain = xgb.DMatrix(X_train, label=y_train)

    # Parametri del modello

    params = {
        "objective": "binary:logistic",
        "eval_metric": eval_metric,
        "scale_pos_weight": (
            len(y_train[y_train == 0]) / len(y_train[y_train == 1])
            if len(y_train[y_train == 1]) > 0
            else 1
        ),
        "seed": random_state,
        "verbosity": 0,
    }

    # Early stopping se dati di test forniti

    evals = []

    if X_test is not None and y_test is not None:

        if len(X_test) == 0 or len(y_test) == 0:

            logger.warning("Test set vuoto, early stopping disabilitato")

        else:

            dtest = xgb.DMatrix(X_test, label=y_test)

            evals = [(dtrain, "train"), (dtest, "eval")]

    else:

        evals = [(dtrain, "train")]

    # Addestramento

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        early_stopping_rounds=early_stopping_rounds,
        evals=evals,
        verbose_eval=50,
    )

    # Calcola metriche su training

    train_pred = model.predict(dtrain)

    train_results = calculate_metrics(y_train, train_pred)

    # Calcola metriche su test (se disponibile)

    test_results = {}

    if X_test is not None and y_test is not None:

        if len(X_test) > 0 and len(y_test) > 0:

            dtest = xgb.DMatrix(X_test, label=y_test)

            test_pred = model.predict(dtest)

            test_results = calculate_metrics(y_test, test_pred, prefix="test_")

    results = {
        "model_type": "xgboost",
        "params": params,
        "best_iteration": (
            model.best_iteration
            if model.best_iteration is not None
            else getattr(model, "num_boosted_rounds", lambda: None)()
        ),
        **train_results,
        **test_results,
    }

    # best_iteration è None quando l'early stopping non è mai scattato o la
    # metrica di eval non è mai migliorata (visto nel run reale come
    # 'iterazioni: 0'); in quel caso riportiamo i round effettivi eseguiti
    num_rounds = getattr(model, "num_boosted_rounds", lambda: None)()
    best_iter = model.best_iteration
    logger.info(
        f"✅ Modello XGBoost addestrato (round eseguiti: {num_rounds}, "
        f"best iteration: {best_iter if best_iter is not None else num_rounds})"
    )

    return model, results


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    n_estimators: int = 200,
    max_depth: int = 10,
    class_weight: str = "balanced",
    random_state: int = 42,
) -> Tuple[Any, Dict]:
    """

    Addestra un modello Random Forest.

    Args:

        X_train: Feature matrix di training

        y_train: Target vector di training

        X_test: Feature matrix di test (opzionale)

        y_test: Target vector di test (opzionale)

        n_estimators: Numero di alberi

        max_depth: Profondità massima degli alberi

        class_weight: Pesi per classi sbilanciate

        random_state: Seed per riproducibilità

    Returns:

        model: Modello addestrato

        results: Dizionario con metriche e parametri

    Raises:

        ImportError: Se scikit-learn non e' installato

        DataValidationError: Se ci sono problemi con i dati

    """

    try:

        from sklearn.ensemble import RandomForestClassifier

    except ImportError:

        logger.error(
            "scikit-learn non installato. Installa con: pip install scikit-learn"
        )

        raise ImportError("scikit-learn library not installed")

    logger.info("🌳 Addestramento modello Random Forest...")

    # Check for empty data

    if len(X_train) == 0 or len(y_train) == 0:

        raise DataValidationError("Dati di training vuoti")

    # Check for single class

    if len(y_train.unique()) < 2:

        raise DataValidationError(
            "Solo una classe nel target",
            errors=[f"Target has only one class: {y_train.unique()}"],
        )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )

    model.fit(X_train, y_train)

    # Calcola metriche su training

    train_pred = model.predict_proba(X_train)[:, 1]

    train_results = calculate_metrics(y_train, train_pred)

    # Calcola metriche su test (se disponibile)

    test_results = {}

    if X_test is not None and y_test is not None:

        if len(X_test) > 0 and len(y_test) > 0:

            test_pred = model.predict_proba(X_test)[:, 1]

            test_results = calculate_metrics(y_test, test_pred, prefix="test_")

    # Calcola feature importance

    feature_importance = dict(zip(X_train.columns, model.feature_importances_))

    results = {
        "model_type": "random_forest",
        "params": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "class_weight": class_weight,
        },
        "feature_importance": feature_importance,
        **train_results,
        **test_results,
    }

    logger.info(f"✅ Modello Random Forest addestrato ({n_estimators} alberi)")

    return model, results


def train_gnn_spatiotemporal(
    df_features: pd.DataFrame,
    stations_csv: Path,
    target_column: str = "Target_Allarme",
    epochs: int = 100,
    learning_rate: float = 0.01,
) -> Tuple[Any, Dict]:
    """

    [SPERIMENTALE] Addestra una Graph Neural Network (GNN) per dati spaziali sismologici.

    Richiede: pip install torch torch_geometric

    Args:

        df_features: DataFrame con le feature temporali

        stations_csv: Path al CSV con le coordinate delle stazioni per creare il grafo

        target_column: Colonna da predire

    """

    try:

        import torch
        import torch.nn.functional as F
        from torch_geometric.data import Data
        from torch_geometric.nn import GCNConv

    except ImportError:

        logger.error(
            "❌ Librerie GNN non trovate. Installa con: pip install torch torch_geometric"
        )

        logger.info(
            "ℹ️ Il modello GNN richiede PyTorch e PyTorch Geometric per elaborare la rete spaziale."
        )

        return None, {}

    logger.info("🕸️ Preparazione Grafo Spaziale per GNN...")

    # 1. COSTRUZIONE MATRICE DI ADIACENZA (ARCHI DEL GRAFO)

    # Calcoliamo le distanze tra tutte le stazioni per creare i collegamenti (Edges)

    df_stations = pd.read_csv(stations_csv)

    edges_source = []

    edges_target = []

    edge_weights = []

    # Creiamo un dizionario per mappare il nome stazione a un ID numerico del nodo

    station_to_id = {row["station"]: idx for idx, row in df_stations.iterrows()}

    # Creiamo gli archi basandoci sulla vicinanza spaziale (es. raggio di 10km)

    from geopy.distance import geodesic

    for i, row1 in df_stations.iterrows():

        for j, row2 in df_stations.iterrows():

            if i != j:

                dist_km = geodesic(
                    (row1["latitude"], row1["longitude"]),
                    (row2["latitude"], row2["longitude"]),
                ).kilometers

                if dist_km < 10.0:  # Collega stazioni vicine

                    edges_source.append(i)

                    edges_target.append(j)

                    edge_weights.append(
                        1.0 / (dist_km + 0.1)
                    )  # Peso inversamente prop. alla distanza

    edge_index = torch.tensor([edges_source, edges_target], dtype=torch.long)

    edge_attr = torch.tensor(edge_weights, dtype=torch.float)

    # ==========================================

    # ARCHITETTURA MODELLO GRAFO (GraphSAGE / GCN)

    # ==========================================

    class SeismicGNN(torch.nn.Module):

        def __init__(self, num_node_features):

            super(SeismicGNN, self).__init__()

            # Prima convoluzione spaziale: aggrega le informazioni dalle stazioni vicine

            self.conv1 = GCNConv(num_node_features, 16)

            # Seconda convoluzione spaziale per pattern più a lungo raggio

            self.conv2 = GCNConv(16, 8)

            # Layer finale di classificazione

            self.classifier = torch.nn.Linear(8, 1)

        def forward(self, x, edge_index, edge_weight):

            # Passaggio 1: Aggregazione vicinato con attivazione ReLU

            x = self.conv1(x, edge_index, edge_weight)

            x = F.relu(x)

            x = F.dropout(x, p=0.2, training=self.training)

            # Passaggio 2: Aggregazione livello 2

            x = self.conv2(x, edge_index, edge_weight)

            x = F.relu(x)

            # Passaggio 3: Classificazione rischio sismico

            out = self.classifier(x)

            return torch.sigmoid(out)

    # NOTA: L'implementazione completa richiederebbe la trasformazione di df_features

    # in tensori per ogni timestamp temporale.

    logger.info(
        f"✅ Grafo Costruito: {len(station_to_id)} Nodi, {len(edges_source)} Archi."
    )

    logger.warning(
        "⚠️ L'addestramento GNN completo richiede l'integrazione col loop temporale."
    )

    # Simuliamo i risultati da restituire alla pipeline

    results = {
        "model_type": "gnn_gcn",
        "nodes": len(station_to_id),
        "edges": len(edges_source),
        "params": {"epochs": epochs, "learning_rate": learning_rate},
        "status": "architettura_inizializzata",
    }

    return SeismicGNN, results


def create_temporal_sequences(
    X: pd.DataFrame, y: pd.Series, sequence_length: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """

    Converte dataset tabellari 2D in sequenze temporali 3D usando una finestra scorrevole.

    Args:

        X: Feature matrix (deve essere ordinata cronologicamente)

        y: Target vector

        sequence_length: Dimensione della finestra temporale (lookback)



    Returns:

        X_seq: Array 3D (samples, sequence_length, features)

        y_seq: Array 1D (samples,)

    """

    logger.info(f"🔄 Estrazione finestre temporali 3D (lookback={sequence_length})...")

    if len(X) < sequence_length:

        raise DataValidationError(
            f"Dataset troppo piccolo per sequence_length={sequence_length}"
        )

    X_array, y_array = X.values, y.values

    X_seq, y_seq = [], []

    for i in range(len(X) - sequence_length + 1):

        X_seq.append(X_array[i : i + sequence_length])

        y_seq.append(y_array[i + sequence_length - 1])

    X_np, y_np = np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

    logger.info(f"✅ Trasformazione completata: 2D {X.shape} -> 3D {X_np.shape}")

    return X_np, y_np


try:

    import torch
    import torch.nn as nn

    class SeismicTransformer(nn.Module):

        def __init__(self, num_features, d_model=32, nhead=4, num_layers=2,
                     dropout=0.3):

            super(SeismicTransformer, self).__init__()

            self.embedding = nn.Linear(num_features, d_model)

            # Dropout esplicito: con lo StandardScaler (PR #49) le feature sono
            # su scala standardizzata e il gradiente non e' piu' attenuato ->
            # su ~1.400 finestre di training la rete memorizza il train set in
            # <10 epoche (run reale 2026-11-28: train loss 1.09->0.24 mentre
            # val loss 1.66->5.67). Il dropout e' la regolarizzazione esplicita
            # che sostituisce quella implicita persa con lo scaling.
            self.emb_dropout = nn.Dropout(p=dropout)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, batch_first=True,
                dropout=dropout,
            )

            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )

            self.classifier = nn.Sequential(
                nn.Linear(d_model, 16),
                nn.ReLU(),
                nn.Linear(16, 1),  # Rimosso Sigmoid: usiamo BCEWithLogitsLoss
            )

        def forward(self, x):

            x = self.emb_dropout(self.embedding(x))

            x = self.transformer_encoder(x)

            x = x[:, -1, :]

            return self.classifier(x)

except ImportError:

    SeismicTransformer = None


def find_best_mcc_threshold(y_true: np.ndarray, y_proba: np.ndarray, grid_size: int = 181) -> Tuple[float, float]:
    """Trova la soglia in [0.05, 0.95] che massimizza l'MCC.

    Da usare SOLO su un validation set mai visto in training (evita il data
    leakage: la soglia è un iperparametro appreso quanto i pesi del modello).

    Returns:
        (soglia ottimale, MCC associato); (0.5, 0.0) se il validation set
        contiene una sola classe (nessuna ottimizzazione possibile).
    """
    from sklearn.metrics import matthews_corrcoef

    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        logger.warning(
            "Validation set con una sola classe: soglia MCC non ottimizzabile, uso 0.5"
        )
        return 0.5, 0.0

    # Griglia estesa a [0.01, 0.95]: nel run reale del 2026-11-27 il Transformer
    # aveva PR-AUC 0.93 ma probabilità dei positivi sotto 0.05 -> tutte le soglie
    # della vecchia griglia (partendo da 0.05) erano degeneri e l'MCC restava 0.
    thresholds = np.linspace(0.01, 0.95, grid_size)
    best_thr, best_mcc = 0.5, -1.0
    for thr in thresholds:
        preds = (y_proba >= thr).astype(int)
        # Evita soglie degeneri che predicono una sola classe
        if len(np.unique(preds)) < 2:
            continue
        mcc = matthews_corrcoef(y_true, preds)
        if mcc > best_mcc:
            best_mcc = mcc
            best_thr = float(thr)
    if best_mcc == -1.0:
        # Nessuna soglia utilizzabile (tutte degeneri): MCC riportato come 0.0,
        # mai -1.0 (visto nel run reale del 2026-11-27 con modello che prediceva
        # ~0 per tutto il validation)
        return 0.5, 0.0
    return best_thr, float(best_mcc)


def train_temporal_transformer(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    epochs: int = 50,
    learning_rate: float = 0.001,
    sequence_length: int = 10,
    dropout: float = 0.3,
    d_model: int = 32,
    weight_decay: float = 1e-2,
) -> Tuple[Any, Dict]:
    """

    [SPERIMENTALE] Addestra un modello Transformer (Self-Attention) per l'analisi

    delle sequenze temporali dei delta sismici.

    """

    try:

        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

    except ImportError:

        logger.error("❌ Libreria PyTorch non trovata. Installa con: pip install torch")

        return None, {}

    logger.info("🤖 Inizializzazione architettura Temporal Transformer...")

    # Preparazione dei dati 3D (Sliding Window)

    from sklearn.preprocessing import StandardScaler

    X_train = X_train.ffill().fillna(0)
    if X_test is not None:
        X_test = X_test.ffill().fillna(0)

    # Scaling CAUSALE: il fit usa SOLO il sub-train (primi 85%, coda del 15%
    # riservata alla validation). Zero leakage su validation e test. Senza
    # scaling le feature a scala larghissima (energia RMS in counts) schiaccia
    # i logit del Transformer in una banda strettissima e vanifica il
    # checkpoint su MCC (run reale 2026-11-28: logit in [0.477, 0.489]).
    val_split_2d = max(1, int(len(X_train) * 0.85))
    scaler = StandardScaler()
    scaler.fit(X_train.iloc[:val_split_2d].values)

    X_train = pd.DataFrame(
        scaler.transform(X_train.values),
        columns=X_train.columns,
        index=X_train.index,
    )
    if X_test is not None:
        X_test = pd.DataFrame(
            scaler.transform(X_test.values),
            columns=X_test.columns,
            index=X_test.index,
        )

    X_train_3d, y_train_1d = create_temporal_sequences(
        X_train, y_train, sequence_length
    )

    # Split temporale di validazione: il 15% finale del train (già in ordine
    # temporale) viene separato PRIMA dell'addestramento. Best-epoch e soglia
    # MCC vengono appresi SOLO qui, MAI sul test set (niente data leakage).
    val_split = int(len(X_train_3d) * 0.85)
    use_val = 0 < val_split < len(X_train_3d)
    if use_val:
        X_tr, y_tr = X_train_3d[:val_split], y_train_1d[:val_split]
        X_va, y_va = X_train_3d[val_split:], y_train_1d[val_split:]
    else:
        # Dataset troppo piccolo per la slice: checkpoint su train_loss
        X_tr, y_tr, X_va, y_va = X_train_3d, y_train_1d, None, None

    # Creazione dei tensori e dei DataLoader PyTorch per il batching
    train_dataset = TensorDataset(
        torch.tensor(X_tr),
        torch.tensor(y_tr).unsqueeze(1),
    )
    # Nota: Shuffle=True va bene per il training perché l'ordine temporale
    # ALL'INTERNO della singola finestra è già congelato nel tensore 3D.
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = None
    if X_va is not None:
        val_dataset = TensorDataset(
            torch.tensor(X_va),
            torch.tensor(y_va).unsqueeze(1),
        )
        # Il validation loader NON mescola: è una serie temporale
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    import copy
    import torch.optim as optim

    # Istanziazione del modello con il corretto numero di feature
    model = SeismicTransformer(num_features=X_train.shape[1], d_model=d_model, dropout=dropout)
    logger.info("✅ DataLoader creati. Inizio addestramento Transformer...")
    if use_val:
        logger.info(
            f"   Split temporale: {len(X_tr)} train / {len(X_va)} validation (coda 15%)"
        )

    # Bilanciamento pesi dinamico per lo sbilanciamento delle allerte
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # AdamW con weight decay esplicito: con lo StandardScaler (PR #49) la
    # regolarizzazione implicita dello scaling grezzo e' sparita e serve
    # quella esplicita (run reale 2026-11-28: overfitting con train loss
    # 0.24 e val loss 5.67 alla decima epoca).
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Scheduler legato alla loss di validazione (o train come fallback)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    # Preparazione test set (se disponibile)
    X_test_3d, y_test_1d = None, None
    if X_test is not None and y_test is not None and len(X_test) >= sequence_length:
        X_test_3d, y_test_1d = create_temporal_sequences(
            X_test, y_test, sequence_length
        )
        X_test_tensor = torch.tensor(X_test_3d)
        y_test_tensor = torch.tensor(y_test_1d).unsqueeze(1)

    # --- Ciclo di training: clipping + best-epoch checkpoint + early stopping ---
    # Checkpoint per MCC sul validation (criterio di selezione): massimizza la
    # metrica effettivamente usata in produzione invece della loss. Su dataset
    # sbilanciati la val loss può crescere per effetto del pos_weight mentre il
    # modello sta ancora migliorando la classificazione (run reale 2026-11-27:
    # val loss 34.5->64.7 con train 0.09->0.0001 selezionava i pesi dell'epoca 1).
    # Fallback su -train_loss se il validation non è utilizzabile.
    val_mcc_available = val_loader is not None and len(np.unique(y_va)) == 2
    best_score = float("-inf")      # MCC su validation (o -train_loss come fallback)
    best_state = None
    best_thr_checkpoint = 0.5      # soglia MCC associata ai migliori pesi
    patience = 10
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        # TRAIN
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_X).squeeze(-1)
            loss = criterion(logits, batch_y.squeeze(-1).float())
            loss.backward()
            # Gradient clipping: stabilizza il gradiente (evita picchi di loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(batch_X)
        train_loss /= len(train_loader.dataset)

        # VALIDATION (fallback su train_loss se la slice temporale è assente)
        model.eval()
        val_loss = 0.0
        val_proba = None
        with torch.no_grad():
            if val_loader is not None:
                proba_parts = []
                for batch_X, batch_y in val_loader:
                    logits = model(batch_X).squeeze(-1)
                    loss = criterion(logits, batch_y.squeeze(-1).float())
                    val_loss += loss.item() * len(batch_X)
                    proba_parts.append(torch.sigmoid(logits))
                val_loss /= len(val_loader.dataset)
                val_proba = torch.cat(proba_parts).reshape(-1).numpy()
            else:
                val_loss = train_loss

        scheduler.step(val_loss)

        # BEST-EPOCH CHECKPOINT: score = MCC sul validation (o -train_loss)
        if val_mcc_available and val_proba is not None:
            epoch_thr, epoch_mcc = find_best_mcc_threshold(y_va, val_proba)
            score = epoch_mcc
        else:
            epoch_thr, epoch_mcc = 0.5, 0.0
            score = -train_loss

        if score > best_score + 1e-4:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_thr_checkpoint = epoch_thr
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    f"⏹️ Early stopping all'epoca {epoch} "
                    f"(best MCC val: {epoch_mcc:.4f})" if val_mcc_available else
                    f"⏹️ Early stopping all'epoca {epoch} (best train loss: {-best_score:.4f})"
                )
                break

        if epoch % 10 == 0 or epoch == 1:
            if val_mcc_available:
                logger.info(
                    f"   Epoca [{epoch}/{epochs}] - Train Loss: {train_loss:.4f} "
                    f"- Val Loss: {val_loss:.4f} - Val MCC: {epoch_mcc:.4f}"
                )
            else:
                logger.info(
                    f"   Epoca [{epoch}/{epochs}] - Train Loss: {train_loss:.4f}"
                )

    # Ripristina i pesi migliori prima di valutare sul test set
    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(
            f"✅ Pesi migliori ripristinati "
            f"({'best MCC val: %.4f' % best_score if val_mcc_available else 'best train loss: %.4f' % -best_score}, "
            f"soglia checkpoint: {best_thr_checkpoint:.3f})"
        )

    # Calcolo metriche finali
    logger.info("📊 Calcolo metriche finali...")
    model.eval()
    with torch.no_grad():
        # Predizioni probabilità sul train (per le metriche AUC-like)
        X_train_tensor = torch.tensor(X_train_3d)
        train_preds = (
            torch.sigmoid(model(X_train_tensor)).squeeze(-1).reshape(-1).numpy()
        )
        train_results = calculate_metrics(y_train_1d, train_preds)

        # Soglia ottimale MCC: appresa SOLO sul validation temporale.
        # find_best_mcc_threshold controlla esplicitamente che il validation
        # contenga due classi (len(np.unique(y_va)) == 2): altrimenti
        # restituisce 0.5 senza ottimizzare.
        # La soglia del checkpoint MCC è stata appresa sul validation durante
        # il training con gli stessi (migliori) pesi: riusarla direttamente.
        best_thr, val_mcc = best_thr_checkpoint, max(best_score, 0.0) if val_mcc_available else (0.5, 0.0)
        logger.info(
            f"🎯 Soglia ottimale Transformer (val): {best_thr:.3f} (MCC val: {val_mcc:.4f})"
        )

        # Predizioni sul test con la soglia appresa sul validation
        test_results = {}
        if X_test_3d is not None:
            test_proba = (
                torch.sigmoid(model(X_test_tensor)).squeeze(-1).reshape(-1).numpy()
            )
            # Predizioni binarie con la soglia MCC (mai 0.5 fisso)
            test_preds = (test_proba >= best_thr).astype(int)
            test_results = calculate_metrics(
                y_test_1d, test_proba, prefix="test_", threshold=best_thr
            )

    results = {
        "model_type": "temporal_transformer",
        "params": {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "sequence_length": sequence_length,
            "dropout": dropout,
            "d_model": d_model,
            "weight_decay": weight_decay,
            # Soglia MCC appresa sul validation: da salvare nei metadati del
            # modello e riusare in inferenza (scripts/predict_live.py)
            "best_threshold": best_thr,
            "validation_mcc": val_mcc,
            "checkpoint_criterion": "val_mcc" if val_mcc_available else "train_loss",
            "val_split_fraction": 0.15,
        },
        **train_results,
        **test_results,
        # Metadati per il bundle di inferenza (joblib.dump in main): lo
        # scaler serve a riprodurre lo STESSO preprocessing a serving,
        # feature_names fissa l'ordine delle colonne, lookback e
        # optimal_threshold azzerano il train-serve skew.
        "scaler": scaler,
        "optimal_threshold": float(best_thr),
        "lookback": int(sequence_length),
        "feature_names": list(X_train.columns),
    }

    logger.info("✅ Modello Transformer addestrato con successo!")

    return model, results


def select_best_model(candidates):
    """Seleziona il best model dai candidati addestrati.

    Criterio PRIMARIO: average precision sul test (con classi sbilanciate e'
    piu' informativa dell'F1, che collassa a 0.0 quando nessun modello
    individua i positivi). TIE-BREAK: MCC sul test, poi priorita' fissa
    transformer > random_forest > xgboost (deterministico: prima il criterio
    era test_f1_score con '>' stretto, quindi con pareggi a 0.0 vinceva
    sempre il primo modello addestrato, cioe' XGBoost — nel caso reale
    2026-11-28 il peggiore, con ROC-AUC 0.089 inverso).

    Args:
        candidates: lista di tuple (nome, modello, metriche_test)

    Returns:
        Tuple (nome, modello) del best model. Con lista vuota restituisce
        ("", None).
    """
    if not candidates:
        return "", None

    model_priority = {name: i for i, name in enumerate(
        ["transformer", "random_forest", "xgboost"]
    )}

    def _selection_key(candidate):
        name, _, res = candidate
        pr_auc = float(res.get("test_average_precision", 0.0) or 0.0)
        mcc = res.get("test_mcc", 0.0)
        mcc = 0.0 if mcc is None or np.isnan(mcc) else float(mcc)
        return (-pr_auc, -mcc, model_priority.get(name, len(model_priority)))

    name, model, _ = min(candidates, key=_selection_key)
    return name, model


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray, prefix: str = "", threshold: float = 0.5) -> Dict:
    """

    Calcola varie metriche di classificazione.

    Args:

        y_true: Target vero (0 o 1)

        y_pred: Predizioni (probabilità 0-1)

        prefix: Prefisso per i nomi delle metriche

    Returns:

        Dizionario con tutte le metriche

    """

    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 brier_score_loss, classification_report,
                                 cohen_kappa_score, confusion_matrix, f1_score,
                                 log_loss, matthews_corrcoef, precision_score,
                                 recall_score, roc_auc_score)

    # Check for valid inputs

    if len(y_true) == 0:

        logger.warning("y_true vuoto, metriche non calcolabili")

        return {}

    if len(y_pred) == 0:

        logger.warning("y_pred vuoto, metriche non calcolabili")

        return {}

    if len(y_true) != len(y_pred):

        logger.warning(
            f"Dimensione mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}"
        )

        return {}

    import warnings

    from sklearn.exceptions import UndefinedMetricWarning

    warnings.filterwarnings("ignore", category=UserWarning)

    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # Converte predizioni in classi (soglia 0.5)

    y_pred_class = (y_pred >= threshold).astype(int)

    # Matrice di confusione

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class, labels=[0, 1]).ravel()

    # Calculate metrics safely

    try:

        accuracy = accuracy_score(y_true, y_pred_class)

    except:

        accuracy = 0.0

    try:

        precision = precision_score(y_true, y_pred_class, zero_division=0)

    except:

        precision = 0.0

    try:

        recall = recall_score(y_true, y_pred_class, zero_division=0)

    except:

        recall = 0.0

    try:

        f1 = f1_score(y_true, y_pred_class, zero_division=0)

    except:

        f1 = 0.0

    try:

        roc_auc = roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.5

    except:

        roc_auc = 0.5

    try:

        avg_precision = (
            average_precision_score(y_true, y_pred)
            if len(np.unique(y_true)) > 1
            else 0.5
        )

    except:

        avg_precision = 0.5

    try:

        class_report = classification_report(y_true, y_pred_class, output_dict=True)

    except:

        class_report = {}

    # Metriche Avanzate per Modelli Sbilanciati / Probabilistici

    try:

        brier = brier_score_loss(y_true, y_pred)

    except:

        brier = np.nan

    try:

        mcc = matthews_corrcoef(y_true, y_pred_class)

    except:

        mcc = np.nan

    try:

        kappa = cohen_kappa_score(y_true, y_pred_class)

    except:

        kappa = np.nan

    metrics = {
        f"{prefix}accuracy": accuracy,
        f"{prefix}precision": precision,
        f"{prefix}recall": recall,
        f"{prefix}f1_score": f1,
        f"{prefix}roc_auc": roc_auc,
        f"{prefix}average_precision": avg_precision,
        f"{prefix}brier_score": brier,
        f"{prefix}mcc": mcc,
        f"{prefix}cohen_kappa": kappa,
        f"{prefix}confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        f"{prefix}classification_report": class_report,
    }

    return metrics


def compare_models_performance(models_results: Dict[str, Dict]) -> pd.DataFrame:
    """

    Confronta le metriche di più modelli e restituisce un DataFrame formattato.

    Args:

        models_results: Dizionario con struttura {nome_modello: risultati_da_train_fun}

    """

    logger.info("📊 Generazione Tabella di Confronto Modelli...")

    records = []

    for model_name, res in models_results.items():

        record = {"Modello": model_name.upper()}

        # Cerca metriche di test (prioritarie) o metriche di training come ripiego

        prefix = "test_" if any(k.startswith("test_") for k in res.keys()) else ""

        record["F1-Score"] = res.get(f"{prefix}f1_score", np.nan)

        record["ROC-AUC"] = res.get(f"{prefix}roc_auc", np.nan)

        record["PR-AUC"] = res.get(f"{prefix}average_precision", np.nan)

        record["MCC"] = res.get(f"{prefix}mcc", np.nan)

        record["Cohen Kappa"] = res.get(f"{prefix}cohen_kappa", np.nan)

        record["Brier Score (↓)"] = res.get(f"{prefix}brier_score", np.nan)

        records.append(record)

    df_compare = pd.DataFrame(records).set_index("Modello")

    # Ordiniamo in base all'F1-Score (o potresti farlo in base all'MCC)

    df_compare = df_compare.sort_values(by="F1-Score", ascending=False).round(4)

    return df_compare


def find_optimal_threshold(
    model: Any, X: pd.DataFrame, y: pd.Series, n_thresholds: int = 100
) -> Tuple[float, Dict]:
    """

    Trova la soglia ottimale che massimizza l'F1-score.

    Args:

        model: Modello addestrato

        X: Feature matrix

        y: Target vector

        n_thresholds: Numero di soglie da testare

    Returns:

        best_threshold: Soglia ottimale

        results: Metriche per ogni soglia

    Raises:

        DataValidationError: Se i dati sono vuoti

    """

    logger.info("⚙️  Ricerca soglia ottimale...")

    # Check for empty data

    if len(X) == 0 or len(y) == 0:

        raise DataValidationError("Dati vuoti per ricerca soglia")

    # Predici probabilità

    try:

        if hasattr(model, "predict_proba"):

            y_pred = model.predict_proba(X)[:, 1]

        else:

            # Per XGBoost

            import xgboost as xgb

            dmatrix = xgb.DMatrix(X)

            y_pred = model.predict(dmatrix)

    except Exception as e:

        logger.error(f"Errore predizione: {e}")

        raise

    # Genera soglie da testare

    thresholds = np.linspace(0, 1, n_thresholds)

    best_threshold = 0.5

    best_f1 = 0

    threshold_results = []

    for threshold in thresholds:

        y_pred_class = (y_pred >= threshold).astype(int)

        # Calcola F1-score

        from sklearn.metrics import f1_score, precision_score, recall_score

        f1 = f1_score(y, y_pred_class, zero_division=0)

        precision = precision_score(y, y_pred_class, zero_division=0)

        recall = recall_score(y, y_pred_class, zero_division=0)

        threshold_results.append(
            {
                "threshold": float(threshold),
                "f1_score": float(f1),
                "precision": float(precision),
                "recall": float(recall),
            }
        )

        if f1 > best_f1:

            best_f1 = f1

            best_threshold = threshold

    logger.info(f"✅ Soglia ottimale: {best_threshold:.3f} (F1-score: {best_f1:.3f})")

    return best_threshold, threshold_results


def save_model(
    model: Any,
    model_dir: Path = Path("mobile/models"),
    model_name: str = "modello_rischio",
    metadata: Optional[Dict] = None,
) -> Path:
    """

    Salva il modello e i metadati su disco.

    Args:

        model: Modello addestrato

        model_dir: Cartella di salvataggio

        model_name: Nome base del modello

        metadata: Metadati aggiuntivi (es. parametri, metriche)

    Returns:

        Path al file salvato

    Raises:

        Exception: Se c'e' un errore nel salvataggio

    """

    try:

        model_dir.mkdir(parents=True, exist_ok=True)

    except Exception as e:

        logger.error(f"Errore creazione directory modelli: {e}")

        raise

    # Salva modello

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_path = model_dir / f"{model_name}_{timestamp}.pkl"

    # Salvataggio Dinamico: Joblib per modelli classici, Torch Save per Deep Learning

    if "torch" in str(type(model)):

        import torch

        model_path = model_dir / f"{model_name}_{timestamp}.pth"

        torch.save(model.state_dict(), model_path)

        logger.info(f"✅ Modello PyTorch salvato in: {model_path}")

    else:

        joblib.dump(model, model_path)

        logger.info(f"✅ Modello Machine Learning salvato in: {model_path}")

    # Salvataggio metadati (se presenti)

    if metadata:

        meta_path = model_dir / f"{model_name}_{timestamp}_meta.json"

        with open(meta_path, "w", encoding="utf-8") as f:

            # default=str gestisce conversioni fallback di numpy float/int che JSON fatica a serializzare

            json.dump(metadata, f, indent=4, default=str)

        logger.info(f"✅ Metadati salvati in: {meta_path}")

    return model_path


def _regression_metrics(y_true, y_pred, prefix="test") -> Dict:
    """Metriche per regressione: MAE, RMSE, R2, Poisson deviance."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    eps = 1e-9
    pois = float(np.mean(2 * (y_pred * np.log((y_pred + eps) / (y_true + eps)) - (y_pred - y_true))))
    return {
        f"{prefix}_mae": mae,
        f"{prefix}_rmse": rmse,
        f"{prefix}_r2": r2,
        f"{prefix}_poisson_deviance": pois,
    }


def train_xgboost_regression(X_train, y_train, X_test, y_test) -> Tuple[object, Dict]:
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = xgb.XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        objective="count:poisson", random_state=42,
    )
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    res = _regression_metrics(y_test, pred)
    res["scaler"] = scaler
    logger.info(f"✅ XGBRegressor (count:poisson) — RMSE test: {res['test_rmse']:.4f}")
    return model, res


def train_random_forest_regression(X_train, y_train, X_test, y_test) -> Tuple[object, Dict]:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    res = _regression_metrics(y_test, pred)
    res["scaler"] = scaler
    logger.info(f"✅ RF Regressor — RMSE test: {res['test_rmse']:.4f}")
    return model, res


def main():

    parser = argparse.ArgumentParser(
        description="Addestramento e confronto modelli ML sismici"
    )
    parser.add_argument(
        "--model-output-dir",
        type=Path,
        default=PROJECT_ROOT / "mobile" / "models",
        help="Directory di output per i modelli",
    )
    parser.add_argument(
        "--model-output-name",
        type=str,
        default="modello_rischio",
        help="Nome base per i file del modello",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="compare",
        help="Tipo di modello (xgboost, random_forest, transformer, compare)",
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Numero di epoche per Deep Learning"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.0002,
        help="Learning rate (default 2e-4: con lo scaler le feature standardizzate "
             "rendono 1e-3 troppo aggressivo, vedi PR #49 e run 2026-11-28)"
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=10,
        help="Lunghezza sequenza per Transformer",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.3,
        help="Dropout del Transformer (default 0.3; da tuning Optuna: "
             "scripts/tune_transformer.py stampa la configurazione vincitrice)",
    )
    parser.add_argument(
        "--d-model", type=int, default=32,
        help="Dimensione embedding del Transformer (default 32)",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-2,
        help="Weight decay di AdamW (default 1e-2)",
    )
    parser.add_argument(
        "--generate-alerts",
        action="store_true",
        help="Genera allarmi se ci sono anomalie",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="classification",
        choices=["classification", "regression"],
        help="classification (default, Target_Allarme) o regression (target continuo, es. event_count_24h — issue #81)",
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default="Target_Allarme",
        help="Colonna target: Target_Allarme (classification) o event_count_24h (regression)",
    )
    args = parser.parse_args()

    logger.info("🚀 Avvio del modulo di training e confronto modelli...")

    try:
        # I dati vengono ora caricati esclusivamente dal database per coerenza.
        df = load_data_from_db()
        df_train, df_test = split_data_temporal(df, test_size=0.2)
        if args.task == "regression":
            if args.target_column not in df.columns:
                raise DataValidationError(
                    f"Colonna target {args.target_column} non trovata nella vista",
                    errors=["Target column missing"],
                )
            logger.info(f"📊 Task=regression, target={args.target_column} "
                        f"(media train: {df_train[args.target_column].mean():.3f})")
        X_train, y_train = prepare_features(df_train, target_column=args.target_column)
        X_test, y_test = prepare_features(df_test, target_column=args.target_column)

        results_dict = {}
        # Candidati per la selezione del best model: (nome, modello, metriche).
        candidates = []

        if args.task == "regression":
            # Solo modelli non-DL per il target continuo (issue #81)
            if args.model_type in ["xgboost", "compare"]:
                m, r = train_xgboost_regression(X_train, y_train, X_test, y_test)
                if m:
                    results_dict["xgboost"] = r
                    candidates.append(("xgboost", m, r))
            if args.model_type in ["random_forest", "compare"]:
                m, r = train_random_forest_regression(X_train, y_train, X_test, y_test)
                if m:
                    results_dict["random_forest"] = r
                    candidates.append(("random_forest", m, r))
        else:
            if args.model_type in ["xgboost", "compare"]:
                model_xgb, res_xgb = train_xgboost(X_train, y_train, X_test, y_test)
                if model_xgb:
                    results_dict["xgboost"] = res_xgb
                    candidates.append(("xgboost", model_xgb, res_xgb))

            if args.model_type in ["random_forest", "compare"]:
                model_rf, res_rf = train_random_forest(X_train, y_train, X_test, y_test)
                if model_rf:
                    results_dict["random_forest"] = res_rf
                    candidates.append(("random_forest", model_rf, res_rf))

            if args.model_type in ["transformer", "compare"]:
                model_tf, res_tf = train_temporal_transformer(
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    epochs=args.epochs,
                    learning_rate=args.learning_rate,
                    sequence_length=args.sequence_length,
                    dropout=args.dropout,
                    d_model=args.d_model,
                    weight_decay=args.weight_decay,
                )
                if model_tf:
                    results_dict["transformer"] = res_tf
                    candidates.append(("transformer", model_tf, res_tf))

        best_model = None
        best_model_name = ""
        if candidates:
            if args.task == "regression":
                best_model_name, best_model = min(
                    candidates, key=lambda c: c[2].get("test_rmse", 1e9)
                )
                sel = results_dict[best_model_name]
                logger.info(
                    "🥇 Best model (regression) selezionato: %s (RMSE test: %.4f, R2: %.4f)",
                    best_model_name,
                    sel.get("test_rmse", float("nan")),
                    sel.get("test_r2", float("nan")),
                )
            else:
                best_model_name, best_model = select_best_model(candidates)
                sel = results_dict[best_model_name]
                sel_pr = float(sel.get("test_average_precision", 0.0) or 0.0)
                sel_mcc = sel.get("test_mcc", 0.0)
                sel_mcc = 0.0 if sel_mcc is None or np.isnan(sel_mcc) else float(sel_mcc)
                logger.info(
                    "🥇 Best model selezionato: %s (PR-AUC test: %.4f, MCC test: %.4f)",
                    best_model_name,
                    sel_pr,
                    sel_mcc,
                )

        if results_dict:
            df_comparison = compare_models_performance(results_dict)
            logger.info("\n🏆 CLASSIFICA MODELLI:\n\n" + df_comparison.to_string())

            output_dir = args.model_output_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            df_comparison.to_csv(output_dir / "classifica_modelli.csv")

            if best_model is not None:
                # Bundle .pkl AUTO-CONSISTENTE: modello + scaler + ordine
                # feature + soglia + lookback in un unico artefatto. L'inferenza
                # (scripts/predict_risk.py) applica ESATTAMENTE lo stesso
                # preprocessing del training: niente train-serve skew. Il
                # salvataggio del modello nudo (save_model) resta disponibile
                # per gli altri usi, ma il bundle e' l'artefatto di produzione.
                best_metrics = results_dict[best_model_name]
                artifact = {
                    "model_type": best_model_name,
                    "model": best_model,
                    "scaler": best_metrics.get("scaler"),
                    "feature_names": best_metrics.get(
                        "feature_names", list(X_train.columns)
                    ),
                    "threshold": float(best_metrics.get("optimal_threshold", 0.5)),
                    "lookback": best_metrics.get("lookback")
                    if best_model_name == "transformer" else None,
                    "task": args.task,
                    "target_column": args.target_column,
                }
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                bundle_path = (
                    output_dir
                    / f"best_{best_model_name}_{args.model_output_name}_{timestamp}.pkl"
                )
                joblib.dump(artifact, bundle_path)
                logger.info(
                    "✅ Bundle di inferenza salvato in: %s "
                    "(scaler=%s, soglia=%.4f, lookback=%s)",
                    bundle_path,
                    "sì" if artifact["scaler"] is not None else "no",
                    artifact["threshold"],
                    artifact["lookback"],
                )
        else:
            logger.warning("Nessun modello è stato addestrato con successo.")

        return results_dict

    except Exception as e:
        logger.error(
            f"Errore durante l'esecuzione del modulo di training: {e}", exc_info=True
        )
        raise


if __name__ == "__main__":
    main()
