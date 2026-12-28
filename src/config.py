"""Configuration centrale du projet : chemins et hyperparamètres."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "IMDB Dataset.csv"
ARTIFACTS_DIR = ROOT_DIR / "sentiment_analysis_lstm_project" / "artifacts"

# Reproductibilité
SEED = 42

# Prétraitement
VOCAB_SIZE = 10_000   # taille du vocabulaire (index 0 = padding, 1 = mot inconnu)
MAX_LEN = 250         # nombre de tokens conservés par critique

# Modèles
EMBEDDING_DIM = 64
RNN_UNITS = 64

# Entraînement
BATCH_SIZE = 128
EPOCHS = 10
PATIENCE = 2          # arrêt anticipé sur la ROC AUC de validation (val_auc)
VAL_SIZE = 0.15       # part du dataset total
TEST_SIZE = 0.15      # part du dataset total
THRESHOLD = 0.5       # seuil de décision positif / négatif

LABEL_TO_ID = {"negative": 0, "positive": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

MODEL_LABELS = {"simple_rnn": "SimpleRNN", "lstm": "LSTM", "bilstm": "BiLSTM"}
DEFAULT_MODELS = ("simple_rnn", "bilstm")
DEFAULT_APP_MODEL = "bilstm"
