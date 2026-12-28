"""Définition des modèles SimpleRNN, LSTM et BiLSTM.

Les trois modèles partagent exactement la même architecture, seule la couche
récurrente change : la comparaison porte donc bien sur SimpleRNN vs LSTM.
"""
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers

from src import config

# Les couches récurrentes consomment le masque de padding ; l'avertissement
# Keras sur sa propagation en sortie est attendu dans cette architecture.
warnings.filterwarnings("ignore", message=".*does not support masking.*")


def _build(name, recurrent_layer):
    model = keras.Sequential(
        [
            keras.Input(shape=(config.MAX_LEN,), dtype="int32"),
            layers.Embedding(config.VOCAB_SIZE, config.EMBEDDING_DIM, mask_zero=True),
            recurrent_layer,
            layers.Dropout(0.4),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ],
        name=name,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def build_simple_rnn():
    return _build("simple_rnn", layers.SimpleRNN(config.RNN_UNITS))


def build_lstm():
    return _build("lstm", layers.LSTM(config.RNN_UNITS))


def build_bilstm():
    return _build("bilstm", layers.Bidirectional(layers.LSTM(config.RNN_UNITS)))


MODEL_BUILDERS = {
    "simple_rnn": build_simple_rnn,
    "lstm": build_lstm,
    "bilstm": build_bilstm,
}


def build_inference_model(vectorizer, model):
    """Assemble un modèle de bout en bout : texte brut -> probabilité positive.

    Le vocabulaire est embarqué dans le fichier .keras afin d'assurer la même
    vectorisation à l'entraînement et à l'inférence.
    """
    inputs = keras.Input(shape=(), dtype="string", name="text")
    outputs = model(vectorizer(inputs))
    return keras.Model(inputs, outputs, name=f"{model.name}_inference")
