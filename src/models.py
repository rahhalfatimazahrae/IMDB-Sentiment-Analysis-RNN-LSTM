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

# Keras signale que les couches récurrentes "ne propagent pas le masque". C'est
# attendu et sans conséquence : la couche récurrente CONSOMME le masque (les
# positions de padding sont ignorées) et n'a rien à propager en sortie.
warnings.filterwarnings("ignore", message=".*does not support masking.*")


def _build(name, recurrent_layer):
    model = keras.Sequential(
        [
            keras.Input(shape=(config.MAX_LEN,), dtype="int32"),
            # mask_zero=True : le padding (id 0) est ignoré par la couche récurrente.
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
        # clipnorm : évite l'explosion des gradients, fréquente avec SimpleRNN.
        optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=["accuracy"],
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

    Le vocabulaire est ainsi embarqué dans le fichier .keras, ce qui supprime
    tout risque de désynchronisation entre entraînement et déploiement.
    """
    inputs = keras.Input(shape=(), dtype="string", name="text")
    outputs = model(vectorizer(inputs))
    return keras.Model(inputs, outputs, name=f"{model.name}_inference")
