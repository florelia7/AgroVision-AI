
"""
AgroVision AI
Modulo de reconocimiento de enfermedades en hojas de papa.
"""

from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parent

RUTA_MODELO = BASE_DIR / "models" / "agrovision_final.keras"

RUTA_CONFIG = BASE_DIR / "models" / "configuracion_final.json"


class AgroVisionPredictor:

    def __init__(self):

        if not RUTA_MODELO.exists():
            raise FileNotFoundError(
                f"No se encontro el modelo: {RUTA_MODELO}"
            )

        if not RUTA_CONFIG.exists():
            raise FileNotFoundError(
                f"No se encontro la configuracion: {RUTA_CONFIG}"
            )

        with open(
            RUTA_CONFIG,
            "r",
            encoding="utf-8"
        ) as archivo:

            self.config = json.load(archivo)

        self.modelo = tf.keras.models.load_model(
            RUTA_MODELO,
            compile=False
        )

        self.clases = [
            self.config["clases"][str(i)]
            for i in range(3)
        ]

        self.resolucion = tuple(
            self.config["resolucion"]
        )

        self.umbral = self.config.get(
            "umbral_confianza",
            0.80
        )

        print("AgroVision AI inicializado correctamente.")


    def preparar_imagen(self, imagen):

        imagen = ImageOps.exif_transpose(imagen)

        imagen = imagen.convert("RGB")

        imagen = imagen.resize(
            self.resolucion,
            Image.Resampling.BILINEAR
        )

        arreglo = np.array(
            imagen,
            dtype=np.float32
        )

        tensor = np.expand_dims(
            arreglo,
            axis=0
        )

        return tensor


    def predecir(self, imagen):

        tensor = self.preparar_imagen(imagen)

        probabilidades = self.modelo(
            tensor,
            training=False
        ).numpy()[0]

        indice = int(
            np.argmax(probabilidades)
        )

        confianza = float(
            probabilidades[indice]
        )

        aceptada = confianza >= self.umbral

        resultado = {

            "indice": indice,

            "clase": self.clases[indice],

            "confianza": confianza,

            "confianza_porcentaje": confianza * 100,

            "aceptada": aceptada,

            "estado": (
                "Prediccion aceptada"
                if aceptada
                else "Resultado no concluyente"
            ),

            "probabilidades": {

                nombre: float(probabilidad)

                for nombre, probabilidad in zip(
                    self.clases,
                    probabilidades
                )

            }

        }

        return resultado


    def informacion_modelo(self):

        return {

            "nombre": self.config["proyecto"],

            "arquitectura": self.config["modelo"],

            "parametros": self.modelo.count_params(),

            "accuracy": self.config["accuracy_test"],

            "f1_macro": self.config["f1_macro"],

            "resolucion": self.resolucion,

            "umbral": self.umbral

        }
