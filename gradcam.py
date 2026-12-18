
"""
AgroVision AI
Modulo de inteligencia artificial explicable (XAI).
Implementacion de Grad-CAM para MobileNetV2.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


class AgroVisionGradCAM:

    def __init__(self, predictor):

        self.predictor = predictor
        self.modelo = predictor.modelo

        self.base = self.modelo.get_layer(
            "mobilenetv2_1.00_224"
        )

        print("Modulo Grad-CAM inicializado correctamente.")


    def generar_mapa(self, imagen, clase_objetivo=None):

        entrada = self.predictor.preparar_imagen(
            imagen
        )

        entrada = tf.convert_to_tensor(
            entrada,
            dtype=tf.float32
        )

        # Aumento de datos desactivado
        x = self.modelo.layers[1](
            entrada,
            training=False
        )

        # Normalizacion interna
        x = self.modelo.layers[2](x)

        # Extraccion de caracteristicas
        caracteristicas = self.base(
            x,
            training=False
        )

        with tf.GradientTape() as tape:

            tape.watch(caracteristicas)

            # Global Average Pooling
            x = self.modelo.layers[4](
                caracteristicas
            )

            # Capa densa
            x = self.modelo.layers[5](x)

            # Dropout desactivado
            x = self.modelo.layers[6](
                x,
                training=False
            )

            # Clasificacion Softmax
            predicciones = self.modelo.layers[7](x)

            if clase_objetivo is None:

                clase_objetivo = int(
                    tf.argmax(predicciones[0])
                )

            puntuacion = predicciones[
                0,
                clase_objetivo
            ]

        gradientes = tape.gradient(
            puntuacion,
            caracteristicas
        )

        if gradientes is None:

            raise RuntimeError(
                "No se pudieron calcular los gradientes."
            )

        pesos = tf.reduce_mean(
            gradientes,
            axis=(0, 1, 2)
        )

        mapa = tf.reduce_sum(
            caracteristicas[0] * pesos,
            axis=-1
        )

        # Funcion ReLU
        mapa = tf.maximum(mapa, 0)

        # Normalizacion entre 0 y 1
        mapa = tf.math.divide_no_nan(
            mapa,
            tf.reduce_max(mapa)
        )

        # Redimensionamiento
        mapa = tf.image.resize(
            mapa[..., tf.newaxis],
            (224, 224)
        )

        mapa = tf.squeeze(mapa).numpy()

        return mapa


    def generar_superposicion(
        self,
        imagen,
        mapa,
        intensidad=0.40
    ):

        original = (
            self.predictor.preparar_imagen(imagen)[0]
            / 255.0
        )

        original = np.clip(original, 0, 1)

        mapa_rgb = plt.get_cmap("jet")(
            mapa
        )[..., :3]

        superposicion = np.clip(

            (1 - intensidad) * original
            + intensidad * mapa_rgb,

            0,
            1

        )

        return original, mapa_rgb, superposicion


    def analizar(self, imagen, intensidad=0.40):

        resultado = self.predictor.predecir(
            imagen
        )

        mapa = self.generar_mapa(
            imagen,
            resultado["indice"]
        )

        original, mapa_rgb, superposicion = (
            self.generar_superposicion(
                imagen,
                mapa,
                intensidad
            )
        )

        return {

            "original": original,

            "mapa_calor": mapa,

            "mapa_rgb": mapa_rgb,

            "superposicion": superposicion,

            "resultado": resultado

        }
