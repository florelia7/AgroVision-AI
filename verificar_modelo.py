from pathlib import Path
import tensorflow as tf
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

ruta_modelo = (
    BASE_DIR / "models" / "agrovision_final.keras"
)

print("=" * 55)
print("AGROVISION AI - VERIFICACION LOCAL")
print("=" * 55)

print("TensorFlow:", tf.__version__)

if not ruta_modelo.exists():

    raise FileNotFoundError(
        f"No se encontro el modelo: {ruta_modelo}"
    )

modelo = tf.keras.models.load_model(
    ruta_modelo,
    compile=False
)

print("Modelo cargado correctamente.")
print("Entrada:", modelo.input_shape)
print("Salida:", modelo.output_shape)
print("Parametros:", modelo.count_params())

imagen_prueba = np.zeros(
    (1, 224, 224, 3),
    dtype=np.float32
)

resultado = modelo(
    imagen_prueba,
    training=False
).numpy()

print("Dimensiones de salida:", resultado.shape)
print("Suma de probabilidades:", resultado.sum())

print("=" * 55)
print("MODELO LISTO PARA LA APLICACION")
print("=" * 55)