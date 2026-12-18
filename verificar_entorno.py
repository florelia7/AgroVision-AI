
import sys
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib
import sklearn
import cv2
import streamlit
import seaborn as sns
import PIL

print("=" * 55)
print("       AGROVISION AI - VERIFICACION DEL ENTORNO")
print("=" * 55)

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)
print("OpenCV:", cv2.__version__)
print("Streamlit:", streamlit.__version__)
print("Seaborn:", sns.__version__)
print("Pillow:", PIL.__version__)

print("\nDISPOSITIVOS DISPONIBLES:")

print("CPU:", tf.config.list_physical_devices("CPU"))
print("GPU:", tf.config.list_physical_devices("GPU"))

# Prueba de una operacion con TensorFlow
a = tf.constant([[1, 2], [3, 4]])
b = tf.constant([[5, 6], [7, 8]])

resultado = tf.matmul(a, b)

print("\nPRUEBA DE MULTIPLICACION DE MATRICES:")
print(resultado.numpy())

print("\n" + "=" * 55)
print("ENTORNO CONFIGURADO CORRECTAMENTE")
print("AGROVISION AI LISTO PARA COMENZAR")
print("=" * 55)
