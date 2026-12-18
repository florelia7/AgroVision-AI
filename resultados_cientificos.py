"""Métricas calculadas desde matrices de confusión del experimento."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CLASES = ["Tizón temprano", "Tizón tardío", "Hoja saludable"]
# Matrices transcritas de las celdas de evaluación del proyecto.
MATRICES = {
    "CNN personalizada": np.array([[145,7,0],[1,148,3],[0,0,24]]),
    "MobileNetV2": np.array([[149,3,0],[0,151,1],[0,1,23]])
}
ARCHIVOS = {
    "CNN personalizada": "matriz_cnn.csv",
    "MobileNetV2": "matriz_mobilenet.csv",
}
DATOS_ENTRENAMIENTO = pd.DataFrame({
    "Modelo": ["CNN personalizada", "MobileNetV2"],
    "Épocas": [19, 9],
    "Mejor época": [12, 2],
    "Validación (%)": [91.25, 94.6875],
    "Tiempo (s)": [86.76, 52.49],
    "Parámetros": [110147, 2422339],
    "Tamaño guardado (MiB, aprox.)": [1.32, 11.08],
})

def cargar_matrices():
    matrices = {}
    origen = {}
    for nombre, referencia in MATRICES.items():
        ruta = BASE_DIR / "results" / ARCHIVOS[nombre]
        if ruta.is_file():
            m = pd.read_csv(ruta, index_col=0).to_numpy(dtype=float)
            if (m.shape != (3,3) or not np.isfinite(m).all()
                    or (m < 0).any() or not np.equal(m, np.floor(m)).all()
                    or not np.array_equal(m.sum(axis=1), [152,152,24])):
                raise ValueError(f"Matriz inválida: {ruta.name}")
            matrices[nombre] = m.astype(int)
            origen[nombre] = "CSV exportado de Colab"
        else:
            matrices[nombre] = referencia.copy()
            origen[nombre] = "Matriz transcrita de los resultados previos"
    return matrices, origen

def calcular(m):
    aciertos = m.diagonal().astype(float)
    reales = m.sum(axis=1)
    predichas = m.sum(axis=0)
    precision = np.divide(aciertos, predichas, out=np.zeros(3), where=predichas!=0)
    recall = np.divide(aciertos, reales, out=np.zeros(3), where=reales!=0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(3),
                   where=(precision+recall)!=0)
    return {
        "Accuracy": aciertos.sum()/m.sum()*100,
        "Precision macro": precision.mean()*100,
        "Recall macro": recall.mean()*100,
        "F1 macro": f1.mean()*100,
        "F1 ponderado": np.average(f1,weights=reales)*100,
    }, pd.DataFrame({"Clase":CLASES, "Precision (%)":precision*100,
                     "Recall (%)":recall*100,"F1 (%)":f1*100,"Soporte":reales})
