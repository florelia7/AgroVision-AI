
from predictor import AgroVisionPredictor
from gradcam import AgroVisionGradCAM
from PIL import Image
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent

print("=" * 55)
print("AGROVISION AI - PRUEBA LOCAL GRAD-CAM")
print("=" * 55)

# Inicializar los modulos
predictor = AgroVisionPredictor()

gradcam = AgroVisionGradCAM(predictor)

# Fotografia de prueba
ruta = BASE_DIR / "images (4).jpg"

if not ruta.is_file():

    raise FileNotFoundError(
        f"No se encontro la imagen: {ruta}"
    )

with Image.open(ruta) as archivo:

    imagen = archivo.copy()

# Realizar el analisis
analisis = gradcam.analizar(imagen)

resultado = analisis["resultado"]

print("\nRESULTADO DEL ANALISIS")

print("Clase:", resultado["clase"])

print(
    "Confianza:",
    round(resultado["confianza_porcentaje"], 2),
    "%"
)

print("Estado:", resultado["estado"])

print(
    "Dimensiones del mapa:",
    analisis["mapa_calor"].shape
)

# Visualizacion
fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 5)
)

fig.patch.set_facecolor("#F4F7F2")

axes[0].imshow(
    analisis["original"]
)

axes[0].set_title("Imagen original")

axes[1].imshow(
    analisis["mapa_calor"],
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[1].set_title("Mapa Grad-CAM")

axes[2].imshow(
    analisis["superposicion"]
)

axes[2].set_title("Superposicion")

for ax in axes:

    ax.axis("off")

fig.suptitle(

    f"AgroVision AI - {resultado['clase']}\n"
    f"Confianza: "
    f"{resultado['confianza_porcentaje']:.2f}%\n"
    f"{resultado['estado']}",

    fontsize=15,
    fontweight="bold",
    color="#345D44"

)

plt.tight_layout()

# Guardar evidencia
carpeta_resultados = BASE_DIR / "results"

carpeta_resultados.mkdir(
    parents=True,
    exist_ok=True
)

ruta_salida = (
    carpeta_resultados / "gradcam_local.png"
)

plt.savefig(
    ruta_salida,
    dpi=300,
    bbox_inches="tight"
)

print("\nGrad-CAM generado correctamente.")
print("Evidencia guardada en:", ruta_salida)

plt.show()
