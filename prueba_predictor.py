
from predictor import AgroVisionPredictor
from PIL import Image
from pathlib import Path
import json

print("=" * 55)
print("AGROVISION AI - PRUEBA DEL PREDICTOR")
print("=" * 55)

predictor = AgroVisionPredictor()

print("\nINFORMACION DEL MODELO")

for clave, valor in predictor.informacion_modelo().items():

    print(f"{clave}: {valor}")


ruta = input(
    "\nIngrese la ruta de una imagen: "
).strip().strip('"')

ruta = Path(ruta)

if not ruta.is_file():

    print("No se encontro la imagen.")

else:

    with Image.open(ruta) as imagen:

        resultado = predictor.predecir(imagen)

    print("\nRESULTADO DEL RECONOCIMIENTO")

    print(json.dumps(
        resultado,
        indent=4,
        ensure_ascii=False
    ))

    print("\nPRUEBA FINALIZADA CORRECTAMENTE")
