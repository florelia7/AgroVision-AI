"""Pruebas de SQLite, PDF y métricas, sin modificar tu modelo ni historial real."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from historial import Historial
from reportes import generar_pdf
from resultados_cientificos import MATRICES, calcular
from PIL import Image

def muestra():
    # Imagen de prueba sintética; no es una predicción del modelo.
    salida = BytesIO()
    Image.new("RGB",(224,224),"#96BEA4").save(salida,format="PNG")
    img=salida.getvalue()
    return {
        "id":"prueba-temporal-01",
        "fecha":"2026-12-16T22:00:00-05:00",
        "archivo":"prueba & <hoja>.jpg",
        "origen":"Archivo",
        "modelo":"MobileNetV2",
        "resultado":{
            "indice":2,"clase":"Hoja saludable","confianza":.5584,
            "confianza_porcentaje":55.84,"aceptada":False,
            "estado":"Resultado no concluyente",
            "probabilidades":{"Tizon temprano":.0117,"Tizon tardio":.4299,"Hoja saludable":.5584}
        },
        "original":img,"mapa":img,"superposicion":img
    }

class Pruebas(unittest.TestCase):
    def test_historial(self):
        with TemporaryDirectory() as d:
            ruta=Path(d)/"prueba.db"
            db=Historial(ruta); r=muestra()
            db.guardar(r); db.guardar(r)
            self.assertEqual(len(db.listar()),1)
            recuperado=Historial(ruta).obtener(r["id"])
            self.assertEqual(recuperado["resultado"],r["resultado"])
            self.assertEqual(recuperado["original"],r["original"])
            self.assertEqual(recuperado["archivo"],r["archivo"])
            db.eliminar(r["id"])
            self.assertTrue(db.listar().empty)

    def test_pdf(self):
        salida=generar_pdf(muestra())
        self.assertTrue(salida.startswith(b"%PDF"))
        self.assertTrue(salida.rstrip().endswith(b"%%EOF"))
        self.assertGreater(len(salida),1000)

    def test_metricas(self):
        cnn,_=calcular(MATRICES["CNN personalizada"])
        mobile,_=calcular(MATRICES["MobileNetV2"])
        self.assertAlmostEqual(cnn["Accuracy"],317/328*100)
        self.assertAlmostEqual(mobile["Accuracy"],323/328*100)
        self.assertAlmostEqual(mobile["F1 macro"],97.73599703245185)

if __name__ == "__main__":
    unittest.main(verbosity=2)
