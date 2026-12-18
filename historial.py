"""Persistencia SQLite local. No se guardan archivos originales completos."""
from pathlib import Path
from contextlib import closing
import sqlite3
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RUTA_DB = BASE_DIR / "data" / "agrovision.db"

class Historial:
    def __init__(self, ruta=RUTA_DB):
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conexion()) as con, con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS analisis (
                    id TEXT PRIMARY KEY,
                    fecha TEXT NOT NULL,
                    archivo TEXT NOT NULL,
                    origen TEXT NOT NULL,
                    clase TEXT NOT NULL,
                    confianza REAL NOT NULL,
                    estado TEXT NOT NULL,
                    modelo TEXT NOT NULL,
                    resultado_json TEXT NOT NULL,
                    original BLOB NOT NULL,
                    mapa BLOB NOT NULL,
                    superposicion BLOB NOT NULL
                )
            """)

    def _conexion(self):
        con = sqlite3.connect(str(self.ruta), timeout=10)
        con.row_factory = sqlite3.Row
        return con

    def guardar(self, registro):
        r = registro
        resultado = r["resultado"]
        with closing(self._conexion()) as con, con:
            con.execute("""
              INSERT OR IGNORE INTO analisis
              (id, fecha, archivo, origen, clase, confianza, estado, modelo,
               resultado_json, original, mapa, superposicion)
              VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (r["id"], r["fecha"], r["archivo"], r["origen"],
                  resultado["clase"], float(resultado["confianza"]),
                  resultado["estado"], r["modelo"],
                  json.dumps(resultado, ensure_ascii=False),
                  r["original"], r["mapa"], r["superposicion"]))

    def listar(self):
        with closing(self._conexion()) as con:
            return pd.read_sql_query("""
              SELECT id, fecha, archivo, origen, clase,
                     ROUND(confianza * 100, 2) AS confianza_pct, estado, modelo
              FROM analisis ORDER BY fecha DESC, rowid DESC
            """, con)

    def obtener(self, identificador):
        with closing(self._conexion()) as con:
            fila = con.execute(
                "SELECT * FROM analisis WHERE id = ?", (identificador,)
            ).fetchone()
        if fila is None:
            return None
        registro = dict(fila)
        registro["resultado"] = json.loads(registro.pop("resultado_json"))
        return registro

    def eliminar(self, identificador):
        with closing(self._conexion()) as con, con:
            con.execute("DELETE FROM analisis WHERE id = ?", (identificador,))
