# AgroVision AI · Fase 36 · Actualización local

Autora del proyecto: Rubí Florelia Damián Ochoa · EPIIS – UNAMBA
Curso: Inteligencia Artificial (2026)

## 1. Antes de instalar
Esta actualización requiere el proyecto que ya funciona. No incluye los pesos entrenados, el dataset ni los módulos existentes predictor.py y gradcam.py. No reemplaza ni vuelve a entrenar el modelo.

En Visual Studio Code, abre tu carpeta AgroVision IA, detén Streamlit con Ctrl+C y ejecuta en PowerShell:

    Copy-Item .\app.py .\app_fase35.py
    Copy-Item .\.streamlit\config.toml .\.streamlit\config_fase35.toml

Conserva también el contenido de models/ y results/. Extrae el ZIP en Descargas y copia **el contenido** de AgroVision_AI_Fase36 a la raíz del proyecto (no la carpeta contenedora). Si Windows pregunta, sustituye solo app.py y .streamlit/config.toml. Mantén predictor.py y gradcam.py.

Estructura aproximada:
    AgroVision IA/
      .venv/
      .streamlit/config.toml
      assets/agrovision_logo.png
      models/agrovision_final.keras
      models/configuracion_final.json
      results/
      tests/prueba_fase36.py
      app.py
      app_fase35.py
      predictor.py
      gradcam.py
      historial.py
      reportes.py
      resultados_cientificos.py
      requirements.txt
      requirements_fase36.txt

## 2. Instalar la nueva dependencia
En terminal PowerShell:

    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements_fase36.txt
    python -m pip check
    python -m py_compile app.py historial.py reportes.py resultados_cientificos.py
    python tests/prueba_fase36.py

No reinstales TensorFlow. SQLite forma parte de Python; no se instala con pip. Las pruebas usan un registro temporal sintético, no datos del modelo real.

Agrega la línea reportlab>=4.2,<5 al requirements.txt original para que forme parte del código fuente entregable si aún no aparece allí.

## 3. Ejecutar
    python -m streamlit run app.py --server.address localhost

Abre http://localhost:8501. La interfaz se ejecuta en tu equipo. Si el puerto está ocupado, detén el servidor anterior o utiliza --server.port 8502. La cámara requiere permiso del navegador y puede requerir habilitación en la configuración de privacidad de Windows.

## 4. Probar reconocimiento, Grad-CAM y PDF
- En Analizar fotografía, selecciona Archivo y carga images (4).jpg.
- Marca Guardar análisis en el historial local si deseas registrar el resultado; pulsa Analizar imagen.
- Espera la predicción. Para esa fotografía, el resultado anterior fue hoja saludable con 55.84%, no concluyente. Puede variar si cambia la imagen o la orientación.
- Ajusta la intensidad del mapa. El control no vuelve a ejecutar la red.
- Descarga el reporte PDF y comprueba las tres imágenes, probabilidades y advertencia. El PDF actual refleja la intensidad elegida; los registros guardados conservan el mapa superpuesto al 40%.
- También puedes descargar JSON, como en la versión anterior.
- Usa Cámara, concede permiso y toma una foto. Pulsa Analizar imagen; el procesamiento es el mismo que con un archivo.
- Si no tienes una cámara o no autorizas su acceso, sigue usando la opción Archivo.

## 5. Historial
La primera apertura de Historial o el primer guardado crea data/agrovision.db automáticamente.
Se guardan imágenes procesadas de 224x224, mapas, predicción, probabilidades y fecha. No se guardan archivos originales completos. Cada clic deliberado de análisis puede crear un nuevo registro; mover controles o descargar archivos no duplica automáticamente los análisis.
Abre un registro, exporta CSV o descarga su informe. Puedes eliminar registros de forma individual. Para verificar persistencia, cierra Streamlit, reinícialo y comprueba Historial. No compartas la base de datos si contiene fotografías o nombres privados.

## 6. Resultados científicos
Las métricas se recalculan desde las matrices reales transcritas en resultados_cientificos.py. Si copias los CSV originales exportados por tu cuaderno a results/, se usarán estos en su lugar. Revisa que las filas y columnas tengan el orden tizón temprano, tardío, saludable.
Copia a results/ los archivos matriz_cnn.csv, matriz_mobilenet.csv, curvas_entrenamiento_cnn.png y curvas_entrenamiento_mobilenet.png para mostrar los resultados originales.
Si no tienes los PNG, la app muestra un aviso en lugar de simular curvas.

### Opcional: agregar fotos reales de las tres clases
En el cuaderno de Colab, suponiendo que df_division y BASE_DIR están definidos como en las fases previas, ejecuta esta celda. No altera tu dataset ni tu modelo.

    from pathlib import Path
    from PIL import Image
    from google.colab import files
    import zipfile

    destino = Path("/content/agrovision_muestras")
    destino.mkdir(exist_ok=True)
    nombres = {0:"temprano.jpg", 1:"tardio.jpg", 2:"saludable.jpg"}
    test = df_division[df_division["conjunto"] == "test"]
    for etiqueta,nombre in nombres.items():
        fila = test[test["etiqueta"] == etiqueta].sort_values("archivo").iloc[0]
        with Image.open(fila["ruta"]) as foto:
            foto.convert("RGB").save(destino / nombre, quality=92)
    with zipfile.ZipFile("/content/AgroVision_Recursos.zip", "w") as z:
        for archivo in destino.glob("*.jpg"):
            z.write(archivo, f"assets/muestras/{archivo.name}")
        for nombre in ["matriz_cnn.csv", "matriz_mobilenet.csv",
                       "curvas_entrenamiento_cnn.png", "curvas_entrenamiento_mobilenet.png"]:
            archivo = BASE_DIR / "results" / nombre
            if archivo.is_file():
                z.write(archivo, f"results/{nombre}")
    files.download("/content/AgroVision_Recursos.zip")

Extrae los contenidos de ese ZIP en tu proyecto. Las muestras son de PlantVillage; el comportamiento en campo requiere validación externa y su redistribución depende de la licencia aplicable.

## 7. Qué hace cada módulo
- app.py: navegación, captura, vista previa, llamada al predictor/Grad-CAM, gráficas y descargas.
- predictor.py (existente): carga el modelo y convierte imágenes a un tensor RGB.
- gradcam.py (existente): genera mapas de contribución espacial.
- historial.py: clase Historial, consultas con parámetros SQLite, guardado y borrado.
- reportes.py: crea informes A4 con ReportLab en memoria.
- resultados_cientificos.py: calcula Accuracy, Precision macro, Recall macro, F1 macro y ponderado; muestra la fuente de cada matriz.
- assets/agrovision_logo.png: isotipo original de hoja y circuito.
- .streamlit/config.toml: tema y límite de subida de 10 MB.

## 8. Pruebas finales
Comprueba inicio, navegación, carga JPG/PNG, cámara, advertencia de confianza, Grad-CAM, cambio de intensidad, PDF, JSON, persistencia de historial, exportación CSV, borrado, resultados científicos y créditos. Toma capturas para el informe académico.

Para restaurar la etapa anterior, detén Streamlit y copia app_fase35.py sobre app.py y .streamlit/config_fase35.toml sobre .streamlit/config.toml. Los archivos del modelo no se modifican.

Limitaciones: Las puntuaciones no están calibradas; superar 80% no confirma un diagnóstico. El 98.48% corresponde al conjunto de prueba PlantVillage. No hay validación de campo. Las pruebas automatizadas comprueban SQLite, PDF y fórmulas; aún debes ejecutar la interfaz con tu modelo real y cámara en tu equipo.
