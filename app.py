"""AgroVision AI 2.0: interfaz, reconocimiento, XAI, historial y reportes."""
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import streamlit as st

from historial import Historial
from reportes import generar_pdf
from resultados_cientificos import cargar_matrices, calcular, DATOS_ENTRENAMIENTO, CLASES

BASE = Path(__file__).resolve().parent
LOGO = BASE / "assets" / "agrovision_logo.png"
RESULTS = BASE / "results"
CONFIG = BASE / "models" / "configuracion_final.json"
MODEL = BASE / "models" / "agrovision_final.keras"

st.set_page_config(page_title="AgroVision AI", page_icon=str(LOGO) if LOGO.exists() else "🌱",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2.1rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {background: #E4ECE2; border-right: 1px solid #D3DED1;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding: .25rem 0;}
[data-testid="stMetric"] {background: white; border: 1px solid #DCE5D8;
    border-radius: 16px; padding: 16px 18px;}
[data-testid="stMetricValue"] {color: #315E46; font-size: 1.85rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color: #DCE5D8;}
.hero {background: #DCEBDD; border:1px solid #C5DBC6; border-radius:22px;
      padding: 34px 36px; margin-bottom: 20px;}
.hero h1 {color: #274C39; margin:0; font-size: clamp(2rem, 4vw, 3rem);
          line-height:1.10; letter-spacing:-.04em;}
.hero p {color:#466052; max-width: 720px; margin: .8rem 0 0; font-size:1.08rem;}
.eyebrow {font-size:.76rem; text-transform:uppercase; letter-spacing:.13em;
          color:#466052; font-weight:700; margin-bottom: .75rem;}
.lead {font-size:1.02rem; color:#466052;}
.pill {display:inline-block; background:#DDE9D9; color:#315E46; border-radius:99px;
       padding: 5px 12px; font-size:.83rem;}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
    background:#315E46; color:white; border-color:#315E46; border-radius:10px;}
.footer {font-size:.81rem; color:#526C5A; text-align:center; margin-top:1rem;}
</style>
""", unsafe_allow_html=True)

DESCRIPCIONES = {
    "Tizón temprano": {
        "agente":"Alternaria solani (principal agente asociado)",
        "descripcion":"Enfermedad foliar fúngica que puede causar pérdida prematura del follaje.",
        "sintomas":"Lesiones marrones con posibles anillos concéntricos, bordes amarillentos y manchas que suelen aumentar de tamaño.",
        "recomendacion":"Documentar el avance, revisar hojas cercanas, evitar humedad foliar prolongada cuando sea posible y consultar a un especialista para confirmar el manejo.",
        "color":"#DCC099", "imagen":"temprano.jpg",
    },
    "Tizón tardío": {
        "agente":"Phytophthora infestans (oomiceto)",
        "descripcion":"Enfermedad que puede afectar rápidamente el follaje y, en condiciones favorables, otras partes de la planta.",
        "sintomas":"Lesiones irregulares oscuras o de aspecto húmedo, con necrosis; en ambientes húmedos puede observarse crecimiento blanquecino.",
        "recomendacion":"Evitar mover material vegetal sospechoso, documentar síntomas y solicitar una evaluación fitosanitaria oportuna.",
        "color":"#D6A3A3", "imagen":"tardio.jpg",
    },
    "Hoja saludable": {
        "agente":"Sin síntomas visibles de las dos enfermedades objetivo",
        "descripcion":"Clase del conjunto de imágenes que no presenta los síntomas etiquetados como tizón temprano o tardío.",
        "sintomas":"Coloración y textura sin lesiones típicas visibles de las dos enfermedades objetivo; esto no descarta otras afecciones.",
        "recomendacion":"Continuar el monitoreo periódico de las plantas y consultar ante cambios de color, manchas o marchitez.",
        "color":"#96BEA4", "imagen":"saludable.jpg",
    },
}

PAGINAS = ["Inicio", "Analizar fotografía", "Historial", "Resultados científicos",
           "Enfermedades", "Acerca del proyecto"]
ICONOS = ["🏡","🔎","🗂️","📊","🍃","📚"]
COLORES = ["#D6B483","#D49B9B","#83B398"]

@st.cache_resource
def cargar_motor():
    # Importación diferida: los paneles de investigación pueden abrir sin cargar TF.
    from predictor import AgroVisionPredictor
    from gradcam import AgroVisionGradCAM
    p = AgroVisionPredictor()
    return p, AgroVisionGradCAM(p)

@st.cache_resource
def cargar_historial():
    return Historial()

def config():
    if not CONFIG.is_file():
        return {}
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

cfg = config()
accuracy = float(cfg.get("accuracy_test", 323/328))
f1_macro = float(cfg.get("f1_macro", 0.9773599703))
umbral = float(cfg.get("umbral_confianza", .80))

def png(arreglo):
    a = np.clip(np.asarray(arreglo),0,1)
    img = Image.fromarray(np.rint(a*255).astype(np.uint8))
    b = BytesIO()
    img.save(b,format="PNG")
    return b.getvalue()

def abrir_bytes(data):
    with Image.open(BytesIO(data)) as img:
        if img.width * img.height > 20_000_000:
            raise ValueError("La imagen supera 20 megapíxeles; redimensiónala antes.")
        img.load()
        return ImageOps.exif_transpose(img).convert("RGB")

def etiqueta_visible(nombre):
    return {"Tizon temprano":"Tizón temprano", "Tizon tardio":"Tizón tardío"}.get(nombre,nombre)

def nombre_seguro(nombre):
    return str(nombre).replace("\\","/").rsplit("/",1)[-1][:120]

def ir(pagina):
    st.session_state["navegacion"] = pagina

def cabecera(titulo, subtitulo):
    st.title(titulo)
    st.markdown(f'<p class="lead">{subtitulo}</p>', unsafe_allow_html=True)

def info_modelo():
    a,b,c,d = st.columns(4)
    a.metric("Imágenes", "2 152")
    b.metric("Exactitud de prueba", f"{accuracy*100:.2f}%")
    c.metric("F1 macro de prueba", f"{f1_macro*100:.2f}%")
    d.metric("Categorías", "3")

def descargas(r, clave):
    try:
        pdf = generar_pdf(r)
        a,b = st.columns(2)
        a.download_button("Descargar reporte PDF", pdf,
                          file_name=f"AgroVision_{r['id'][:8]}.pdf",
                          mime="application/pdf", key=f"pdf_{clave}", type="primary")
        texto = {k:r[k] for k in ("id","fecha","archivo","origen","modelo","resultado")}
        b.download_button("Descargar datos JSON", json.dumps(texto,ensure_ascii=False,indent=2),
                          file_name=f"AgroVision_{r['id'][:8]}.json",
                          mime="application/json", key=f"json_{clave}")
    except Exception as e:
        st.error(f"No se pudo preparar el reporte: {e}")

def mostrar_analisis(r, clave, ajustar=True):
    resultado = r["resultado"]
    izquierda,derecha = st.columns([1,1.25], gap="large")
    with izquierda:
        with st.container(border=True):
            st.image(r["original"], caption="Imagen procesada · 224 × 224", width=300)
    with derecha:
        with st.container(border=True):
            st.caption("CATEGORÍA DE MAYOR PUNTUACIÓN")
            st.subheader(etiqueta_visible(resultado["clase"]))
            st.metric("Confianza del modelo", f"{resultado['confianza']*100:.2f}%")
            if resultado["aceptada"]:
                st.success("Supera el umbral de confianza. Resultado orientativo.")
            else:
                st.warning("Resultado no concluyente. Prueba otra fotografía y consulta a un especialista.")
            st.caption(f"Umbral configurado: {umbral*100:.0f}% · puntuación no calibrada.")
            for nombre,valor in resultado["probabilidades"].items():
                st.write(f"**{etiqueta_visible(nombre)}** — {valor*100:.2f}%")
                st.progress(float(np.clip(valor,0,1)))
    st.subheader("Inteligencia artificial explicable")
    intensidad = st.slider("Intensidad de superposición", .10,.80,.40,.05,
                           key=f"intensidad_{clave}") if ajustar else .40
    original = np.asarray(Image.open(BytesIO(r["original"])).convert("RGB"),dtype=np.float32)/255
    mapa = np.asarray(Image.open(BytesIO(r["mapa"])).convert("RGB"),dtype=np.float32)/255
    overlay = png((1-intensidad)*original+intensidad*mapa) if ajustar else r["superposicion"]
    a,b,c = st.columns(3)
    a.image(r["original"],caption="Imagen procesada")
    b.image(r["mapa"],caption="Mapa Grad-CAM")
    c.image(overlay,caption="Superposición")
    st.caption("Azul: menor contribución positiva estimada; rojo: mayor. No mide gravedad de la enfermedad.")
    # Se conserva en SQLite la superposición fija del 40%; el PDF actual refleja el control visual.
    reporte = dict(r, superposicion=overlay, intensidad=float(intensidad))
    descargas(reporte,clave)
    st.caption("Este sistema solo clasifica tres categorías. No realiza diagnóstico fitosanitario definitivo.")

if "navegacion" not in st.session_state:
    st.session_state["navegacion"] = "Inicio"

with st.sidebar:
    if LOGO.is_file():
        st.image(str(LOGO),width=76)
    st.header("AgroVision AI")
    st.caption("UNAMBA · Inteligencia Artificial")
    st.divider()
    pagina = st.radio("Navegación", PAGINAS, key="navegacion",
                     format_func=lambda p: f"{ICONOS[PAGINAS.index(p)]}  {p}")
    st.divider()
    st.markdown("**MobileNetV2**")
    if MODEL.is_file() and CONFIG.is_file():
        st.caption("Archivos del modelo disponibles")
    else:
        st.warning("Faltan los archivos del modelo en models/")
    st.metric("Exactitud en prueba", f"{accuracy*100:.2f}%")
    st.caption("PlantVillage · 328 imágenes de prueba")
    st.caption("Versión 2.0 · Proyecto académico")

if pagina == "Inicio":
    st.markdown("""
      <div class="hero">
        <div class="eyebrow">Visión artificial · Cultivo de papa</div>
        <h1>Reconoce síntomas foliares<br>con inteligencia artificial.</h1>
        <p>Clasifica fotografías de hojas de papa, analiza las regiones relevantes
        y guarda reportes de tus observaciones.</p>
      </div>
    """, unsafe_allow_html=True)
    st.button("Analizar una fotografía", type="primary", on_click=ir, args=("Analizar fotografía",))
    info_modelo()
    st.subheader("Categorías de reconocimiento")
    for col,(nombre,d) in zip(st.columns(3),DESCRIPCIONES.items()):
        with col:
            with st.container(border=True):
                ruta = BASE / "assets" / "muestras" / d["imagen"]
                if ruta.is_file():
                    st.image(str(ruta), use_container_width=True)
                st.markdown(f"#### {nombre}")
                st.caption(d["agente"])
                st.write(d["sintomas"])
    st.info("La exactitud se calculó en PlantVillage, no en cultivos de campo. "
            "Para una evaluación en condiciones reales se requieren imágenes etiquetadas externamente.")

elif pagina == "Analizar fotografía":
    cabecera("Analizar fotografía","Carga una imagen o toma una fotografía de una hoja de papa.")
    fuente = st.radio("Origen", ["Archivo", "Cámara"], horizontal=True)
    if fuente == "Archivo":
        archivo = st.file_uploader("Fotografía de una hoja", type=["jpg","jpeg","png","webp"])
    else:
        archivo = st.camera_input("Capturar fotografía")
        st.caption("Autoriza el acceso a la cámara de tu navegador. No se transmite a servicios externos.")
    if archivo is None:
        st.info("Selecciona una fotografía para comenzar.")
    else:
        datos = archivo.getvalue()
        clave_foto = sha256(datos).hexdigest() + ":" + fuente
        try:
            foto = abrir_bytes(datos)
        except Exception as e:
            st.error(f"No se pudo abrir la fotografía: {e}")
            st.stop()
        a,b = st.columns([1,1.4], gap="large")
        with a:
            st.image(foto,caption="Vista previa",width=260)
        with b:
            guardar = st.checkbox("Guardar análisis en el historial local", value=True)
            st.caption("Se guardarán las imágenes procesadas, los mapas y las predicciones en SQLite. "
                       "Desmarca para analizar sin guardar.")
            ejecutar = st.button("Analizar imagen",type="primary")
        if ejecutar:
            # Elimina resultados de una tentativa anterior si el análisis nuevo falla.
            st.session_state.pop("analisis_actual",None)
            try:
                with st.spinner("Analizando fotografía y generando Grad-CAM..."):
                    predictor,gradcam = cargar_motor()
                    analisis = gradcam.analizar(foto, intensidad=.40)
                    r = {
                        "id": uuid4().hex,
                        "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "archivo": nombre_seguro(archivo.name),
                        "origen": fuente,
                        "modelo": predictor.informacion_modelo()["arquitectura"],
                        "resultado": analisis["resultado"],
                        "original": png(analisis["original"]),
                        "mapa": png(analisis["mapa_rgb"]),
                        "superposicion": png(analisis["superposicion"]),
                    }
                st.session_state["analisis_actual"] = {"clave":clave_foto,"registro":r,"guardado":False}
                if guardar:
                    try:
                        cargar_historial().guardar(r)
                        st.session_state["analisis_actual"]["guardado"] = True
                    except Exception as e:
                        st.warning(f"Análisis realizado, pero no se pudo guardar: {e}")
            except Exception as e:
                st.error(f"No se pudo analizar la fotografía: {e}")
        actual = st.session_state.get("analisis_actual")
        if actual and actual["clave"] == clave_foto:
            r = actual["registro"]
            st.divider()
            if actual["guardado"]:
                st.caption("Registro guardado en el historial local.")
            else:
                if st.button("Guardar este resultado en el historial"):
                    try:
                        cargar_historial().guardar(r)
                        st.session_state["analisis_actual"]["guardado"] = True
                        st.rerun()
                    except Exception as e:
                        st.error(f"No se pudo guardar: {e}")
            mostrar_analisis(r, r["id"])

elif pagina == "Historial":
    cabecera("Historial de análisis","Consulta los registros guardados en esta computadora.")
    try:
        db = cargar_historial()
        df = db.listar()
    except Exception as e:
        st.error(f"No se pudo abrir el historial: {e}")
        st.stop()
    if df.empty:
        st.info("Todavía no hay análisis guardados. Realiza uno desde Analizar fotografía.")
    else:
        total = len(df)
        aceptados = (df["estado"] == "Prediccion aceptada").sum()
        a,b,c = st.columns(3)
        a.metric("Registros",total)
        b.metric("Superan el umbral",int(aceptados))
        c.metric("No concluyentes",total-int(aceptados))
        filtro = st.selectbox("Filtrar por categoría",["Todas"]+list(df["clase"].unique()),
                             format_func=etiqueta_visible)
        tabla = df if filtro == "Todas" else df[df["clase"]==filtro]
        st.dataframe(tabla.drop(columns=["id"]),hide_index=True,use_container_width=True)
        exportable = tabla.copy()
        exportable["archivo"] = exportable["archivo"].map(lambda x: "\u0027"+x if x.startswith(("=", "+", "-", "@", "\t", "\r")) else x)
        st.download_button("Exportar historial CSV",exportable.to_csv(index=False).encode("utf-8-sig"),
                           file_name="historial_agrovision.csv",mime="text/csv")
        opciones = tabla.set_index("id")
        seleccion = st.selectbox("Abrir un análisis",opciones.index.tolist(),
                     format_func=lambda i: f"{opciones.loc[i,'fecha']} · {opciones.loc[i,'archivo']} · {i[:6]}")
        registro = db.obtener(seleccion)
        if registro:
            mostrar_analisis(registro,"hist_"+seleccion,ajustar=False)
            with st.expander("Eliminar registro"):
                confirmacion = st.checkbox("Confirmo que deseo eliminar este registro local",key="borrar_"+seleccion)
                if st.button("Eliminar definitivamente",disabled=not confirmacion,key="eliminar_"+seleccion):
                    db.eliminar(seleccion)
                    actual = st.session_state.get("analisis_actual")
                    if actual and actual["registro"]["id"] == seleccion:
                        st.session_state.pop("analisis_actual",None)
                    st.rerun()
    st.caption("El historial reside en data/agrovision.db. No se sube a la nube automáticamente.")

elif pagina == "Resultados científicos":
    cabecera("Resultados científicos","Evaluación comparativa en el conjunto de prueba de PlantVillage.")
    try:
        matrices, origen = cargar_matrices()
    except Exception as e:
        st.error(str(e))
        st.stop()
    calculos = {nombre:calcular(m) for nombre,m in matrices.items()}
    tabla = pd.DataFrame({nombre:valor[0] for nombre,valor in calculos.items()})
    mobile = matrices["MobileNetV2"]
    a,b,c = st.columns(3)
    a.metric("Exactitud MobileNetV2",f"{tabla.loc['Accuracy','MobileNetV2']:.2f}%")
    b.metric("F1 macro MobileNetV2",f"{tabla.loc['F1 macro','MobileNetV2']:.2f}%")
    c.metric("Aciertos / prueba",f"{int(mobile.trace())} / {mobile.sum()}")
    st.subheader("Comparación de métricas")
    st.dataframe(tabla.round(2),use_container_width=True)
    fig,ax=plt.subplots(figsize=(10,4.3))
    tabla.plot(kind="bar",ax=ax,color=["#B7A6D7","#79A98B"],width=.72)
    ax.set_ylim(0,110); ax.set_ylabel("Rendimiento (%)")
    ax.tick_params(axis="x",rotation=12); ax.legend(loc="lower right")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.16)
    for barras in ax.containers:
        ax.bar_label(barras,fmt="%.2f",padding=3,fontsize=8)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.subheader("Matrices de confusión")
    for col,(nombre,m) in zip(st.columns(2),matrices.items()):
        with col:
            fig,ax=plt.subplots(figsize=(5,4))
            ax.imshow(m,cmap="Greens",vmin=0,vmax=152)
            ax.set_title(nombre); ax.set_xticks(range(3),CLASES,rotation=25,ha="right")
            ax.set_yticks(range(3),CLASES); ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real")
            for i in range(3):
                for j in range(3):
                    ax.text(j,i,str(m[i,j]),ha="center",va="center",
                            color="white" if m[i,j]>76 else "#233D31",fontsize=13)
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption(origen[nombre])
    st.subheader("Desempeño por categoría")
    modelo_elegido=st.selectbox("Modelo",list(matrices))
    st.dataframe(calculos[modelo_elegido][1].round(2),hide_index=True,use_container_width=True)
    st.subheader("Entrenamiento y eficiencia")
    st.dataframe(DATOS_ENTRENAMIENTO,hide_index=True,use_container_width=True)
    st.caption("Tiempos y tamaños registrados en el experimento original; el tiempo total depende de las épocas ejecutadas.")
    st.subheader("Curvas de aprendizaje")
    disponibles = False
    for col,archivo in zip(st.columns(2),["curvas_entrenamiento_cnn.png","curvas_entrenamiento_mobilenet.png"]):
        ruta = RESULTS / archivo
        if ruta.is_file():
            col.image(str(ruta),use_container_width=True)
            disponibles = True
    if not disponibles:
        st.info("Copia los gráficos originales de Colab a results/ para visualizar las curvas reales.")
    st.download_button("Exportar métricas CSV",tabla.to_csv().encode("utf-8-sig"),
                       file_name="metricas_agrovision.csv",mime="text/csv")
    st.info("El conjunto de prueba contiene 328 fotografías de 82 grupos de hojas. "
            "La diferencia observada de F1 macro no demuestra por sí sola significancia estadística.")

elif pagina == "Enfermedades":
    cabecera("Enfermedades y categorías","Conoce las clases utilizadas para entrenar el modelo.")
    for nombre,d in DESCRIPCIONES.items():
        with st.container(border=True):
            ruta = BASE/"assets"/"muestras"/d["imagen"]
            if ruta.is_file():
                iz,contenido=st.columns([1,2.5])
                iz.image(str(ruta),caption="Muestra de PlantVillage",use_container_width=True)
            else:
                contenido=st.container()
            with contenido:
                st.subheader(nombre)
                st.caption(d["agente"])
                st.write(d["descripcion"])
                st.markdown("**Síntomas observables**")
                st.write(d["sintomas"])
                st.markdown("**Recomendaciones generales**")
                st.write(d["recomendacion"])
    st.caption("Fuentes fitosanitarias: [UC IPM — tizón temprano](https://ipm.ucanr.edu/agriculture/potato/early-blight/) · [UC IPM — tizón tardío](https://ipm.ucanr.edu/agriculture/potato/late-blight/).")
    st.warning("La aplicación no detecta otras especies o enfermedades. "
               "Las recomendaciones no sustituyen la asesoría agronómica.")
elif pagina == "Acerca del proyecto":
    cabecera("Acerca del proyecto","Experimento académico de visión artificial e inteligencia artificial explicable.")
    with st.container(border=True):
        if LOGO.is_file(): st.image(str(LOGO),width=90)
        st.subheader("Detección y clasificación de enfermedades foliares en cultivos de papa mediante redes neuronales convolucionales y procesamiento de imágenes digitales")
        st.write("**Autora:** Rubí Florelia Damián Ochoa")
        st.write("**Universidad:** Universidad Nacional Micaela Bastidas de Apurímac")
        st.write("**Escuela Profesional:** Ingeniería Informática y Sistemas")
        st.write("**Curso:** Inteligencia Artificial · 2026")
    st.subheader("Diseño experimental")
    st.dataframe(pd.DataFrame({"Conjunto":["Entrenamiento","Validación","Prueba"],
                               "Imágenes":[1504,320,328],"Grupos de hojas":[376,80,82]}),
                 hide_index=True,use_container_width=True)
    st.write("PlantVillage · 2 152 imágenes RGB · 3 clases · partición por grupos de hojas. "
             "Se compararon una CNN personalizada y MobileNetV2 preentrenada en ImageNet. "
             "El modelo seleccionado incorpora el preprocesamiento internamente.")
    st.subheader("Referencias y procedencia")
    st.markdown("- [PlantVillage — repositorio original](https://github.com/spMohanty/PlantVillage-Dataset)\n"
                "- [Mohanty et al. (2016). Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419)\n"
                "- [Sandler et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)\n"
                "- [Selvaraju et al. (2017). Grad-CAM](https://arxiv.org/abs/1610.02391)")
    st.subheader("Limitaciones")
    st.write("El modelo fue evaluado en imágenes de PlantVillage, no en cultivos reales de Apurímac. "
             "El umbral de confianza del 80% es una regla heurística. Grad-CAM muestra contribuciones "
             "espaciales estimadas; no valida la presencia de lesiones ni un diagnóstico.")
st.markdown('<div class="footer">AgroVision AI · Rubí Florelia Damián Ochoa · EPIIS / UNAMBA · 2026</div>',
            unsafe_allow_html=True)
