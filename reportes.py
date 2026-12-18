"""Genera un PDF en memoria a partir del análisis actual o guardado."""
from io import BytesIO
from html import escape
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

VERDE = colors.HexColor("#315E46")
CLARO = colors.HexColor("#E4ECE2")
LOGO = Path(__file__).resolve().parent / "assets" / "agrovision_logo.png"

def generar_pdf(r):
    salida = BytesIO()
    doc = SimpleDocTemplate(salida, pagesize=A4, rightMargin=38,
                            leftMargin=38, topMargin=32, bottomMargin=34,
                            title="AgroVision AI - Reporte de análisis")
    estilos = getSampleStyleSheet()
    estilos.add(ParagraphStyle(name="AgroTitulo", fontName="Helvetica-Bold",
                    fontSize=22, leading=26, textColor=VERDE, spaceAfter=8))
    estilos.add(ParagraphStyle(name="AgroTexto", fontName="Helvetica",
                    fontSize=10, leading=14, textColor=colors.HexColor("#233D31")))
    estilos.add(ParagraphStyle(name="AgroPie", fontName="Helvetica",
                    fontSize=9, leading=12, textColor=colors.HexColor("#466052")))
    estilos.add(ParagraphStyle(name="AgroCentro", parent=estilos["AgroPie"],
                    alignment=TA_CENTER))
    def p(t, estilo="AgroTexto"):
        return Paragraph(t, estilos[estilo])
    def esc(s):
        return escape(str(s))
    resultado = r["resultado"]
    titulo = [p("AgroVision AI", "AgroTitulo"),
              p("Reporte de reconocimiento foliar · MobileNetV2")]
    if LOGO.exists():
        encabezado = Table([[Image(str(LOGO), width=54, height=54), titulo]],
                          colWidths=[68, 440])
        encabezado.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "MIDDLE")]))
        historia = [encabezado]
    else:
        historia = titulo
    historia += [Spacer(1, 12),
        p(f"<b>Fecha:</b> {esc(r['fecha'])}"),
        p(f"<b>Archivo:</b> {esc(r['archivo'])}"),
        p(f"<b>Origen:</b> {esc(r['origen'])}"),
        p(f"<b>Identificador:</b> {esc(r['id'])}"),
        Spacer(1, 10)]
    resumen = Table([
        [p("<b>Categoría de mayor puntuación</b>"), p("<b>Confianza del modelo</b>")],
        [p(esc(resultado["clase"].replace("Tizon", "Tizón").replace("tardio", "tardío"))), p(f"{resultado['confianza']*100:.2f}%")],
        [p("<b>Estado</b>"), p(esc(resultado["estado"]))],
    ], colWidths=[260, 250])
    resumen.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), CLARO),
        ("BACKGROUND", (0,2), (-1,2), CLARO),
        ("BOX", (0,0), (-1,-1), .6, colors.HexColor("#BDCEBE")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("TOPPADDING",(0,0),(-1,-1),8),
        ("BOTTOMPADDING",(0,0),(-1,-1),8),
    ]))
    historia += [resumen, Spacer(1, 12), p("<b>Probabilidades por categoría</b>")]
    datos = [[p("<b>Categoría</b>"), p("<b>Puntuación (%)</b>")]]
    for nombre, valor in resultado["probabilidades"].items():
        datos.append([p(esc(nombre.replace("Tizon", "Tizón").replace("tardio", "tardío"))), p(f"{float(valor)*100:.2f}%")])
    tabla = Table(datos, colWidths=[340, 170])
    tabla.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),CLARO),
        ("LINEBELOW",(0,0),(-1,-1),.3,colors.HexColor("#BDCEBE")),
        ("TOPPADDING",(0,0),(-1,-1),5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    historia += [tabla, Spacer(1,12), p(f"<b>Explicabilidad del modelo (Grad-CAM)</b> · Superposición: {r.get('intensidad', .40)*100:.0f}%"), Spacer(1,6)]
    imagenes = [Image(BytesIO(r[k]), width=154, height=154)
                for k in ("original","mapa","superposicion")]
    panel = Table([imagenes, [p(t,"AgroCentro") for t in
                         ("Imagen procesada","Mapa de calor","Superposición")]],
                   colWidths=[170]*3)
    panel.setStyle(TableStyle([("ALIGN",(0,0),(-1,-1),"CENTER"),
                               ("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
    historia += [panel, Spacer(1,10),
        p("Las zonas cálidas indican contribución positiva estimada a la clase predicha. "
          "No representan gravedad ni delimitan lesiones con certeza.", "AgroPie"),
        Spacer(1,7),
        p("<b>Advertencia:</b> resultado orientativo. El modelo solo distingue tres clases; "
          "una puntuación elevada no confirma una enfermedad. El umbral del 80% es heurístico "
          "y el rendimiento de laboratorio no garantiza el rendimiento en campo.", "AgroPie"),
        Spacer(1,10),
        p("Rubí Florelia Damián Ochoa · Ingeniería Informática y Sistemas · "
          "Universidad Nacional Micaela Bastidas de Apurímac · Inteligencia Artificial, 2026.", "AgroPie")]
    doc.build(historia)
    return salida.getvalue()
