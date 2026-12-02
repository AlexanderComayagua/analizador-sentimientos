import streamlit as st
import joblib
import re
import html
import pandas as pd

# Configuración de la página (sin sidebar)
st.set_page_config(
    page_title="Clasificador de Sentimientos - NLP",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Ocultar por completo el menú de la barra lateral por CSS
st.markdown(
    """
    <style>
        [data-testid="collapsedControl"] {display: none;}
        section[data-testid="stSidebar"] {display: none;}
    </style>
    """,
    unsafe_allow_html=True
)

# Función de limpieza idéntica a la del entrenamiento
def limpiar_texto(texto):
    texto = html.unescape(str(texto)).lower()
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"http\S+|www\S+", " ", texto)
    texto = re.sub(r"[^a-záéíóúñü0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

# Cargar modelo y vectorizador con caché desde joblib
@st.cache_resource
def cargar_modelo():
    artefactos = joblib.load("modelo_sentimientos.joblib")
    # Soporta tanto diccionario {"modelo": ..., "vectorizer": ...} como Pipeline directo
    if isinstance(artefactos, dict):
        return artefactos["modelo"], artefactos["vectorizer"]
    return artefactos, None

# Encabezado principal
st.title("Clasificador de Sentimientos de Reseñas")
st.markdown("**Autor:** Cristopher Alexander Flores Miranda")
st.write("Servicio web de Procesamiento de Lenguaje Natural (NLP) para clasificación de sentimientos.")
st.divider()

try:
    modelo, vectorizer = cargar_modelo()
except FileNotFoundError:
    st.error("No se encontró el archivo 'modelo_sentimientos.joblib'. Asegúrate de que esté en la raíz del repositorio.")
    st.stop()

# Interfaz principal requerida por la guía
st.subheader("Analizar una reseña")
texto_usuario = st.text_area(
    "Escribe o pega la reseña a evaluar:",
    height=140,
    placeholder="Ejemplo: Excelente producto, llegó muy rápido y la calidad es increíble."
)

if st.button("Analizar Sentimiento", type="primary"):
    if texto_usuario.strip() == "":
        st.warning("Por favor, ingresa una reseña antes de analizar.")
    else:
        texto_limpio = limpiar_texto(texto_usuario)
        if len(texto_limpio) <= 2:
            st.warning("El texto ingresado no contiene suficientes palabras válidas tras la limpieza.")
        else:
            # Vectorización (si viene separado) o entrada directa (si es Pipeline)
            entrada = vectorizer.transform([texto_limpio]) if vectorizer is not None else [texto_limpio]
            prediccion = modelo.predict(entrada)[0]

            # Cálculo de porcentaje de confianza
            confianza = None
            if hasattr(modelo, "predict_proba"):
                probabilidades = modelo.predict_proba(entrada)[0]
                confianza = max(probabilidades) * 100
            elif hasattr(modelo, "decision_function"):
                # Fallback para modelos SVC entrenados sin probability=True
                import numpy as np
                scores = modelo.decision_function(entrada)[0]
                exp_scores = np.exp(scores - np.max(scores))
                probs = exp_scores / exp_scores.sum()
                confianza = max(probs) * 100

            st.markdown("### Resultado del Análisis")
            texto_resultado = f"**Categoría predicha:** {prediccion}"
            if confianza is not None:
                texto_resultado += f" | **Confianza del modelo:** {confianza:.2f}%"

            if str(prediccion).lower() == "positivo":
                st.success(texto_resultado)
            elif str(prediccion).lower() == "negativo":
                st.error(texto_resultado)
            else:
                st.info(texto_resultado)

            with st.expander("Ver texto preprocesado"):
                st.code(texto_limpio, language="text")
