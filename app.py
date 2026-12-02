import streamlit as st
import pickle
import re
import html
import pandas as pd

# Configuración de la página (sin sidebar)
st.set_page_config(
    page_title="Clasificador de Sentimientos - SVM",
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

# Cargar modelo y vectorizador con caché
@st.cache_resource
def cargar_modelo():
    with open("modelo_sentimientos_svm.pkl", "rb") as archivo:
        artefactos = pickle.load(archivo)
    return artefactos["modelo"], artefactos["vectorizer"]

# Encabezado principal
st.title("Clasificador de Sentimientos de Reseñas")
st.markdown("**Autor:** Cristopher Alexander Flores Miranda")
st.write("Modelo entrenado con Support Vector Machine (SVM) y CountVectorizer.")
st.divider()

try:
    modelo_svm, vectorizer = cargar_modelo()
except FileNotFoundError:
    st.error("No se encontró el archivo 'modelo_sentimientos_svm.pkl'. Asegúrate de que esté en la misma carpeta que app.py.")
    st.stop()

# Pestañas para organizar la interfaz sin sidebar
tab1, tab2 = st.tabs(["Predicción Individual", "Predicción por Lotes (CSV)"])

with tab1:
    st.subheader("Analizar una reseña")
    texto_usuario = st.text_area(
        "Escribe o pega la reseña a evaluar:",
        height=130,
        placeholder="Ejemplo: Excelente producto, llegó antes de lo esperado y funciona perfectamente."
    )

    if st.button("Predecir Sentimiento", type="primary"):
        if texto_usuario.strip() == "":
            st.warning("Por favor, ingresa un texto antes de predecir.")
        else:
            texto_limpio = limpiar_texto(texto_usuario)
            if len(texto_limpio) <= 2:
                st.warning("El texto ingresado no contiene suficientes palabras válidas tras la limpieza.")
            else:
                vector_texto = vectorizer.transform([texto_limpio])
                prediccion = modelo_svm.predict(vector_texto)[0]

                st.markdown("### Resultado:")
                if str(prediccion).lower() == "positivo":
                    st.success(f"**Sentimiento detectado:** {prediccion}")
                elif str(prediccion).lower() == "negativo":
                    st.error(f"**Sentimiento detectado:** {prediccion}")
                else:
                    st.info(f"**Sentimiento detectado:** {prediccion}")

                with st.expander("Ver texto preprocesado"):
                    st.code(texto_limpio, language="text")

with tab2:
    st.subheader("Analizar múltiples reseñas desde un archivo CSV")
    archivo_csv = st.file_uploader("Sube un archivo CSV con reseñas", type=["csv"])

    if archivo_csv is not None:
        df_subido = pd.read_csv(archivo_csv)
        st.write("Vista previa de los datos cargados:")
        st.dataframe(df_subido.head(5), use_container_width=True)

        columnas = df_subido.columns.tolist()
        col_texto = st.selectbox("Selecciona la columna que contiene el texto de la reseña:", columnas)

        if st.button("Clasificar Archivo Completo"):
            textos_limpios = df_subido[col_texto].fillna("").apply(limpiar_texto)
            vectores = vectorizer.transform(textos_limpios)
            df_subido["Sentimiento_Predicho"] = modelo_svm.predict(vectores)

            st.success("¡Clasificación completada!")
            st.dataframe(df_subido.head(15), use_container_width=True)

            # Resumen de resultados
            st.markdown("#### Distribución de Sentimientos")
            conteo = df_subido["Sentimiento_Predicho"].value_counts()
            st.bar_chart(conteo)

            # Descarga de resultados
            csv_resultado = df_subido.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Descargar resultados en CSV",
                data=csv_resultado,
                file_name="resultados_sentimientos.csv",
                mime="text/csv"
            )
