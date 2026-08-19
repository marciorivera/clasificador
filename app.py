"""
Examen - Computacion en la Nube
Universidad Tecnologica de Honduras (UTH)
Docente: Ing. Asalia Zavala

Estudiante: Marcio Rivera

App de Streamlit para clasificar imagenes usando un modelo CNN
entrenado sobre el dataset CIFAR-10.
"""

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# ----------------------------------------------------------------------
# Configuracion general de la pagina
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Clasificador de Imagenes - Marcio Rivera",
    page_icon="🧠",
    layout="centered",
)

CLASES = [
    "avion", "auto", "pajaro", "gato", "ciervo",
    "perro", "rana", "caballo", "barco", "camion",
]

MODELO_PATH = "modelo_cifar10.keras"


@st.cache_resource
def cargar_modelo():
    """Carga el modelo entrenado una sola vez y lo mantiene en cache."""
    return tf.keras.models.load_model(MODELO_PATH)


def preprocesar_imagen(imagen: Image.Image) -> np.ndarray:
    """Redimensiona y normaliza la imagen para que coincida con la entrada
    esperada por el modelo (32x32x3, valores entre 0 y 1)."""
    imagen = imagen.convert("RGB").resize((32, 32))
    arreglo = np.array(imagen).astype("float32") / 255.0
    return np.expand_dims(arreglo, axis=0)


# ----------------------------------------------------------------------
# Encabezado de la aplicacion
# ----------------------------------------------------------------------
st.title("🧠 Clasificador de Imagenes con IA")
st.markdown("**Examen - Computación en la Nube · UTH**")
st.markdown("Desarrollado por: **Marcio Rivera**")
st.markdown(
    "Sube una imagen o toma una foto con tu cámara y el modelo identificará "
    "el objeto principal (persona, carro, perro, avión, barco, libro, etc.)."
)
st.divider()

# ----------------------------------------------------------------------
# Entrada de imagen: subir archivo o tomar foto
# ----------------------------------------------------------------------
tab_subir, tab_camara = st.tabs(["📁 Subir imagen", "📷 Tomar foto"])

imagen_entrada = None

with tab_subir:
    archivo = st.file_uploader(
        "Selecciona una imagen (jpg, png)", type=["jpg", "jpeg", "png"]
    )
    if archivo is not None:
        imagen_entrada = Image.open(archivo)

with tab_camara:
    foto = st.camera_input("Toma una foto")
    if foto is not None:
        imagen_entrada = Image.open(foto)

# ----------------------------------------------------------------------
# Prediccion
# ----------------------------------------------------------------------
if imagen_entrada is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.image(imagen_entrada, caption="Imagen ingresada", use_container_width=True)

    with st.spinner("Analizando imagen..."):
        try:
            modelo = cargar_modelo()
            entrada = preprocesar_imagen(imagen_entrada)
            predicciones = modelo.predict(entrada, verbose=0)[0]

            indice_predicho = int(np.argmax(predicciones))
            clase_predicha = CLASES[indice_predicho]
            confianza = float(np.max(predicciones))

            with col2:
                st.success(f"**Predicción:** {clase_predicha.capitalize()}")
                st.metric("Confianza", f"{confianza * 100:.1f}%")

            st.subheader("Distribución de probabilidades")
            st.bar_chart(
                {clase: float(prob) for clase, prob in zip(CLASES, predicciones)}
            )

        except Exception as error:
            st.error(
                "No se pudo cargar o ejecutar el modelo. Verifica que el "
                f"archivo '{MODELO_PATH}' esté en la misma carpeta que esta app."
            )
            st.exception(error)
else:
    st.info("Sube una imagen o toma una foto para comenzar.")

st.divider()
st.caption(
    "Modelo CNN entrenado con el dataset CIFAR-10 (10 clases) · "
    "Proyecto académico de Marcio Rivera para UTH."
)
