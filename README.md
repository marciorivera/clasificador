# Examen – Computación en la Nube (UTH)

**Estudiante:** Marcio Rivera
**Docente:** Ing. Asalia Zavala

## Descripción

Aplicación web que usa un modelo de Machine Learning (CNN) para identificar
objetos en imágenes subidas o tomadas por el usuario (personas, carros,
perros, aviones, barcos, libros, etc.), entrenado con el dataset CIFAR-10.

## Contenido del proyecto

- `entrenamiento_modelo.ipynb` — Notebook para Google Colab que carga el
  dataset CIFAR-10, define y entrena una CNN, y guarda el modelo como
  `modelo_cifar10.keras`.
- `app.py` — Aplicación de Streamlit que carga el modelo entrenado y permite
  subir una imagen o tomar una foto con la cámara para clasificarla.
- `requirements.txt` — Dependencias necesarias para ejecutar la app.

## Cómo usarlo

### 1. Entrenar el modelo (Google Colab)

1. Abre `entrenamiento_modelo.ipynb` en [Google Colab](https://colab.research.google.com/).
2. Ejecuta todas las celdas en orden (Entorno de ejecución → Ejecutar todas).
3. Al finalizar, descarga el archivo `modelo_cifar10.keras` que se genera.

### 2. Ejecutar la app localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

Coloca el archivo `modelo_cifar10.keras` (descargado de Colab) en la misma
carpeta que `app.py` antes de ejecutar la app.

### 3. Desplegar en Streamlit Cloud

1. Sube estos archivos a un repositorio de GitHub (incluyendo el
   `modelo_cifar10.keras` entrenado).
2. Entra a [share.streamlit.io](https://share.streamlit.io) e inicia sesión
   con tu cuenta de GitHub.
3. Crea una nueva app apuntando al repositorio y al archivo `app.py`.
4. Copia la URL pública que Streamlit Cloud genera y entrégala como parte del
   examen.

## Cómo funciona

1. El usuario sube una imagen o toma una foto con la cámara.
2. La imagen se redimensiona a 32x32 píxeles y se normaliza.
3. El modelo CNN predice la clase más probable entre 10 categorías
   (avión, auto, pájaro, gato, ciervo, perro, rana, caballo, barco, camión).
4. La app muestra el objeto identificado junto con el porcentaje de
   confianza y la distribución de probabilidades para todas las clases.

## Entregables

- [ ] URL de la aplicación desplegada en Streamlit Cloud.
- [ ] Código fuente (este repositorio / notebook de Colab).
- [ ] Esta documentación.
- [x] Nombre del estudiante incluido en la interfaz de la app (Marcio Rivera).
