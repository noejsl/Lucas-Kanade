# Lucas-Kanade: seguimiento de un péndulo simple con flujo óptico

Proyecto en Python que aplica el algoritmo de flujo óptico **Lucas-Kanade** (OpenCV) para rastrear el movimiento de un péndulo simple en video, medir su posición y velocidad, y evaluar el **error del rastreo** a distintos ángulos iniciales. Incluye también un script de detección de objetos con **YOLO** sobre una imagen del péndulo.

> Proyecto desarrollado en la Facultad de Ciencias Físico Matemáticas (FCFM), UANL.

---

## Contenido

- [¿Qué hace?](#qué-hace)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Uso](#uso)
- [¿Cómo funciona?](#cómo-funciona)
- [Resultados](#resultados)
- [Solución de problemas](#solución-de-problemas)
- [Autor](#autor)

---

## ¿Qué hace?

1. **Rastrea un punto** del péndulo cuadro a cuadro usando el método Lucas-Kanade piramidal de OpenCV (`cv2.calcOpticalFlowPyrLK`).
2. **Calcula magnitudes de movimiento**: posición (x, y), desplazamiento (u, v), magnitud, velocidad y distancia recorrida, en píxeles (y en unidades reales cuando se calibra la escala).
3. **Evalúa el error del rastreo** (por ejemplo con la verificación *forward-backward*) y lo compara entre videos con distinto ángulo inicial.
4. **Genera gráficas y resultados** que se guardan en las carpetas `resultados/` y `resultados_lk/`.
5. **Detecta objetos con YOLO** (`yolo11n.pt`) sobre una imagen del péndulo para localizarlo.

## Estructura del repositorio

```
Lucas-Kanade/
├── Lukas-Kanade.py          # Script principal: rastreo con Lucas-Kanade
├── YOLO.py                  # Detección de objetos con YOLO sobre una imagen
├── puntos_iniciales.json    # Puntos iniciales a rastrear
├── yolo11n.pt               # Pesos del modelo YOLO11 nano
├── Videos/                  # Videos de péndulos reales
├── Simulador_1/             # Videos del simulador (serie 1)
├── Simulador_2/             # Videos del simulador (serie 2, ángulos de 50° a 90°)
├── imagenes/                # Imágenes de entrada (p. ej. Pendulo.jpg)
├── Errores/                 # Salidas y análisis del error de rastreo
├── resultados/              # Gráficas y datos generados
├── resultados_lk/           # Resultados específicos de Lucas-Kanade
└── .vscode/                 # Configuración del editor
```

## Requisitos

- Python 3.9 o superior
- Librerías:
  - `opencv-python`
  - `numpy`
  - `matplotlib`
  - `ultralytics` (solo para `YOLO.py`)

## Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/noejsl/Lucas-Kanade.git
cd Lucas-Kanade

# 2. (Opcional) Crear un entorno virtual
python -m venv venv
source venv/bin/activate      # En Windows: venv\Scripts\activate

# 3. Instalar dependencias
pip install opencv-python numpy matplotlib ultralytics
```

## Uso

### Rastreo con Lucas-Kanade

```bash
python Lukas-Kanade.py
```

El script abre el video configurado, rastrea el punto inicial (definido en `puntos_iniciales.json` o seleccionado con clic) y al terminar muestra y guarda las gráficas de posición, velocidad y error.

Para analizar otro video, cambia la ruta del archivo al inicio del script (por ejemplo, un video de `Videos/` o de `Simulador_2/`).

### Detección con YOLO

```bash
python YOLO.py
```

Carga `yolo11n.pt`, analiza `imagenes/Pendulo.jpg`, imprime en consola cada objeto detectado (clase, confianza y *bounding box*) y muestra la imagen con las detecciones dibujadas.

## ¿Cómo funciona?

**Lucas-Kanade** es un método de flujo óptico disperso que estima el desplazamiento de un punto entre dos cuadros consecutivos. Se basa en tres supuestos:

1. **Brillo constante:** la intensidad de un punto no cambia entre cuadros.
2. **Movimiento pequeño:** el punto se desplaza poco de un cuadro al siguiente.
3. **Coherencia espacial:** los píxeles vecinos se mueven de forma similar.

Con ellos se plantea, para una ventana alrededor del punto, el sistema de mínimos cuadrados

```
[Σ Ix²    Σ IxIy] [u]     [Σ IxIt]
[Σ IxIy   Σ Iy² ] [v] = - [Σ IyIt]
```

donde `Ix`, `Iy` son los gradientes espaciales, `It` el gradiente temporal y `(u, v)` el flujo óptico. La versión **piramidal** de OpenCV permite manejar movimientos más grandes procesando la imagen a varias escalas.

**Error forward-backward:** se rastrea el punto hacia adelante (cuadro *t* → *t+1*) y luego hacia atrás (*t+1* → *t*). La distancia entre el punto original y el que se recupera mide qué tan confiable fue el rastreo.

## Resultados

Los videos del simulador (`Simulador_2/`) corresponden a un péndulo simple con ángulo inicial de **50° a 90°** (de 5 en 5). Con la evaluación de error, Lucas-Kanade rastreó los 9 videos al 100 % y el error *forward-backward* crece con el ángulo inicial: de una media de aproximadamente **0.013 px a 50°** a **0.078 px a 90°**.

Las gráficas y tablas completas se encuentran en las carpetas `resultados/`, `resultados_lk/` y `Errores/`.

## Solución de problemas

| Problema | Posible solución |
|---|---|
| Lucas-Kanade pierde el punto | Aumenta `winSize` o `maxLevel`, o elige un punto inicial con más textura/contraste. |
| `No se encontró el video` | Verifica que la ruta del video sea relativa a la carpeta del script. |
| `ModuleNotFoundError: ultralytics` | Ejecuta `pip install ultralytics`. |
| Las gráficas no aparecen | Revisa que tengas un backend gráfico de `matplotlib` disponible. |

## Autor

**Noé de Jesús Salazar Lara**
Licenciatura en Ciencias Computacionales, FCFM – UANL
GitHub: [@noejsl](https://github.com/noejsl)
