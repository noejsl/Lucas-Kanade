from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import os

# Ruta de la imagen

carpeta_actual = os.path.dirname(os.path.abspath(__file__))

image_path = os.path.join(
    carpeta_actual,
    "imagenes",
    "Pendulo.jpg"
)

print("Ruta de la imagen:")
print(image_path)

print("\n¿Existe el archivo?:", os.path.exists(image_path))

# Comprobar que existe

if not os.path.exists(image_path):
    print("ERROR: No se encontró la imagen.")
    exit()

# Cargar modelo YOLO

print("\nCargando modelo YOLO...")

model = YOLO("yolo11n.pt")

print("Modelo cargado correctamente.")

# Ejecutar YOLO

print("\nAnalizando imagen...")

results = model(image_path)

# Obtener primer resultado

resultado = results[0]

# Mostrar detecciones

print("\nObjetos detectados:")

if len(resultado.boxes) == 0:

    print("No se detectaron objetos.")

else:

    for i, box in enumerate(resultado.boxes):

        # Clase detectada

        clase_id = int(box.cls[0])

        nombre = model.names[clase_id]

        # Confianza

        confianza = float(box.conf[0])

        # Coordenadas

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        print(
            f"\nObjeto {i + 1}:"
        )

        print(
            f"Clase: {nombre}"
        )

        print(
            f"Confianza: {confianza:.2%}"
        )

        print(
            f"Bounding Box:"
        )

        print(
            f"x1={x1:.1f}, "
            f"y1={y1:.1f}, "
            f"x2={x2:.1f}, "
            f"y2={y2:.1f}"
        )

# Generar imagen con las detecciones

imagen_resultado = resultado.plot()


imagen_resultado = cv2.cvtColor(
    imagen_resultado,
    cv2.COLOR_BGR2RGB
)

# Mostrar imagen

plt.figure(figsize=(14, 9))

plt.imshow(imagen_resultado)

plt.title(
    f"YOLO - {len(resultado.boxes)} objetos detectados"
)

plt.axis("off")

plt.show()