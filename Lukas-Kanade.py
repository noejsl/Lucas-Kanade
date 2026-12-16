"""
Evaluación del error de Lucas-Kanade en péndulos simples (videos 50.mp4 ... 90.mp4).

Qué hace:
  1. Recorre los 9 videos con EXACTAMENTE los mismos parámetros de LK.
  2. Calcula dos errores por frame:
       - Error LK (de OpenCV): diferencia de intensidad entre la ventana del frame
         anterior y la del frame nuevo (niveles de gris, 0-255). Mide qué tan bien
         "se parece" lo rastreado a lo original.
       - Error forward-backward (FB): se rastrea hacia adelante y luego hacia atrás;
         la distancia entre el punto de partida y el punto de regreso es un error
         de POSICIÓN (px y cm), comparable entre videos.
  3. Registra si LK perdió el punto y en qué frame (clave para no comparar
     promedios de rastreos incompletos como si fueran iguales).
  4. Entrega una tabla resumen (pantalla + CSV) y gráficas comparativas.

Uso:
  - Pon este archivo junto a la carpeta Simulador_2.
  - Primera corrida: pide calibrar una vez (2 clicks + cm reales) y hacer click
    en el punto a seguir de cada video. Todo se guarda en puntos_iniciales.json;
    en corridas siguientes ya no pregunta nada. Borra ese archivo para repetirlo.
"""

import os
import sys
import json
import csv

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ======================================================================
# CONFIGURACIÓN
# ======================================================================
CARPETA_VIDEOS = "Simulador_2"
ANGULOS = list(range(50, 95, 5))          # 50, 55, ..., 90

# Si ya conoces la escala (cm por pixel) escríbela; si es None se calibra
# UNA sola vez (en el primer video) y se reutiliza en los demás.
# Esto es válido solo si la cámara/zoom es el mismo en todos los videos.
ESCALA_CM_PX = None

CARPETA_SALIDA = "resultados_lk"
ARCHIVO_PUNTOS = "puntos_iniciales.json"
GUARDAR_GRAFICAS_INDIVIDUALES = True

# Mismos parámetros para TODOS los videos (si no, la comparación no es justa).
# Ventana y pirámide más grandes que (21,21)/3 para tolerar ángulos grandes,
# donde el péndulo se mueve más rápido entre frames.
LK_PARAMS = dict(
    winSize=(31, 31),
    maxLevel=4,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


# ======================================================================
# UTILIDADES: clicks y calibración (con caché en JSON)
# ======================================================================
def cargar_cache(ruta):
    if os.path.exists(ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"escala_cm_px": None, "puntos": {}}


def guardar_cache(ruta, cache):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def calibrar(frame_rgb):
    print("\nCALIBRACIÓN: haz click en los 2 extremos de una distancia conocida")
    plt.figure(figsize=(12, 7))
    plt.imshow(frame_rgb)
    plt.title("CALIBRACIÓN: click en los 2 extremos de una distancia conocida")
    plt.axis("off")
    pts = plt.ginput(2, timeout=0)
    plt.close()

    if len(pts) < 2:
        return None

    (xa, ya), (xb, yb) = pts
    dist_px = float(np.hypot(xb - xa, yb - ya))
    dist_cm = float(input("¿Cuántos cm mide esa distancia en la realidad?: ").replace(",", "."))
    print(f"Distancia de referencia: {dist_px:.2f} px = {dist_cm:.2f} cm")
    return dist_cm / dist_px


def elegir_punto(frame_rgb, angulo):
    plt.figure(figsize=(12, 7))
    plt.imshow(frame_rgb)
    plt.title(f"Video {angulo}°: click sobre el punto que quieres seguir "
              "(usa el mismo criterio en todos los videos)")
    plt.axis("off")
    pt = plt.ginput(1, timeout=0)
    plt.close()

    if len(pt) == 0:
        return None
    return [float(pt[0][0]), float(pt[0][1])]


# ======================================================================
# RASTREO DE UN VIDEO
# ======================================================================
def rastrear(cap, gray0, punto, ancho, alto, fps):
    """
    Devuelve listas por frame (todo en pixeles):
      t, x, y           -> incluyen el frame 0 (posición inicial)
      err_lk, err_fb    -> uno por frame rastreado (frames 1..N)
      frame_perdido     -> None si se rastreó todo el video
    """
    p0 = np.array([[punto]], dtype=np.float32)      # forma (1, 1, 2)
    prev = gray0

    t = [0.0]
    x = [float(punto[0])]
    y = [float(punto[1])]
    err_lk = []
    err_fb = []

    frame_perdido = None
    motivo = ""
    n = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # --- hacia adelante ---
        p1, st, e = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **LK_PARAMS)

        if st[0][0] != 1:
            frame_perdido, motivo = n, "LK no encontró el punto"
            break

        xn, yn = p1[0, 0]
        if not (0 <= xn < ancho and 0 <= yn < alto):
            frame_perdido, motivo = n, "el punto salió de la imagen"
            break

        # --- hacia atrás (error forward-backward) ---
        p_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **LK_PARAMS)
        if st_b[0][0] == 1:
            fb = float(np.hypot(*(p_back[0, 0] - p0[0, 0])))
        else:
            fb = np.nan

        t.append(n / fps)
        x.append(float(xn))
        y.append(float(yn))
        err_lk.append(float(e[0][0]))
        err_fb.append(fb)

        p0 = p1
        prev = gray

    return (np.array(t), np.array(x), np.array(y),
            np.array(err_lk), np.array(err_fb), frame_perdido, motivo)


# ======================================================================
# ESTADÍSTICAS
# ======================================================================
def estadisticas(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(media=np.nan, mediana=np.nan, std=np.nan, p95=np.nan, max=np.nan)
    return dict(media=a.mean(), mediana=np.median(a), std=a.std(),
                p95=np.percentile(a, 95), max=a.max())


def procesar_video(ruta, angulo, cache, ruta_cache, salida):
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        print(f"[{angulo}°] No se pudo abrir: {ruta}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        print(f"[{angulo}°] El video no reporta FPS válidos.")
        cap.release()
        return None

    ret, frame0 = cap.read()
    if not ret:
        print(f"[{angulo}°] No se pudo leer el primer frame.")
        cap.release()
        return None

    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    frame_rgb = cv2.cvtColor(frame0, cv2.COLOR_BGR2RGB)

    # --- escala (una sola vez) ---
    if cache["escala_cm_px"] is None:
        escala = calibrar(frame_rgb)
        if escala is None:
            print("Calibración cancelada.")
            cap.release()
            sys.exit()
        cache["escala_cm_px"] = escala
        guardar_cache(ruta_cache, cache)
    escala = cache["escala_cm_px"]

    # --- punto inicial (se recuerda entre corridas) ---
    clave = str(angulo)
    if clave not in cache["puntos"]:
        punto = elegir_punto(frame_rgb, angulo)
        if punto is None:
            print(f"[{angulo}°] No seleccionaste punto; se omite.")
            cap.release()
            return None
        cache["puntos"][clave] = punto
        guardar_cache(ruta_cache, cache)
    punto = cache["puntos"][clave]

    # --- rastreo ---
    t, x, y, err_lk, err_fb, perdido, motivo = rastrear(cap, gray0, punto, ancho, alto, fps)
    cap.release()

    n_ok = len(err_lk)
    n_esperados = max(total - 1, n_ok, 1)

    # posiciones reales (origen en el punto inicial, Y hacia arriba)
    x_cm = (x - x[0]) * escala
    y_cm = -(y - y[0]) * escala

    # velocidad entre frames consecutivos (px/s)
    if n_ok > 0:
        vel_px = np.hypot(np.diff(x), np.diff(y)) * fps
    else:
        vel_px = np.array([])

    lk = estadisticas(err_lk)
    fb = estadisticas(err_fb)

    # ¿el error LK crece cuando el péndulo va más rápido? (borrosidad por movimiento)
    if n_ok > 2 and np.std(err_lk) > 0 and np.std(vel_px) > 0:
        corr = float(np.corrcoef(err_lk, vel_px)[0, 1])
    else:
        corr = np.nan

    r = dict(
        angulo=angulo,
        fps=fps,
        frames_totales=total,
        frames_rastreados=n_ok,
        pct_rastreado=100.0 * n_ok / n_esperados,
        frame_perdido=perdido if perdido is not None else "",
        motivo_perdida=motivo,
        lk_media=lk["media"], lk_mediana=lk["mediana"], lk_std=lk["std"],
        lk_p95=lk["p95"], lk_max=lk["max"],
        fb_media_px=fb["media"], fb_p95_px=fb["p95"], fb_max_px=fb["max"],
        fb_media_cm=fb["media"] * escala, fb_p95_cm=fb["p95"] * escala,
        vel_max_cm_s=(vel_px.max() * escala) if vel_px.size else np.nan,
        corr_lk_vs_vel=corr,
    )

    datos = dict(t=t, x_cm=x_cm, y_cm=y_cm, err_lk=err_lk, err_fb=err_fb,
                 vel_cm=vel_px * escala)

    estado = "completo" if perdido is None else f"PERDIDO en frame {perdido} ({motivo})"
    print(f"[{angulo}°] {n_ok}/{n_esperados} frames rastreados -> {estado}")

    if GUARDAR_GRAFICAS_INDIVIDUALES:
        graficar_video(angulo, datos, salida)

    return r, datos


# ======================================================================
# GRÁFICAS
# ======================================================================
def graficar_video(angulo, d, salida):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"Péndulo con ángulo inicial {angulo}°", fontsize=14)

    ax[0, 0].plot(d["t"], d["x_cm"], label="X")
    ax[0, 0].plot(d["t"], d["y_cm"], label="Y")
    ax[0, 0].set_title("Posición")
    ax[0, 0].set_xlabel("Tiempo (s)")
    ax[0, 0].set_ylabel("cm")
    ax[0, 0].legend()
    ax[0, 0].grid()

    ax[0, 1].plot(d["x_cm"], d["y_cm"])
    ax[0, 1].set_aspect("equal", adjustable="datalim")
    ax[0, 1].set_title("Trayectoria")
    ax[0, 1].set_xlabel("X (cm)")
    ax[0, 1].set_ylabel("Y (cm)")
    ax[0, 1].grid()

    ax[1, 0].plot(d["t"][1:], d["err_lk"], color="tab:red")
    ax[1, 0].set_title("Error LK (niveles de gris por pixel de ventana)")
    ax[1, 0].set_xlabel("Tiempo (s)")
    ax[1, 0].grid()

    ax[1, 1].plot(d["t"][1:], d["err_fb"], color="tab:purple")
    ax[1, 1].set_title("Error forward-backward (px)")
    ax[1, 1].set_xlabel("Tiempo (s)")
    ax[1, 1].grid()

    plt.tight_layout()
    fig.savefig(os.path.join(salida, f"video_{angulo}.png"), dpi=130)
    plt.close(fig)


def graficar_resumen(resumen, datos_por_angulo, salida):
    angs = [r["angulo"] for r in resumen]
    colores = plt.cm.viridis(np.linspace(0, 1, len(angs)))
    color_de = {a: c for a, c in zip(angs, colores)}

    # 1) Error LK vs tiempo, todos los videos juntos
    fig1, ax = plt.subplots(figsize=(12, 6))
    for a in angs:
        d = datos_por_angulo[a]
        ax.plot(d["t"][1:], d["err_lk"], color=color_de[a], lw=1, alpha=0.85, label=f"{a}°")
    ax.set_title("Error de Lucas-Kanade vs tiempo")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Error LK")
    ax.grid()
    ax.legend(title="Ángulo inicial", ncol=3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(salida, "resumen_lk_vs_tiempo.png"), dpi=130)

    # 2) Estadísticas vs ángulo
    fig2, ax = plt.subplots(1, 3, figsize=(16, 5))

    ax[0].plot(angs, [r["lk_media"] for r in resumen], "o-", label="Media")
    ax[0].plot(angs, [r["lk_mediana"] for r in resumen], "s-", label="Mediana")
    ax[0].plot(angs, [r["lk_p95"] for r in resumen], "^-", label="P95")
    ax[0].set_title("Error LK vs ángulo inicial")
    ax[0].set_xlabel("Ángulo inicial (°)")
    ax[0].set_ylabel("Error LK")
    ax[0].legend()
    ax[0].grid()

    ax[1].plot(angs, [r["fb_media_px"] for r in resumen], "o-", label="Media")
    ax[1].plot(angs, [r["fb_p95_px"] for r in resumen], "^-", label="P95")
    ax[1].set_title("Error forward-backward vs ángulo inicial")
    ax[1].set_xlabel("Ángulo inicial (°)")
    ax[1].set_ylabel("px")
    ax[1].legend()
    ax[1].grid()

    ax[2].bar([str(a) for a in angs], [r["pct_rastreado"] for r in resumen], color="tab:gray")
    ax[2].set_title("% del video rastreado antes de perder el punto")
    ax[2].set_xlabel("Ángulo inicial (°)")
    ax[2].set_ylabel("%")
    ax[2].set_ylim(0, 105)
    ax[2].grid(axis="y")

    fig2.tight_layout()
    fig2.savefig(os.path.join(salida, "resumen_estadisticas_vs_angulo.png"), dpi=130)

    # 3) Error LK vs velocidad (¿el error sube con la velocidad?)
    fig3, ax = plt.subplots(figsize=(9, 6))
    for a in angs:
        d = datos_por_angulo[a]
        ax.scatter(d["vel_cm"], d["err_lk"], s=8, color=color_de[a], alpha=0.6, label=f"{a}°")
    ax.set_title("Error LK vs velocidad del punto")
    ax.set_xlabel("Velocidad (cm/s)")
    ax.set_ylabel("Error LK")
    ax.grid()
    ax.legend(title="Ángulo inicial", ncol=3)
    fig3.tight_layout()
    fig3.savefig(os.path.join(salida, "resumen_lk_vs_velocidad.png"), dpi=130)


# ======================================================================
# TABLA RESUMEN
# ======================================================================
def imprimir_tabla(resumen):
    cab = (f"{'Áng.':>5} {'Rastreo':>8} {'Perdido':>8} | "
           f"{'LK med':>7} {'LK mdn':>7} {'LK P95':>7} {'LK máx':>7} | "
           f"{'FB med':>7} {'FB P95':>7} {'FB máx':>7} (px) | "
           f"{'Vmáx':>7} {'corr':>6}")
    print("\n" + "=" * len(cab))
    print("RESUMEN DE ERRORES DE LUCAS-KANADE POR VIDEO")
    print("=" * len(cab))
    print(cab)
    print("-" * len(cab))

    for r in resumen:
        print(f"{r['angulo']:>4}° {r['pct_rastreado']:>7.1f}% {str(r['frame_perdido']) or '-':>8} | "
              f"{r['lk_media']:>7.3f} {r['lk_mediana']:>7.3f} {r['lk_p95']:>7.3f} {r['lk_max']:>7.3f} | "
              f"{r['fb_media_px']:>7.3f} {r['fb_p95_px']:>7.3f} {r['fb_max_px']:>7.3f}      | "
              f"{r['vel_max_cm_s']:>7.1f} {r['corr_lk_vs_vel']:>6.2f}")

    print("=" * len(cab))
    print("Rastreo = % de frames rastreados | Perdido = frame donde LK perdió el punto")
    print("LK = error de intensidad de OpenCV | FB = error forward-backward en px")
    print("Vmáx en cm/s | corr = correlación (Pearson) entre error LK y velocidad")

    incompletos = [r["angulo"] for r in resumen if r["frame_perdido"] != ""]
    if incompletos:
        print("\nOJO: en estos videos LK perdió el punto, así que sus promedios solo "
              f"cubren una parte del video: {incompletos}")


def guardar_csv(resumen, ruta):
    campos = list(resumen[0].keys())
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for r in resumen:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


# ======================================================================
# PROGRAMA PRINCIPAL
# ======================================================================
def main():
    carpeta = os.path.dirname(os.path.abspath(__file__))
    ruta_videos = os.path.join(carpeta, CARPETA_VIDEOS)
    salida = os.path.join(carpeta, CARPETA_SALIDA)
    os.makedirs(salida, exist_ok=True)

    ruta_cache = os.path.join(carpeta, ARCHIVO_PUNTOS)
    cache = cargar_cache(ruta_cache)
    if ESCALA_CM_PX is not None:
        cache["escala_cm_px"] = ESCALA_CM_PX

    resumen = []
    datos_por_angulo = {}

    for ang in ANGULOS:
        ruta = os.path.join(ruta_videos, f"{ang}.mp4")
        print(f"\n--- Video {ang}.mp4 ---")
        if not os.path.exists(ruta):
            print(f"No existe: {ruta}")
            continue

        salida_video = procesar_video(ruta, ang, cache, ruta_cache, salida)
        if salida_video is None:
            continue

        r, datos = salida_video
        resumen.append(r)
        datos_por_angulo[ang] = datos

    if not resumen:
        print("No se procesó ningún video.")
        return

    print(f"\nEscala usada: {cache['escala_cm_px']:.5f} cm/px")
    imprimir_tabla(resumen)

    ruta_csv = os.path.join(salida, "resumen_errores_lk.csv")
    guardar_csv(resumen, ruta_csv)
    print(f"\nTabla guardada en: {ruta_csv}")

    graficar_resumen(resumen, datos_por_angulo, salida)
    print(f"Gráficas guardadas en: {salida}")
    plt.show()


if __name__ == "__main__":
    main()