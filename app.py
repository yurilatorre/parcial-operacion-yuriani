import os
import json
import time
import uuid
import html
import random
import traceback
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import gradio as gr

from scipy.ndimage import shift as nd_shift
from sklearn.datasets import load_digits
from sklearn.svm import SVC

# Configuro los valores principales del proyecto.
# El tablero tiene la misma proporción que la cámara (4:3).
ANCHO_TABLERO = 640
ALTO_TABLERO = 480

# Configuro la calibración y los gestos de la mano.
CALIB_FRAMES = 12
MIN_TAM_MANO_PX = 48      # tamaño mínimo de la mano, medido en píxeles del tablero
FACTOR_DEDO = 1.08
TIEMPO_GESTO = 0.8
TIEMPO_OPERACION = 45
MAX_INTENTOS = 3

# Configuro los valores para realizar los dibujos.
VENTANA_SUAVIZADO = 3
MAX_PUNTOS_TRAZO = 500
MIN_MOV_REL = 0.012
MIN_TRAZO_REL = 0.38
GROSOR_TRAZO = 8

# Organizo 16 operaciones en 4 niveles.
OPERACIONES_POR_NIVEL = 4
TOTAL_OPERACIONES = 16
NOMBRE_NIVEL = {1: "Suma", 2: "Resta", 3: "Multiplicación", 4: "División"}

# Asigno un código a cada operador para guardar las métricas.
CODIGO_OPERADOR = {"+": 0, "-": 1, "x": 2, "/": 3}

# Modelo Hand Landmarker de MediaPipe: lo descarga el navegador, no Python.
URL_MODELO = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

print("Librerías y configuración preparadas.")

# Entreno el clasificador que me permite reconocer los números dibujados.
# Utilizo ejemplos de números escritos a mano y también ejemplos hechos con un solo trazo,
# que se parecen más a lo que dibujo con el dedo frente a la cámara.

# Plantillas simples de cómo se dibuja cada número con un solo trazo (coordenadas de 0 a 1).
PLANTILLAS = {
    0: [(0.5 + 0.45 * np.cos(t), 0.5 + 0.5 * np.sin(t)) for t in np.linspace(-1.5, 2 * np.pi - 0.9, 20)],
    1: [(0.35, 0.25), (0.55, 0.0), (0.55, 0.5), (0.55, 1.0)],
    2: [(0.1, 0.25), (0.25, 0.05), (0.6, 0.05), (0.85, 0.25), (0.75, 0.5), (0.1, 1.0), (0.9, 1.0)],
    3: [(0.1, 0.1), (0.5, 0.0), (0.85, 0.2), (0.5, 0.48), (0.85, 0.75), (0.5, 1.0), (0.1, 0.9)],
    4: [(0.7, 1.0), (0.7, 0.0), (0.05, 0.65), (0.95, 0.65)],
    5: [(0.85, 0.0), (0.2, 0.0), (0.15, 0.45), (0.55, 0.4), (0.9, 0.65), (0.55, 1.0), (0.1, 0.85)],
    6: [(0.8, 0.05), (0.3, 0.3), (0.1, 0.65), (0.3, 1.0), (0.7, 1.0), (0.85, 0.7), (0.6, 0.5), (0.2, 0.6)],
    7: [(0.1, 0.0), (0.9, 0.0), (0.4, 1.0)],
    8: [(0.5 + 0.35 * np.sin(t), 0.5 - 0.5 * np.cos(t)) for t in np.linspace(0, 2 * np.pi, 24)],
    9: [(0.5 + 0.4 * np.cos(t), 0.3 + 0.3 * np.sin(t)) for t in np.linspace(0.5, 2 * np.pi + 0.5, 12)]
       + [(0.9, 0.4), (0.75, 1.0)],
}

def suavizar_segmento(segmento, vueltas=2):
    # Corto las esquinas del trazo para que se vea más curvo,
    # porque la cámara solo me da unos pocos puntos por segundo.
    p = np.array(segmento, dtype=np.float32)
    for _ in range(vueltas):
        if len(p) < 3:
            break
        nuevo = [p[0]]
        for a, b in zip(p[:-1], p[1:]):
            nuevo.append(0.75 * a + 0.25 * b)
            nuevo.append(0.25 * a + 0.75 * b)
        nuevo.append(p[-1])
        p = np.array(nuevo, dtype=np.float32)
    return p

def segmentos_a_imagen_8x8(segmentos):
    # Convierto los trazos en una imagen de 8x8, con el mismo formato de los ejemplos de entrenamiento.
    segmentos = [suavizar_segmento(s) for s in segmentos]
    todos = np.concatenate(segmentos)
    xs, ys = todos[:, 0], todos[:, 1]
    lado = max(xs.max() - xs.min(), ys.max() - ys.min(), 1.0)
    centro = np.array([(xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2], dtype=np.float32)
    escala = 52 / lado

    lienzo = np.zeros((64, 64), dtype=np.uint8)
    for s in segmentos:
        puntos = ((s - centro) * escala + 32).astype(np.int32)
        if len(puntos) == 1:
            cv2.circle(lienzo, (int(puntos[0][0]), int(puntos[0][1])), 4, 255, -1)
        else:
            cv2.polylines(lienzo, [puntos], False, 255, 9, cv2.LINE_AA)

    # Centro el dibujo usando su centro de masa, como en los números de entrenamiento.
    m = cv2.moments(lienzo)
    if m["m00"] > 0:
        dx = 32 - m["m10"] / m["m00"]
        dy = 32 - m["m01"] / m["m00"]
        lienzo = cv2.warpAffine(lienzo, np.float32([[1, 0, dx], [0, 1, dy]]), (64, 64))

    lienzo = cv2.GaussianBlur(lienzo, (0, 0), 1.5)
    imagen = cv2.resize(lienzo, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    if imagen.max() > 0:
        imagen = imagen / imagen.max() * 16.0
    return imagen

def ejemplos_de_trazo(rng, por_numero=80):
    # Creo ejemplos de números con pequeñas variaciones de tamaño, inclinación y temblor.
    X, y = [], []
    for numero, plantilla in PLANTILLAS.items():
        base = np.array(plantilla, dtype=np.float32)
        denso = []
        for a, b in zip(base[:-1], base[1:]):
            for t in np.linspace(0, 1, 12, endpoint=False):
                denso.append(a + (b - a) * t)
        denso.append(base[-1])
        denso = np.array(denso, dtype=np.float32)

        for _ in range(por_numero):
            cantidad = int(rng.integers(10, 40))
            idx = np.sort(rng.choice(len(denso), size=min(cantidad, len(denso)), replace=False))
            idx[0], idx[-1] = 0, len(denso) - 1
            angulo = rng.normal(0, 0.12)
            ancho = rng.uniform(0.7, 1.2)
            inclinacion = rng.normal(0, 0.12)
            matriz = np.array([[np.cos(angulo) * ancho, -np.sin(angulo) + inclinacion],
                               [np.sin(angulo), np.cos(angulo)]], dtype=np.float32)
            puntos = (denso[idx] - 0.5) @ matriz.T + rng.normal(0, 0.03, (len(idx), 2))
            X.append(segmentos_a_imagen_8x8([puntos * 200 + 300]).ravel())
            y.append(numero)
    return np.array(X), np.array(y)

def entrenar_clasificador():
    datos = load_digits()
    imagenes = datos.images
    etiquetas = datos.target

    imagenes_aumentadas = [imagenes]
    etiquetas_aumentadas = [etiquetas]

    # Añado pequeños desplazamientos para que tolere dibujos no perfectamente centrados.
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        movidas = np.array([
            nd_shift(im, (dy, dx), mode="constant", cval=0)
            for im in imagenes
        ])
        imagenes_aumentadas.append(movidas)
        etiquetas_aumentadas.append(etiquetas)

    X = np.concatenate(imagenes_aumentadas).reshape(-1, 64)
    y = np.concatenate(etiquetas_aumentadas)

    # Agrego los ejemplos hechos con un solo trazo (dos veces para darles más peso).
    Xt, yt = ejemplos_de_trazo(np.random.default_rng(1))
    X = np.concatenate([X, Xt, Xt])
    y = np.concatenate([y, yt, yt])

    modelo = SVC(gamma=0.001, C=10)
    modelo.fit(X, y)
    return modelo

CLASIFICADOR = entrenar_clasificador()
print("Clasificador de números entrenado.")

def separar_trazos(trazo):
    # Cada None indica que se levantó el dedo y comienza otro trazo.
    segmentos = []
    actual = []

    for punto in trazo:
        if punto is None:
            if actual:
                segmentos.append(actual)
                actual = []
        else:
            actual.append(punto)

    if actual:
        segmentos.append(actual)

    return segmentos

def reconocer_numero(trazo, tamano_referencia):
    segmentos = separar_trazos(trazo)
    puntos = [p for segmento in segmentos for p in segmento]

    if len(puntos) < 5:
        return None

    xs = [p[0] for p in puntos]
    ys = [p[1] for p in puntos]
    ancho = max(xs) - min(xs)
    alto = max(ys) - min(ys)
    lado = max(ancho, alto)

    if lado < MIN_TRAZO_REL * tamano_referencia:
        return None

    imagen_8x8 = segmentos_a_imagen_8x8(segmentos)

    prediccion = CLASIFICADOR.predict(imagen_8x8.reshape(1, -1))[0]
    return int(prediccion)

print("Funciones de reconocimiento listas.")

# Organizo las operaciones por niveles usando un diccionario.
# Mantengo respuestas de un dígito para poder dibujarlas con la mano.
BANCO = {
    1: [(3, "+", 4), (5, "+", 1), (2, "+", 6), (4, "+", 4), (1, "+", 8)],
    2: [(9, "-", 4), (8, "-", 1), (7, "-", 3), (6, "-", 6), (9, "-", 2)],
    3: [(2, "x", 3), (3, "x", 3), (2, "x", 4), (1, "x", 7), (2, "x", 2)],
    4: [(8, "/", 2), (9, "/", 3), (6, "/", 3), (5, "/", 1), (4, "/", 4)],
}

def calcular_resultado(a, operador, b):
    if operador == "+":
        return a + b
    if operador == "-":
        return a - b
    if operador == "x":
        return a * b
    if operador == "/":
        return a // b
    raise ValueError("Operador no válido")

def crear_operaciones():
    operaciones = []
    for nivel in sorted(BANCO):
        seleccion = random.sample(BANCO[nivel], OPERACIONES_POR_NIVEL)
        for a, operador, b in seleccion:
            resultado = calcular_resultado(a, operador, b)
            operaciones.append((a, operador, b, resultado, nivel))
    return operaciones

class Partida:
    # Ahora cada persona que entra tiene su propia partida (antes era una sola global).
    def __init__(self):
        self.id = uuid.uuid4().hex[:8]
        self.fase = "calibrando"
        self.tamano_referencia = None

        # DEQUE: operaciones pendientes (salen por la izquierda).
        self.cola_operaciones = deque(crear_operaciones())

        # LISTAS: historial de aciertos y registros numéricos de la sesión.
        self.historial = []
        self.registros = []

        self.operacion_actual = None
        self.inicio_operacion = time.time()
        self.intentos = 0
        self.aciertos = 0
        self.puntos_ultimo_trazo = 0
        self.ack = 0
        self.archivo = None
        self.mensaje = "Calibración: muestra la mano abierta frente a la cámara."

def siguiente_operacion(partida):
    partida.intentos = 0

    if not partida.cola_operaciones:
        partida.fase = "terminada"
        partida.mensaje = f"¡Terminaste! Aciertos: {partida.aciertos}/{TOTAL_OPERACIONES}."
        return

    partida.operacion_actual = partida.cola_operaciones.popleft()
    partida.inicio_operacion = time.time()

def registrar_operacion(partida, prediccion, correcto):
    a, operador, b, respuesta, nivel = partida.operacion_actual
    tiempo_usado = max(0.0, time.time() - partida.inicio_operacion)

    # Solo se almacenan números. -1 representa que no hubo predicción.
    partida.registros.append({
        "numero_operacion": int(len(partida.registros) + 1),
        "nivel": int(nivel),
        "a": int(a),
        "codigo_operador": int(CODIGO_OPERADOR[operador]),
        "b": int(b),
        "respuesta_correcta": int(respuesta),
        "respuesta_detectada": int(-1 if prediccion is None else prediccion),
        "correcto": int(correcto),
        "intentos": int(partida.intentos),
        "tiempo_segundos": round(float(tiempo_usado), 2),
        "puntos_trazo": int(partida.puntos_ultimo_trazo),
    })

    partida.historial.append(int(correcto))
    partida.aciertos += int(correcto)

def construir_dataframe(partida):
    columnas = [
        "numero_operacion", "nivel", "a", "codigo_operador", "b",
        "respuesta_correcta", "respuesta_detectada", "correcto",
        "intentos", "tiempo_segundos", "puntos_trazo"
    ]
    return pd.DataFrame(partida.registros, columns=columnas)

def exportar_json(partida):
    # El archivo contiene únicamente métricas numéricas, nunca imágenes ni video.
    df = construir_dataframe(partida)

    if len(df) > 0:
        precision = float(df["correcto"].mean())
        tiempo_medio = float(df["tiempo_segundos"].mean())
    else:
        precision = 0.0
        tiempo_medio = 0.0

    datos = {
        "total_operaciones_registradas": int(len(df)),
        "aciertos": int(df["correcto"].sum()) if len(df) else 0,
        "precision": round(precision, 3),
        "tiempo_medio_segundos": round(tiempo_medio, 2),
        "operaciones": df.to_dict(orient="records"),
    }

    nombre = f"metricas_sesion_{datetime.now():%Y%m%d_%H%M%S}_{partida.id}.json"
    with open(nombre, "w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, indent=2, ensure_ascii=False)

    return df, nombre

def lista_a_trazo(trazos):
    # El navegador me manda los trazos como listas de puntos [x, y].
    # Los valido y los convierto al formato que usa mi reconocedor (None separa los trazos).
    if not isinstance(trazos, list) or len(trazos) > 60:
        raise ValueError("Dibujo inválido.")

    trazo = []
    total = 0
    for segmento in trazos:
        if not isinstance(segmento, list):
            raise ValueError("Trazo inválido.")
        for punto in segmento:
            if not isinstance(punto, (list, tuple)) or len(punto) != 2:
                raise ValueError("Punto inválido.")
            x, y = float(punto[0]), float(punto[1])
            if not (0 <= x <= ANCHO_TABLERO and 0 <= y <= ALTO_TABLERO):
                raise ValueError("Punto fuera del tablero.")
            trazo.append((x, y))
            total += 1
            if total > MAX_PUNTOS_TRAZO + 100:
                raise ValueError("Dibujo demasiado largo.")
        trazo.append(None)
    return trazo

def enviar_respuesta(partida, trazo):
    prediccion = reconocer_numero(trazo, partida.tamano_referencia)
    partida.puntos_ultimo_trazo = sum(1 for p in trazo if p is not None)

    if prediccion is None:
        partida.mensaje = "No pude leer el dibujo. Haz el número más grande y vuelve a enviarlo."
        return

    partida.intentos += 1
    respuesta = partida.operacion_actual[3]

    if prediccion == respuesta:
        registrar_operacion(partida, prediccion, 1)
        partida.mensaje = f"¡Correcto! El número detectado fue {prediccion}."
        siguiente_operacion(partida)
    elif partida.intentos >= MAX_INTENTOS:
        registrar_operacion(partida, prediccion, 0)
        partida.mensaje = f"Se detectó {prediccion}. Se agotaron los intentos; sigue la próxima."
        siguiente_operacion(partida)
    else:
        partida.mensaje = f"Detecté {prediccion}. Inténtalo otra vez."

def procesar_accion(partida, p):
    # Cada mensaje del navegador trae un número (ack) que siempre aumenta;
    # así ignoro mensajes repetidos o viejos.
    ack = int(p.get("ack", 0))
    if ack <= partida.ack:
        return partida
    partida.ack = ack
    tipo = p.get("tipo")

    if tipo == "nuevo":
        nueva = Partida()
        nueva.ack = ack
        if partida.registros:
            exportar_json(partida)
        return nueva

    if tipo == "calibrado" and partida.fase == "calibrando":
        referencia = float(p.get("referencia", 0))
        if not (MIN_TAM_MANO_PX <= referencia <= 1000):
            partida.mensaje = "La mano se ve pequeña. Acércala un poco y vuelve a abrirla."
            return partida
        partida.tamano_referencia = referencia
        partida.fase = "jugando"
        siguiente_operacion(partida)
        partida.mensaje = "¡Calibración lista! Dibuja con el dedo índice."

    elif tipo == "enviar" and partida.fase == "jugando":
        enviar_respuesta(partida, lista_a_trazo(p.get("trazos", [])))

    elif tipo == "tiempo" and partida.fase == "jugando":
        if time.time() - partida.inicio_operacion >= TIEMPO_OPERACION - 2:
            partida.puntos_ultimo_trazo = 0
            registrar_operacion(partida, None, 0)
            partida.mensaje = "Se terminó el tiempo. Pasamos a la siguiente operación."
            siguiente_operacion(partida)

    if partida.fase == "terminada" and partida.archivo is None:
        _, partida.archivo = exportar_json(partida)

    return partida

def panel_html(partida):
    # Este panel solo cambia cuando el servidor responde; el dibujo y la cámara no pasan por aquí.
    restante = 0
    if partida.fase == "calibrando":
        titulo, sub = "Calibración", "Muestra la mano abierta frente a la cámara"
    elif partida.fase == "jugando":
        a, operador, b, _, nivel = partida.operacion_actual
        titulo = f"{a} {operador} {b} = ?"
        sub = (f"Nivel {nivel}: {NOMBRE_NIVEL[nivel]} | Operación {len(partida.registros) + 1} "
               f"de {TOTAL_OPERACIONES} | Aciertos {partida.aciertos}")
        restante = max(0.0, TIEMPO_OPERACION - (time.time() - partida.inicio_operacion))
    else:
        titulo, sub = "¡Fin del juego!", f"{partida.aciertos} de {TOTAL_OPERACIONES} aciertos"

    return (
        f'<section id="dj-panel" data-ack="{partida.ack}" data-fase="{partida.fase}" '
        f'data-op="{len(partida.registros)}" data-restante="{restante:.2f}" '
        f'style="text-align:center;padding:10px">'
        f'<div>{html.escape(sub)}</div>'
        f'<h1 style="font-size:44px;margin:4px">{html.escape(titulo)}</h1>'
        f'<div style="font-size:17px">{html.escape(partida.mensaje)}</div></section>'
    )

print("Juego, banco de operaciones y registro de métricas preparados.")

# Creo la interfaz del juego. Aquí la cámara y MediaPipe corren dentro del navegador,
# por eso el video no viaja por internet y todo se ve fluido.
# El video queda oculto: en pantalla solo se ve el tablero con el dibujo.

HTML = '''<div class="dj">
  <video id="dj-video" autoplay playsinline muted></video>
  <canvas id="dj-tablero" width="__ANCHO__" height="__ALTO__"></canvas>
  <p id="dj-estado" role="status">Activa la cámara o juega con el ratón.</p>
  <div class="dj-botones">
    <button id="dj-cam">Activar cámara</button>
    <button id="dj-sincam">Jugar sin cámara</button>
    <button id="dj-enviar" class="dj-principal">Enviar respuesta</button>
    <button id="dj-borrar">Borrar</button>
    <button id="dj-nuevo">Nueva partida</button>
  </div>
  <p>Índice: dibujar. Mano abierta 1 segundo: enviar. Puño 1 segundo: borrar.</p>
</div>'''

CSS = '''
.dj{max-width:700px;margin:auto;color:var(--body-text-color);font-size:15px}
#dj-video{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none}
#dj-tablero{width:100%;height:auto;display:block;background:#fff;border:1px solid #94a3b8;border-radius:10px;touch-action:none}
.dj-botones{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
.dj button{border:1px solid #94a3b8;border-radius:8px;padding:10px 14px;min-height:42px;background:var(--background-fill-secondary);color:inherit;cursor:pointer}
.dj button:disabled{opacity:.45;cursor:default}
.dj .dj-principal{background:#0f766e;color:#fff}
.dj p{margin:8px 0}
'''

JS = r'''
// Todo el seguimiento de la mano ocurre aquí, en el navegador. A Python solo le mando el dibujo final.
const $ = id => element.querySelector('#' + id);
const video = $('dj-video'), canvas = $('dj-tablero'), ctx = canvas.getContext('2d');
const W = __ANCHO__, H = __ALTO__;
const CFG = {calib: __CALIB__, factor: __FACTOR__, gesto: __GESTO__ * 1000, ventana: __VENTANA__,
             maxPuntos: __MAXP__, minMov: __MINMOV__, minTam: __MINTAM__, grosor: __GROSOR__};
const PARES = [[8, 6], [12, 10], [16, 14], [20, 18]];   // punta y articulación de cada dedo
const CONEXIONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                    [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
const MODELO = '__MODELO__';

let detector = null, stream = null, corriendo = false, cargando = false, idCamara = 0, ultimoT = -1, ultimaMarca = 0;
let trazos = [], ventana = [], dibujando = false, raton = false;
let calib = [], referencia = 0, mano = null;
let fase = 'calibrando', op = '', ack = 0, esperando = 0, enviando = false, tEnvio = 0, ultAck = -1;
let restante = 0, tBase = 0;
let gesto = {abierta: null, puno: null}, progreso = {abierta: 0, puno: 0};

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const totalPuntos = () => trazos.reduce((s, t) => s + t.length, 0);
function estado(t) { const e = $('dj-estado'); if (e.textContent !== t) e.textContent = t; }

function limpiar() { trazos = []; ventana = []; dibujando = false; gesto = {abierta: null, puno: null}; progreso = {abierta: 0, puno: 0}; }
function cerrarTrazo() { dibujando = false; ventana = []; }

function agregarPunto(p) {
  // Promedio los últimos puntos para que la línea no tiemble.
  ventana.push(p); if (ventana.length > CFG.ventana) ventana.shift();
  const m = [0, 1].map(k => ventana.reduce((s, q) => s + q[k], 0) / ventana.length);
  if (!dibujando) { if (trazos.length >= 50) return; trazos.push([]); dibujando = true; }
  const t = trazos[trazos.length - 1], u = t[t.length - 1];
  if (u && dist(u, m) <= CFG.minMov * referencia) return;
  if (totalPuntos() >= CFG.maxPuntos) { estado('Tablero lleno. Envía o borra.'); return; }
  t.push(m);
}

function mantenido(nombre, activo) {
  // Un gesto solo cuenta si se mantiene el tiempo pedido.
  const ahora = performance.now();
  if (!activo) { gesto[nombre] = null; progreso[nombre] = 0; return false; }
  if (gesto[nombre] === null) gesto[nombre] = ahora;
  progreso[nombre] = Math.min(1, (ahora - gesto[nombre]) / CFG.gesto);
  if (ahora - gesto[nombre] >= CFG.gesto) { gesto[nombre] = null; progreso[nombre] = 0; return true; }
  return false;
}

function enviarPy(tipo, extra = {}) {
  if (enviando && performance.now() - tEnvio < 15000 && tipo !== 'nuevo') return;
  enviando = true; tEnvio = performance.now(); esperando = ++ack;
  $('dj-estado').textContent = 'Comprobando...'; 
  trigger('click', {payload: {tipo, ack: esperando, ...extra}});
}

function enviar() {
  if (fase !== 'jugando' || enviando) return;
  if (totalPuntos() < 5) { estado('Dibuja primero un número.'); return; }
  const datos = trazos.map(t => t.map(p => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]));
  limpiar();                      // el servidor también borra el dibujo después de cada envío
  enviarPy('enviar', {trazos: datos});
}

function calibrar(p, dedos) {
  if (!dedos.every(Boolean)) { calib = []; estado('Abre los cuatro dedos y mantén la mano quieta.'); return; }
  calib.push(dist(p[9], p[0]));
  estado('Calibrando ' + calib.length + '/' + CFG.calib + '...');
  if (calib.length >= CFG.calib) {
    const o = [...calib].sort((a, b) => a - b), ref = o[Math.floor(o.length / 2)];
    calib = [];
    if (ref < CFG.minTam) { estado('La mano se ve pequeña. Acércala un poco.'); return; }
    referencia = ref;
    enviarPy('calibrado', {referencia: ref});
  }
}

function procesarMano(lm) {
  if (!lm) {
    mano = null; cerrarTrazo(); calib = [];
    gesto = {abierta: null, puno: null}; progreso = {abierta: 0, puno: 0};
    estado('Muestra la mano frente a la cámara.'); return;
  }
  // Doy vuelta la imagen (efecto espejo) y paso a coordenadas del tablero.
  const p = lm.map(q => [Math.min(W - 1, Math.max(0, (1 - q.x) * W)), Math.min(H - 1, Math.max(0, q.y * H))]);
  mano = p;
  const dedos = PARES.map(([punta, art]) => dist(p[punta], p[0]) > CFG.factor * dist(p[art], p[0]));
  if (fase === 'calibrando') { if (!enviando) calibrar(p, dedos); return; }
  if (fase !== 'jugando' || enviando) { cerrarTrazo(); return; }

  const abierta = dedos.every(Boolean), puno = !dedos.some(Boolean);
  const soloIndice = dedos[0] && !dedos[1] && !dedos[2] && !dedos[3];
  if (soloIndice) { agregarPunto(p[8]); estado('Dibujando...'); }
  else { cerrarTrazo(); estado('Índice: dibujar | Mano abierta: enviar | Puño: borrar'); }

  if (mantenido('abierta', abierta && totalPuntos() > 4)) enviar();
  else if (mantenido('puno', puno)) { limpiar(); estado('Dibujo borrado.'); }
}

async function cargarModelo() {
  if (detector) return;
  const {FilesetResolver, HandLandmarker} = await import(CDN + '/vision_bundle.mjs');
  const vision = await FilesetResolver.forVisionTasks(CDN + '/wasm');
  const opciones = {baseOptions: {modelAssetPath: MODELO, delegate: 'GPU'}, runningMode: 'VIDEO', numHands: 1,
                    minHandDetectionConfidence: .45, minHandPresenceConfidence: .45, minTrackingConfidence: .45};
  try { detector = await HandLandmarker.createFromOptions(vision, opciones); }
  catch (e) { console.warn('Sin GPU, uso CPU', e); opciones.baseOptions.delegate = 'CPU'; detector = await HandLandmarker.createFromOptions(vision, opciones); }
}

async function iniciarCamara() {
  if (corriendo) { detenerCamara(); return; }
  if (cargando) return;
  cargando = true; $('dj-cam').disabled = true; const id = ++idCamara;
  try {
    estado('Cargando MediaPipe en el navegador...');
    await cargarModelo(); if (id !== idCamara) return;
    estado('Pidiendo acceso a la cámara...');
    stream = await navigator.mediaDevices.getUserMedia({audio: false, video: {width: {ideal: 320}, height: {ideal: 240}, frameRate: {ideal: 30}}});
    if (id !== idCamara) { stream.getTracks().forEach(t => t.stop()); return; }
    video.srcObject = stream; await video.play();
    corriendo = true; ultimoT = -1; calib = [];
    $('dj-cam').textContent = 'Apagar cámara';
    estado('Abre la mano frente a la cámara para calibrar.');
  } catch (e) {
    detenerCamara(); estado('No pude usar la cámara: ' + e.message + '. Puedes jugar con el ratón.'); console.error(e);
  } finally { cargando = false; $('dj-cam').disabled = false; }
}

function detenerCamara() {
  idCamara++; corriendo = false; mano = null;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; video.srcObject = null; cerrarTrazo();
  $('dj-cam').textContent = 'Activar cámara'; estado('Cámara apagada.');
}

function detectar() {
  if (!corriendo || !detector || video.readyState < 2 || video.currentTime === ultimoT) return;
  ultimoT = video.currentTime;
  try {
    ultimaMarca = Math.max(performance.now(), ultimaMarca + 1);   // la marca de tiempo siempre debe aumentar
    const r = detector.detectForVideo(video, ultimaMarca);
    procesarMano(r.landmarks && r.landmarks[0]);
  } catch (e) { console.error(e); detenerCamara(); estado('Error de seguimiento: ' + e.message); }
}

function segundos() { return Math.max(0, restante - (performance.now() - tBase) / 1000); }

function pintar() {
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = '#0f766e'; ctx.lineWidth = CFG.grosor;
  for (const t of trazos) {
    if (!t.length) continue;
    ctx.beginPath(); ctx.moveTo(t[0][0], t[0][1]);
    if (t.length === 1) ctx.lineTo(t[0][0] + .1, t[0][1]);
    for (let i = 1; i < t.length; i++) ctx.lineTo(t[i][0], t[i][1]);
    ctx.stroke();
  }
  if (mano) {
    ctx.strokeStyle = 'rgba(100,116,139,.55)'; ctx.lineWidth = 2;
    for (const [a, b] of CONEXIONES) { ctx.beginPath(); ctx.moveTo(mano[a][0], mano[a][1]); ctx.lineTo(mano[b][0], mano[b][1]); ctx.stroke(); }
    ctx.fillStyle = dibujando ? '#0f766e' : '#f59e0b';
    ctx.beginPath(); ctx.arc(mano[8][0], mano[8][1], 9, 0, Math.PI * 2); ctx.fill();
  }
  ctx.font = 'bold 22px sans-serif'; ctx.fillStyle = '#334155'; ctx.textAlign = 'right';
  if (fase === 'jugando') ctx.fillText('Tiempo ' + Math.ceil(segundos()) + 's', W - 14, 30);
  // Barras que muestran cuánto falta para que el gesto cuente.
  const barra = (k, color, y) => { if (progreso[k] > 0) { ctx.fillStyle = color; ctx.fillRect(14, y, 160 * progreso[k], 8); } };
  barra('abierta', '#16a34a', H - 30); barra('puno', '#dc2626', H - 18);
}

function sincronizar() {
  // Leo el panel que dibuja Python para saber en qué fase va el juego.
  const raiz = element.getRootNode();
  const pan = (raiz.querySelector && raiz.querySelector('#dj-panel')) || document.querySelector('#dj-panel');
  if (!pan) return;
  const a = Number(pan.dataset.ack);
  ack = Math.max(ack, a);
  if (enviando && a >= esperando) enviando = false;
  else if (enviando && performance.now() - tEnvio > 15000) { enviando = false; estado('El servidor tardó demasiado. Vuelve a intentar.'); }
  if (a !== ultAck) { ultAck = a; restante = Number(pan.dataset.restante); tBase = performance.now(); }
  if (pan.dataset.op !== op || pan.dataset.fase !== fase) { limpiar(); op = pan.dataset.op; fase = pan.dataset.fase; }
  if (fase === 'jugando' && !enviando && segundos() <= 0) enviarPy('tiempo');
  $('dj-enviar').disabled = fase !== 'jugando' || enviando;
  $('dj-borrar').disabled = fase !== 'jugando' || enviando;
  $('dj-sincam').disabled = fase !== 'calibrando' || enviando;
}

const reloj = setInterval(() => { if (!element.isConnected) { clearInterval(reloj); detenerCamara(); return; } sincronizar(); }, 120);
function bucle() { if (!element.isConnected) return; detectar(); pintar(); requestAnimationFrame(bucle); }

$('dj-cam').onclick = iniciarCamara;
$('dj-sincam').onclick = () => { referencia = 100; enviarPy('calibrado', {referencia: 100}); };
$('dj-enviar').onclick = enviar;
$('dj-borrar').onclick = () => { if (fase === 'jugando' && !enviando) limpiar(); };
$('dj-nuevo').onclick = () => { limpiar(); enviarPy('nuevo'); };

// El ratón y la pantalla táctil también pueden dibujar.
function posRaton(e) { const r = canvas.getBoundingClientRect(); return [Math.max(0, Math.min(W - 1, (e.clientX - r.left) / r.width * W)), Math.max(0, Math.min(H - 1, (e.clientY - r.top) / r.height * H))]; }
canvas.onpointerdown = e => { if (fase !== 'jugando' || enviando) return; raton = true; canvas.setPointerCapture(e.pointerId); cerrarTrazo(); agregarPunto(posRaton(e)); };
canvas.onpointermove = e => { if (raton) agregarPunto(posRaton(e)); };
canvas.onpointerup = canvas.onpointercancel = () => { raton = false; cerrarTrazo(); };
window.addEventListener('pagehide', detenerCamara, {once: true});

sincronizar(); bucle();
'''

# Paso los valores de configuración de Python al código del navegador.
_valores = {
    "__ANCHO__": ANCHO_TABLERO, "__ALTO__": ALTO_TABLERO, "__CALIB__": CALIB_FRAMES,
    "__FACTOR__": FACTOR_DEDO, "__GESTO__": TIEMPO_GESTO, "__VENTANA__": VENTANA_SUAVIZADO,
    "__MAXP__": MAX_PUNTOS_TRAZO, "__MINMOV__": MIN_MOV_REL, "__MINTAM__": MIN_TAM_MANO_PX,
    "__GROSOR__": GROSOR_TRAZO, "__MODELO__": URL_MODELO,
}
for _k, _v in _valores.items():
    HTML = HTML.replace(_k, str(_v))
    JS = JS.replace(_k, str(_v))

print("Interfaz del navegador preparada.")

# Armo la aplicación con Gradio y conecto los eventos del navegador con mi juego.
def asegurar(partida):
    # gr.State(None) empieza vacío; aquí se crea la partida real de cada persona.
    return partida if isinstance(partida, Partida) else Partida()

def vista(partida):
    partida = asegurar(partida)
    return partida, panel_html(partida), construir_dataframe(partida), partida.archivo

def evento(partida, evt: gr.EventData):
    partida = asegurar(partida)
    p = getattr(evt, "payload", {})
    try:
        if not isinstance(p, dict):
            raise ValueError("Solicitud inválida.")
        partida = procesar_accion(partida, p)
    except Exception as error:
        traceback.print_exc()
        partida.mensaje = "Error al procesar: " + str(error)
    return vista(partida)

with gr.Blocks(title="Dibuja la operación") as interfaz:
    estado_partida = gr.State(None)

    gr.Markdown("# Dibuja la operación\nDibuja la respuesta en el aire con el dedo índice.")
    cabecera = gr.HTML(panel_html(Partida()))
    juego = gr.HTML(value="", html_template=HTML, css_template=CSS, js_on_load=JS, apply_default_css=False)

    with gr.Accordion("Métricas de la partida", open=False):
        tabla = gr.Dataframe(label="Registro numérico", interactive=False)
        archivo = gr.File(label="Descargar métricas JSON", interactive=False)

    salidas = [estado_partida, cabecera, tabla, archivo]
    interfaz.load(vista, estado_partida, salidas, api_visibility="private")
    juego.click(evento, estado_partida, salidas, show_progress="hidden",
                api_visibility="private", concurrency_limit=8)

print("Interfaz interactiva preparada.")

# Inicio para Hugging Face Spaces. La cámara se solicita desde el navegador (HTTPS).
interfaz.queue().launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    show_error=True,
    ssr_mode=False,
)
