# Informe del proyecto: qué necesita ver un modelo para reconocer un signo

Cómo funciona cada parte del código: [GUIA_TECNICA.md](GUIA_TECNICA.md).

## Resumen y estado

El código está completo y **ya hay resultados del modelo de puntos con signos reales**. Los modelos de vídeo se están entrenando en el DGX.

| Parte | Estado |
| --- | --- |
| Código, tests y linters | Hecho |
| Descarga y extracción | Hechas en el DGX |
| Comprobación con signos artificiales | Hecha para el modelo de puntos |
| Instalación en el DGX | Hecha, con la GPU en marcha |
| Entrenar los modelos | Puntos: 135 de 135. Vídeo: en marcha, 45 en total |

## Resultados del modelo de puntos

En el modelo de puntos, **la forma de la mano es el componente que más aporta**, seguida del movimiento y de la posición. Son medias de 5 particiones con personas no vistas y 3 semillas.

| Condición | `retrain` (%) | `test-only` (%) |
| --- | --- | --- |
| `HLM` | 98,3 ± 1,6 | 98,3 ± 1,6 |
| `HM` | 98,3 ± 1,3 | 64,5 ± 3,6 |
| `HLM-shuffled` | 97,7 ± 1,3 | 95,7 ± 1,3 |
| `HL` | 88,8 ± 1,9 | 66,0 ± 2,8 |
| `LM` | 85,2 ± 3,3 | 20,3 ± 2,7 |
| `H` | 82,8 ± 2,2 | 38,5 ± 1,9 |
| `M` | 63,1 ± 1,9 | 8,1 ± 1,4 |
| `L` | 47,2 ± 3,6 | 8,8 ± 2,1 |
| `none` | 3,1 ± 0,1 | 2,2 ± 0,7 |

| Valor de Shapley (puntos de acierto) | `retrain` | `test-only` |
| --- | --- | --- |
| Forma | 43,8 ± 2,9 | 57,1 ± 1,7 |
| Movimiento | 32,1 ± 1,3 | 19,0 ± 1,1 |
| Posición | 19,4 ± 1,5 | 20,1 ± 2,4 |

- **La posición es redundante, no inútil.** Sola llega al 47,2 %, pero quitarla del signo completo y reentrenar no cambia el acierto (98,3 % en ambos casos).
- **El modelo usa la posición aunque no la necesite.** Si se quita solo al probar, baja al 64,5 %. Es el mejor argumento para reentrenar.
- **El orden de los fotogramas casi no importa.** Desordenarlos cuesta 0,6 puntos, dentro de la variación entre particiones; congelar el signo cuesta 9,5. Lo útil del movimiento parece ser ver varias posturas, no su secuencia.
- **`none` da un 3,1 %, el doble del azar.** Encaja con saber solo si el signo usa una o dos manos: permite acertar 2 clases de 64.
- **Hay efecto techo.** Con un 98,3 % queda poco margen para ver diferencias entre `HLM`, `HM` y `HLM-shuffled`.
- **`L` incluye la postura del cuerpo.** Codos y hombros siguen visibles, así que no mide solo el lugar de la mano.
- **Los errores entre sesiones no son fiables con `HLM`.** Hay muy pocos fallos y el porcentaje varía mucho (73 % ± 37).

## Pregunta de investigación

¿En qué se apoya más un modelo para reconocer un signo: en la forma de la mano (H), en su posición (L) o en el movimiento (M)? ¿Cambia la respuesta si ve el vídeo o solo los puntos de manos y cuerpo?

Para responder, quitamos cada componente de la entrada y medimos cuánto baja el acierto. Lo hacemos igual en los dos tipos de modelo.

## Datos: LSA64

[LSA64](https://facundoq.github.io/datasets/lsa64) contiene 64 signos argentinos, hechos por 10 personas con 5 repeticiones: 3.200 vídeos. Usamos la versión recortada (1,5 GB), con licencia CC BY-NC-SA 4.0. Los vídeos no se incluyen en el repositorio.

| Característica | Riesgo | Qué hacemos |
| --- | --- | --- |
| Repartir los vídeos al azar da casi un 100 % de acierto (SPOTER, 2022) | No habría margen para ver diferencias | Probamos siempre con personas que el modelo no ha visto |
| Hay dos sesiones: signos 1-23 y 24-64, con fondos distintos | El modelo de vídeo puede fijarse en el fondo | Medimos cuántos errores cruzan de una sesión a otra |
| Los signantes llevan guantes de colores | MediaPipe pierde manos | Los pintamos de color piel solo para detectar los puntos |
| El guante verde solo aparece en los signos de dos manos | El vídeo tiene una pista que los puntos no tienen | Lo declaramos como limitación |

El artículo no numera los signos de cada sesión. La división 1-23 y 24-64 sale de mirar un vídeo de cada signo de una persona.

## Método paso a paso

### 1. Extraer los datos (`src/data/extract.py`)

- Se toman 16 fotogramas repartidos por igual en cada vídeo. Los dos modelos usan los mismos.
- MediaPipe Holistic localiza 49 puntos: 7 del cuerpo y 21 de cada mano.
- Se recorta un cuadrado centrado en los hombros, de 1,3 veces la altura del vídeo. Se guarda a 288 × 288 y el modelo lo recibe a 144 × 144.

### 2. Limpiar y normalizar (`src/data/skeleton.py`)

- Si una mano se pierde en algún fotograma, se interpola entre los vecinos.
- Las coordenadas se miden en anchos de hombro, desde el centro de los hombros. Así no influye la altura de la persona.
- Los dedos se expresan respecto a su muñeca, para separar forma y posición.

### 3. Repartir por personas (`src/data/index.py`)

Hay 5 particiones: 6 personas para entrenar, 2 para validar y 2 para test. Cada persona está en test exactamente una vez.

### 4. Quitar componentes (`src/ablation/`)

| Se quita | En los puntos | En el vídeo |
| --- | --- | --- |
| Forma (H) | Los dedos se juntan en la muñeca | Un cuadrado gris de tamaño fijo tapa la mano |
| Posición (L) | Se borra el cuerpo y se centra la trayectoria de cada mano | Solo se ven las manos, centradas sobre fondo negro |
| Movimiento (M) | Se repite el fotograma central | Igual |

Con 3 componentes hay 8 combinaciones, desde el signo completo (`HLM`) hasta ninguno (`none`). La novena condición, `HLM-shuffled`, conserva los fotogramas pero los desordena: separa «ver varias posturas» de «ver su orden».

### 5. Entrenar (`src/models/`, `src/training/`)

|  | Puntos | Vídeo |
| --- | --- | --- |
| Modelo | Transformer de 3 capas con token \[CLS\] | R(2+1)D-18 preentrenado en Kinetics-400 |
| Parámetros | 0,4 millones | 31,3 millones |
| Punto de partida | Desde cero | Fine-tuning, con un paso 10 veces menor en las capas preentrenadas |
| Épocas máximas y paciencia | 80 y 12 | 20 y 4 |
| Tamaño de lote | 64 | 16 |
| Modelos que se entrenan | 9 condiciones × 5 particiones × 3 semillas = 135 | 9 × 5 = 45 |

Ambos usan AdamW, label smoothing de 0,1, caída coseno del learning rate y early stopping con la pérdida de validación.

### 6. Evaluar con dos protocolos (`src/experiment.py`)

- **`retrain`, el resultado principal:** se entrena y se prueba sin el mismo componente. Mide cuánta información queda. Es la idea de ROAR.
- **`test-only`:** se entrena con el signo completo y el componente se quita solo al probar. Mide de qué depende el modelo ya entrenado, pero con entradas que nunca ha visto.

### 7. Resumir los resultados (`src/analysis/`)

- **Accuracy y macro F1:** media y desviación entre las 5 particiones.
- **Valores de Shapley:** reparten el acierto entre H, L y M, promediando lo que aporta cada uno en todos los órdenes posibles. Con 8 combinaciones el cálculo es exacto.
- **Errores entre sesiones:** si casi ningún error del vídeo confunde signos de sesiones distintas, y en los puntos sí ocurre, es un indicio de que el vídeo usa el fondo.

## Comprobación con signos artificiales

Las ablaciones de puntos quitan su componente y nada más. Lo comprobamos con 64 signos inventados, que combinan 4 formas, 4 posiciones y 4 movimientos: cada componente que se quita debe dividir el acierto entre 4.

| Condición | Esperado | `retrain` | `test-only` |
| --- | --- | --- | --- |
| `HLM` | 100 % | 100,0 % | 100,0 % |
| `HL` | 25 % | 25,3 % | 24,7 % |
| `HM` | 25 % | 25,3 % | 3,1 % |
| `LM` | 25 % | 26,4 % | 25,0 % |
| `H` | 6,3 % | 6,4 % | 1,6 % |
| `L` | 6,3 % | 5,9 % | 6,3 % |
| `M` | 6,3 % | 6,7 % | 6,3 % |
| `none` | 1,6 % | 1,6 % | 1,6 % |
| `HLM-shuffled` | 50 % | 56,1 % | 45,6 % |

Modelo de puntos, partición 0, una semilla y 640 clips de test. **Estos números no dicen nada sobre signos reales.**

- Los tres componentes reciben casi el mismo valor de Shapley (0,325, 0,328 y 0,332), como debe ser.
- `test-only` puede engañar: sin posición baja al 3 %, aunque queda información para un 25 %. Por eso el resultado principal es `retrain`.
- `HLM-shuffled` queda 6 puntos por encima de lo esperado. Probablemente se debe a cómo se generan los signos artificiales, pero no lo hemos demostrado.

## Fallos encontrados y corregidos

| Fallo | Cómo se vio | Solución |
| --- | --- | --- |
| El cuadrado gris dejaba ver las puntas de los dedos | Un test automático | Cuadrado mayor: un ancho de hombros |
| MediaPipe no detectaba manos con guante | En una muestra de 64 vídeos, detectaba el 87 % de las derechas y el 56 % de las izquierdas | Pintar los guantes de color piel antes de detectar: 99 % y 95 % |
| El recorte cortaba la mano en signos amplios | Pasaba en el 18 % de los clips de los primeros 22 signos | Recorte de 1,3 veces la altura; en una muestra de 64 vídeos se sale en torno al 1 % de los fotogramas |
| Si se perdían los pesos de un modelo, no se podía retomar | Revisión del código | Se vuelve a entrenar ese modelo |

Las ablaciones en vídeo se han revisado a ojo en 5 clips reales, de una y de dos manos. No se ha entrenado todavía ningún modelo de vídeo.

## Ejecución en el DGX

Todo se ejecuta en el servidor con `scripts/server.sh`, que también descarga los datos. Hay disponible una porción de una H200 con 16 GB, 4 núcleos y 6,4 TB libres en disco.

```bash
tmux new -s signos
bash scripts/server.sh setup
```

| Orden | Paso | Qué hace | Tiempo | Qué comprobar |
| --- | --- | --- | --- | --- |
| 1 | `setup` | Instala todo y prueba la GPU | Minutos | Termina en `GPU: ... OK` |
| 2 | `data` | Descarga LSA64 y extrae puntos y clips (unos 15 GB) | 20-30 min, estimado | Porcentaje de manos detectadas e imágenes `preview_*.png` |
| 3 | `pose` | Entrena los 135 modelos de puntos | Alrededor de media hora | Sin errores al terminar |
| 4 | `time-video` | Entrena un modelo de vídeo | 29 min | La línea `real`, para calcular el total |
| 5 | `video` | Entrena los modelos de vídeo que faltan de los 45 | Unas 21 h | 45 archivos `results/video_retrain_*.json` |
| 6 | `report` | Crea tablas y figuras | Segundos | Archivos en `results/` e `images/results/` |

- **Si se corta algo**, se repite el mismo comando: el trabajo terminado se salta.
- **Para cerrar la ventana sin parar nada**, Ctrl+B y luego D. Para volver, `tmux attach -t signos`.
- **En las imágenes `preview`**, las filas sin H no deben mostrar los dedos y las filas sin L solo deben mostrar las manos.
- **Si no da tiempo**, es mejor completar todas las condiciones en pocas particiones. Sin las 8 combinaciones no se pueden calcular los valores de Shapley.
- **Si el acceso al servidor caduca**, se vuelve a entrar y se repite el comando. Solo se pierde el modelo que estuviera a medias.

## Limitaciones

1. Quitar el movimiento también elimina los cambios de forma y de posición durante el signo.
2. «Forma» incluye la orientación de la palma. No las separamos.
3. En vídeo, el recorte de la mano arrastra algo de fondo o de cara, y el cuadrado gris tapa parte del cuerpo. No equivale exactamente a lo que se hace en los puntos.
4. Quitar la posición elimina también la distancia entre las dos manos.
5. El color de los guantes solo ayuda al modelo de vídeo.
6. Son 10 personas y 5 particiones: una diferencia de pocos puntos puede ser ruido.
7. Los modelos de vídeo tienen una sola semilla y los de puntos, tres.
8. Son signos sueltos en condiciones controladas. No es traducir lengua de signos.

Dos limitaciones afectan directamente a cómo se leen los resultados:

- **En vídeo, quitar la posición también borra el fondo.** El fondo distingue los signos 1-23 de los 24-64, así que la posición puede parecer más importante de lo que es.
- **Ninguna condición oculta si el signo usa una o dos manos.** Por eso `none` puede superar el azar (1,6 %) sin ver ningún componente. Hay que comparar con el acierto de `none`, no con el azar.

## Decisiones de diseño

- **¿Por qué no basta con quitar un componente cada vez?** Porque se solapan. Si dos aportan lo mismo, quitar uno no baja el acierto y parecería inútil.
- **¿Por qué reentrenar?** Porque una caída puede deberse a que la entrada es rara, no a que falte información. `HM` en los signos artificiales es el ejemplo: 25 % frente a 3 %.
- **¿Por qué la desviación es entre particiones?** Porque interesa saber si funciona con personas nuevas. Las semillas se promedian antes.
- **¿Por qué un cuadrado gris y no desenfocar?** Porque el desenfoque deja ver el contorno, que es parte de la forma.

## Referencias

- Ronchetti et al., 2016. [LSA64](https://arxiv.org/abs/2310.17429). El conjunto de datos.
- Boháček y Hrúz, 2022. [SPOTER](https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.pdf). Transformer sobre puntos, probado en LSA64.
- Tran et al., 2018. R(2+1)D. La red de vídeo.
- Hooker et al., 2019. ROAR. Quitar y reentrenar.
- Lundberg y Lee, 2017. SHAP. Valores de Shapley.
- [Clasificación de parámetros fonológicos](https://arxiv.org/abs/2205.12072). Antecedente sobre forma, orientación y posición.
- [lsa64-sign-recognition](https://github.com/SlightlyDazed/lsa64-sign-recognition). Proyecto que declara un 81 % con dos personas nuevas usando MediaPipe.

*Informe elaborado con ayuda de Claude.*
