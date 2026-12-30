# Guía técnica: cómo funciona el proyecto paso a paso

Resultados y limitaciones: [INFORME.md](INFORME.md).

## La idea en un minuto

Queremos saber **qué parte de un signo necesita ver un modelo para reconocerlo**. Un signo se describe con tres componentes:

- **Forma (H, *handshape*):** cómo están los dedos.
- **Posición (L, *location*):** en qué lugar respecto al cuerpo se hace.
- **Movimiento (M):** cómo se desplaza y cambia la mano con el tiempo.

El experimento consiste en borrar uno o varios componentes de la entrada, entrenar un modelo con lo que queda y medir cuánto acierta con personas que no ha visto. Si al borrar la forma el acierto cae mucho, la forma aportaba información que los otros dos no tienen.

Lo repetimos con dos modelos muy distintos: uno ve el **vídeo** y otro solo ve los **puntos** de manos y cuerpo. Así comprobamos si la respuesta depende del tipo de entrada.

La entrada siempre es un clip de 16 fotogramas y la salida, una de 64 clases (los signos). Acertar al azar es 1/64 = 1,6 %.

## El recorrido completo

![Recorrido de un clip, del vídeo a los valores de Shapley](imagenes/recorrido.png)

Lo único que cambia entre experimentos es la ablación, la partición de personas y la semilla. Todo lo demás se mantiene fijo, para que las diferencias de acierto se deban a lo que hemos borrado.

## De un vídeo a números

Cada vídeo se convierte en dos archivos: `001_001_001.npz` con los puntos y `001_001_001_frames.npy` con las imágenes. El nombre indica signo, persona y repetición.

### Extracción (`src/data/extract.py`)

1. **Muestrear.** `sample_frames` elige 16 fotogramas repartidos por igual entre el primero y el último. Todos los clips quedan con la misma longitud.
2. **Pintar los guantes.** `hide_gloves` busca los colores magenta y verde, y los sustituye por un color piel que conserva las sombras. Solo se usa para detectar los puntos; las imágenes guardadas mantienen el color original.
3. **Detectar.** `detect_joints` pasa cada fotograma por MediaPipe Holistic. Guardamos 49 puntos: nariz, hombros, codos y muñecas (7), y 21 por mano. Lo que no se detecta queda como `NaN`.
4. **Recortar.** `crop_square` toma un cuadrado centrado en los hombros, de 1,3 veces la altura del vídeo, y lo reduce a 288 × 288. Los puntos pasan a medirse en fracciones de ese cuadrado, así que coinciden con la imagen.

### Limpieza y normalización (`src/data/skeleton.py`)

- `clean_joints` rellena los huecos: si una mano falta en un fotograma, la interpola entre los vecinos. Si nunca aparece, la marca como ausente.
- `normalize` resta el punto medio entre los hombros y divide por el ancho de hombros. Una persona alta y una baja, o una cerca y otra lejos de la cámara, dan coordenadas comparables.

### Las 100 variables de cada fotograma

`to_features` construye la entrada del modelo de puntos, de tamaño 16 × 100:

| Bloque | Cálculo | Variables |
| --- | --- | --- |
| Cuerpo | 7 puntos × 2 coordenadas | 14 |
| Muñeca de cada mano | 2 manos × 2 coordenadas | 4 |
| Dedos, medidos desde su muñeca | 2 manos × 20 puntos × 2 coordenadas | 80 |
| Presencia de cada mano | 2 indicadores de 0 o 1 | 2 |

**Por qué medir los dedos desde la muñeca:** la muñeca indica *dónde* está la mano y los dedos indican *qué forma* tiene. Al separarlas, forma y posición ocupan variables distintas.

## Las ablaciones: cómo se quita cada componente

Una ablación borra información de la entrada. No cambia el modelo. Los nombres dicen lo que **se conserva**: `HL` mantiene forma y posición, y ha perdido el movimiento.

| Condición | Forma | Posición | Movimiento | Qué ve el modelo |
| --- | --- | --- | --- | --- |
| `HLM` | sí | sí | sí | El signo completo |
| `HL` | sí | sí | no | Una postura congelada |
| `HM` | sí | no | sí | Las manos moviéndose, sin saber dónde |
| `LM` | no | sí | sí | Por dónde pasa la mano, sin ver los dedos |
| `H` | sí | no | no | Solo una forma de mano |
| `L` | no | sí | no | Solo un lugar |
| `M` | no | no | sí | Solo un recorrido |
| `none` | no | no | no | Nada, salvo cuántas manos se usan |
| `HLM-shuffled` | sí | sí | desordenado | Todas las posturas, sin su orden |

### Cómo se hace en los puntos (`src/ablation/keypoints.py`)

- **Sin movimiento:** el fotograma central se repite 16 veces.
- **Sin posición:** el cuerpo se pone a cero y a cada mano se le resta la posición media de su muñeca. El recorrido se conserva, pero queda centrado en el origen.
- **Sin forma:** los 21 puntos de la mano se colocan todos en la muñeca.

### Cómo se hace en el vídeo (`src/ablation/video.py`)

- **Sin movimiento:** igual, se repite el fotograma central.
- **Sin posición:** se recorta el contorno de cada mano y se pega sobre un fondo negro, con su trayectoria centrada en un sitio fijo.
- **Sin forma:** un cuadrado gris de un ancho de hombros tapa cada mano. El tamaño es constante para que no revele si la mano está abierta o cerrada.

Los puntos de MediaPipe indican dónde están las manos en la imagen. Por eso el vídeo también necesita la extracción de puntos.

### Por qué hacen falta las 8 combinaciones

Los componentes pueden ser redundantes. Si la forma y la posición por separado bastan para reconocer un signo, quitar solo una no baja el acierto y ambas parecerían inútiles. Con todas las combinaciones se ve lo que aporta cada una en cualquier contexto.

## Modelo de puntos: un Transformer pequeño

Es un encoder Transformer con **un token por fotograma**, igual que un ViT tiene un token por trozo de imagen. Tiene 421.184 parámetros y se entrena desde cero (`src/models/pose_transformer.py`).

| Paso | Qué hace | Tamaño de salida | Parámetros |
| --- | --- | --- | --- |
| Entrada | 16 fotogramas con 100 variables | 16 × 100 | 0 |
| Embedding lineal | Convierte cada fotograma en un vector de 128 | 16 × 128 | 12.928 |
| Token [CLS] | Añade un vector aprendido que resumirá el clip | 17 × 128 | 128 |
| Embedding de posición | Suma un vector distinto a cada instante | 17 × 128 | 2.176 |
| 3 capas de encoder | Mezclan la información entre fotogramas | 17 × 128 | 397.440 |
| Clasificador | LayerNorm y capa lineal sobre el [CLS] | 64 | 8.512 |

### Qué ocurre dentro de cada capa del encoder

1. **Self-attention con 4 cabezas.** Cada fotograma compara su vector con el de todos los demás y toma información de los que le interesan. Cada cabeza trabaja con 32 dimensiones (128 / 4).
2. **Red feed-forward.** Dos capas lineales (128 → 256 → 128) con activación GELU, aplicadas a cada token por separado.

La fórmula de la atención, con `d` = 32, es:

```math
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d}}\right) V
```

Cada bloque lleva conexión residual, dropout de 0,2 y normalización **antes** de la operación (*pre-norm*), que suele hacer más estable el entrenamiento.

### Decisiones de diseño

- **Embedding de posición:** la atención no distingue el orden por sí sola. Sin este vector, `HLM` y `HLM-shuffled` serían la misma entrada para el modelo.
- **Tamaño pequeño:** hay solo 1.920 clips de entrenamiento por partición. Un modelo grande memorizaría a las personas.
- **[CLS] en lugar de la media:** el modelo aprende qué fotogramas pesan más.

## Modelo de vídeo: R(2+1)D-18

Es una ResNet-18 adaptada a vídeo, **preentrenada en Kinetics-400** (acciones humanas). Tiene 31,3 millones de parámetros. Solo cambiamos la última capa, para que tenga 64 salidas (`src/models/factory.py`).

### La idea de “2+1”

Una convolución 3D normal mira a la vez espacio y tiempo con un filtro de 3 × 3 × 3. R(2+1)D la parte en dos:

1. **Espacial, 1 × 3 × 3:** busca patrones dentro de cada fotograma.
2. **Temporal, 3 × 1 × 1:** mira cómo cambian esos patrones entre fotogramas vecinos.

Entre las dos hay una ReLU más, así que la red puede representar funciones más complejas con un número de parámetros parecido.

### Recorrido de un clip por la red

| Etapa | Canales | Fotogramas | Alto × ancho | Parámetros |
| --- | --- | --- | --- | --- |
| Entrada | 3 | 16 | 144 × 144 | 0 |
| Stem (7 × 7 espacial y 3 temporal) | 64 | 16 | 72 × 72 | 15.473 |
| Layer 1 | 64 | 16 | 72 × 72 | 444.032 |
| Layer 2 | 128 | 8 | 36 × 36 | 1.470.360 |
| Layer 3 | 256 | 4 | 18 × 18 | 5.874.736 |
| Layer 4 | 512 | 2 | 9 × 9 | 23.495.524 |
| Media global | 512 | 1 | 1 × 1 | 0 |
| Capa lineal nueva | 64 clases | – | – | 32.832 |

Cada *layer* tiene 2 bloques residuales, y cada bloque, 2 convoluciones (2+1)D. El bloque calcula `salida = F(x) + x`: la suma deja pasar el gradiente y permite entrenar redes profundas. Al avanzar, la red pierde resolución y gana canales: pasa de bordes y texturas a patrones más abstractos.

### Decisiones de diseño

- **Preentrenamiento:** 1.920 clips son muy pocos para 31 millones de parámetros. La red parte sabiendo ver movimiento humano.
- **Dos learning rates:** 0,001 en la capa nueva y 0,0001 en las preentrenadas, para no destruir lo aprendido.
- **144 píxeles en vez de 112:** el recorte es 1,3 veces más ancho; con más píxeles la mano conserva el mismo detalle. La media global permite cambiar el tamaño sin tocar la red.
- **Normalización de Kinetics:** se usan la media y la desviación con las que se preentrenó.

### Los dos modelos, comparados

![Las dos arquitecturas, de la entrada a la clase](imagenes/arquitecturas.png)

En azul, las capas donde más se relacionan unos fotogramas con otros. El stem también mezcla fotogramas vecinos, con un filtro temporal de 3.

|  | Puntos | Vídeo |
| --- | --- | --- |
| Entrada | 16 × 100 números | 16 imágenes de 144 × 144 |
| Cómo relaciona el tiempo | Atención entre todos los fotogramas | Convoluciones entre fotogramas vecinos |
| Conocimiento previo | MediaPipe ya localizó las articulaciones | Kinetics-400 |
| Qué puede usar de más | Nada fuera de los puntos | Fondo, ropa y color de los guantes |
| Parámetros | 0,42 millones | 31,3 millones |

La comparación no aísla solo el tipo de entrada: también cambian la arquitectura y el preentrenamiento.

## Entrenamiento y evaluación

### Reparto por personas (`src/data/index.py`)

Hay 5 particiones. En cada una, 6 personas entrenan (1.920 clips), 2 validan (640) y 2 son de test (640). Las personas de validación de una partición son las de test de la siguiente, y cada persona está en test una sola vez.

Si mezcláramos clips al azar, la misma persona estaría en entrenamiento y en test, y el modelo podría acertar por reconocer a la persona.

### Qué pasa en cada época (`src/training/trainer.py`)

1. Se recorren los clips de entrenamiento en lotes, se calcula la pérdida y se actualizan los pesos.
2. Se mide la pérdida con las personas de validación, sin actualizar nada.
3. Si es la mejor hasta ahora, se guardan los pesos. Si no mejora durante varias épocas, se para (*early stopping*).
4. Al acabar se recuperan los mejores pesos, no los últimos.

| Ajuste | Puntos | Vídeo | Para qué sirve |
| --- | --- | --- | --- |
| Lote | 64 | 16 | El vídeo ocupa mucha más memoria |
| Épocas máximas | 80 | 20 | El vídeo ya parte preentrenado |
| Paciencia | 12 | 4 | Épocas sin mejorar antes de parar |
| Learning rate | 0,001 | 0,001 y 0,0001 | Baja con forma de coseno |
| Semillas | 3 | 1 | Medir el azar del entrenamiento |

En los dos modelos:

- **AdamW** con weight decay de 0,01.
- **Label smoothing de 0,1:** el objetivo no es 100 % para la clase correcta, sino algo menos. Evita que el modelo se confíe demasiado.
- **Precisión mixta en GPU:** parte de los cálculos usa 16 bits para ir más rápido y gastar menos memoria.

### Cómo leer las curvas de entrenamiento

Cada entrenamiento dibuja la pérdida (izquierda) y el acierto (derecha) en cada época. Azul son las personas de entrenamiento y naranja, las de validación. Los tres ejemplos son de la partición 0 y la semilla 0.

![Curvas del modelo de puntos con el signo completo](imagenes/curvas_puntos_HLM.png)

*Puntos, `HLM`. Aprende casi todo en las 10 primeras épocas. La validación se queda cerca del 97 % y el entrenamiento se para en la época 55 de 80.*

![Curvas del modelo de vídeo con el signo completo](imagenes/curvas_video_HLM.png)

*Vídeo, `HLM`. Gracias al preentrenamiento, la validación ya está por encima del 90 % tras la primera época. Agota las 20 épocas.*

![Curvas del modelo de vídeo cuando solo ve la posición](imagenes/curvas_video_L.png)

*Vídeo, `L`. Ejemplo de sobreajuste: el entrenamiento llega casi al 99 %, pero la validación no pasa del 48 %. La pérdida de validación no mejora desde la época 4, así que se para en la 8 (paciencia de 4) y se recuperan los pesos de la 4.*

La pérdida no baja hasta cero ni acertando todo: con label smoothing de 0,1 y 64 clases, su mínimo es 0,73.

### Aumento de datos (`src/data/datasets.py`)

Solo se aplica al entrenar, y el mismo cambio a todo el clip para no crear movimientos falsos.

- **Puntos:** giro de hasta 10°, escala de ±10 %, desplazamiento pequeño y ruido.
- **Vídeo:** desplazamiento de hasta 8 píxeles y brillo de ±20 %.

No se refleja la imagen, porque cambiaría la mano con la que se hace el signo.

### Los dos protocolos (`src/experiment.py`)

|  | `retrain` | `test-only` |
| --- | --- | --- |
| Se entrena con | La condición ablacionada | El signo completo |
| Se prueba con | La misma condición | La condición ablacionada |
| Pregunta que responde | ¿Cuánta información queda? | ¿De qué depende el modelo ya entrenado? |
| Riesgo | Cuesta 9 entrenamientos por partición y semilla | La entrada le resulta extraña y puede fallar por eso |

`retrain` es el resultado principal. `test-only` no cuesta entrenamientos extra: usa los pesos de `HLM`.

## Métricas y valores de Shapley

- **Accuracy:** porcentaje de clips acertados.
- **Macro F1:** media del F1 de las 64 clases. Baja si algunos signos van muy mal aunque la media sea buena.
- **Errores entre sesiones:** porcentaje de los fallos que confunden un signo del 1 al 23 con uno del 24 al 64. Las sesiones tienen fondos distintos, así que un valor casi nulo solo en vídeo sugiere que ese modelo usa el fondo. Si una partición no tiene ningún error, no se puede calcular y sale `nan`.

Primero se promedian las semillas y después se calculan la media y la desviación entre las 5 particiones. La desviación indica cuánto cambia el resultado al cambiar de personas.

### Qué es un valor de Shapley

Reparte el acierto total entre los tres componentes de forma justa. Para cada uno, mira cuánto sube el acierto al añadirlo en todas las situaciones posibles, y hace la media ponderada:

```math
\phi_H = \tfrac{1}{3}\,[v(H) - v(\varnothing)] + \tfrac{1}{6}\,[v(HL) - v(L)] + \tfrac{1}{6}\,[v(HM) - v(M)] + \tfrac{1}{3}\,[v(HLM) - v(LM)]
```

### Resultado real

![Valores de Shapley de los dos modelos con retrain](../../images/results/shapley_retrain.png)

*Forma, posición y movimiento en los dos modelos (azul, puntos; naranja, vídeo). Las tres barras de un mismo color suman `HLM` menos `none`: 95,3 puntos en ambos. La interpretación está en el [informe](INFORME.md).*

### Ejemplo con números inventados

**Estos aciertos no son resultados**, solo sirven para seguir el cálculo:

| Condición | `none` | `H` | `L` | `M` | `HL` | `HM` | `LM` | `HLM` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Acierto (%) | 2 | 30 | 20 | 25 | 55 | 60 | 45 | 90 |

- **Forma:** (30 − 2)/3 + (55 − 20)/6 + (60 − 25)/6 + (90 − 45)/3 = 36,0 puntos.
- **Posición:** 23,5 puntos.
- **Movimiento:** 28,5 puntos.

Los tres suman 88, justo `HLM` menos `none` (90 − 2). En este ejemplo inventado, la forma sería el componente que más aporta.

## Qué hace cada archivo

### Punto de entrada

| Archivo | Qué hace | Funciones clave |
| --- | --- | --- |
| `src/main.py` | Define los comandos: `download`, `extract`, `preview`, `run`, `report` y `synthetic` | `build_parser`, `run` |
| `src/config.py` | Reúne todos los ajustes: tamaños, épocas, rutas y learning rates | `Config` |
| `src/experiment.py` | Entrena un modelo, lo prueba y guarda sus predicciones; se salta lo ya hecho | `ExperimentRunner.run` |
| `scripts/server.sh` | Encadena los pasos en el DGX, sin permisos de administrador | `setup`, `data`, `pose`, `video` |

### Datos (`src/data/`)

| Archivo | Qué hace | Funciones clave |
| --- | --- | --- |
| `download.py` | Descarga LSA64, reanuda si se corta y comprueba que el archivo está bien | `download_dataset` |
| `extract.py` | Convierte los vídeos en puntos y clips | `detect_joints`, `crop_square` |
| `index.py` | Lee signo, persona y repetición del nombre, y crea las particiones | `parse_stem`, `signer_folds` |
| `skeleton.py` | Limpia, normaliza y calcula las 100 variables | `clean_joints`, `normalize`, `to_features` |
| `datasets.py` | Sirve los clips a PyTorch con ablación y aumento de datos | `PoseDataset`, `VideoDataset` |
| `synthetic.py` | Inventa signos con componentes conocidos para comprobar las ablaciones | `synthetic_joints` |

### Ablaciones (`src/ablation/`)

| Archivo | Qué hace | Funciones clave |
| --- | --- | --- |
| `components.py` | Define las 9 condiciones y sus nombres | `Condition`, `all_conditions` |
| `keypoints.py` | Borra componentes en los puntos | `ablate_keypoints` |
| `video.py` | Borra los mismos componentes en las imágenes | `ablate_video` |

### Modelos y entrenamiento (`src/models/`, `src/training/`)

| Archivo | Qué hace | Funciones clave |
| --- | --- | --- |
| `pose_transformer.py` | El Transformer de puntos | `PoseTransformer.forward` |
| `factory.py` | Crea cualquiera de los dos modelos y su optimizador | `build_model`, `build_optimizer` |
| `trainer.py` | Bucle de entrenamiento y predicción | `Trainer.fit`, `predict` |
| `early_stopping.py` | Guarda los mejores pesos y decide cuándo parar; viene de las prácticas | `EarlyStopping` |

### Análisis (`src/analysis/`)

| Archivo | Qué hace | Funciones clave |
| --- | --- | --- |
| `metrics.py` | Accuracy, macro F1, errores entre sesiones y Shapley | `shapley_values` |
| `runs.py` | Guarda y lee las predicciones en JSON, y promedia semillas y particiones | `fold_scores`, `fold_shapley` |
| `report.py` | Escribe las tablas y dibuja las figuras | `write_report` |

### Tests (`tests/`)

Hay 62 tests que usan datos pequeños inventados y no descargan nada.

| Archivo | Qué comprueba |
| --- | --- |
| `test_ablation.py` | Que cada ablación quita lo suyo y conserva el resto |
| `test_index.py` | Que ninguna persona está a la vez en entrenamiento y en test |
| `test_skeleton.py` | Que se rellenan los huecos y que el tamaño de la persona no influye |
| `test_extract.py` | Que puntos e imagen siguen alineados al recortar, y que se pintan los guantes |
| `test_download.py` | Que la descarga se reanuda y detecta archivos corruptos |
| `test_models.py` | Tamaños, gradientes y un experimento completo de principio a fin |
| `test_metrics.py` | Casos resueltos a mano, incluido Shapley |

### Carpetas que se generan al ejecutar

- `data/`: vídeos, puntos y clips. No se sube al repositorio.
- `weights/`: los mejores pesos de cada modelo. No se suben.
- `results/`: un JSON por experimento y las tablas `summary.csv` y `shapley.csv`.
- `images/results/`: figuras, curvas de entrenamiento e imágenes `preview`.

## En qué orden leer el código

1. `config.py`: los números de todo el proyecto.
2. `components.py` y `keypoints.py`: la idea central, en unas 120 líneas.
3. `skeleton.py`: cómo un esqueleto se convierte en 100 variables.
4. `pose_transformer.py`: el modelo más sencillo.
5. `trainer.py` y `experiment.py`: cómo se entrena y se prueba.
6. `metrics.py`: el cálculo de Shapley.
7. `video.py` y `extract.py`: la parte de imagen, que es la más larga.

## Preguntas para comprobar que lo entendéis

- ¿Qué le llega al Transformer en la condición `M`?

  El cuerpo a cero y las manos reducidas a un punto que se mueve alrededor del origen. Solo queda el recorrido de las muñecas.
- ¿Por qué `none` puede acertar más de un 1,6 %?

  Porque sigue indicando si el signo usa una o dos manos. En los puntos son los indicadores de presencia y en el vídeo, el número de cuadrados grises.
- ¿Qué pasaría si el Transformer no tuviera embedding de posición?

  Trataría los fotogramas como un conjunto sin orden, y `HLM` y `HLM-shuffled` darían el mismo resultado.
- ¿Por qué el conjunto de validación no puede ser el de test?

  Porque la validación decide cuándo parar y qué pesos guardar. Si fuera el test, el resultado sería demasiado optimista.
- Si `LM` acierta casi igual que `HLM`, ¿la forma no sirve?

  No necesariamente. Puede que la forma sea redundante con posición y movimiento. Hay que mirar también `H` frente a `none`, y el valor de Shapley.
- ¿Por qué el vídeo sin posición tiene ventaja o desventaja frente a los puntos?

  Al quitar la posición también desaparece el fondo, que distingue las dos sesiones de grabación. El vídeo pierde una pista que los puntos nunca tuvieron.

## Fuentes

- [R(2+1)D](https://arxiv.org/abs/1711.11248), Tran et al., 2018: la red de vídeo.
- [ViT](https://arxiv.org/abs/2010.11929), Dosovitskiy et al., 2021: el token [CLS] y los embeddings de posición.
- [ROAR](https://arxiv.org/abs/1806.10758), Hooker et al., 2019: quitar información y reentrenar.
- [SHAP](https://arxiv.org/abs/1705.07874), Lundberg y Lee, 2017: valores de Shapley para explicar modelos.
- [LSA64](https://facundoq.github.io/datasets/lsa64), Ronchetti et al., 2016: los datos.

*Guía elaborada con ayuda de Claude.*
