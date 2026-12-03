# EstudIA · Capa 2 — Fashion-MNIST y experimentación con CNN

## 1. Descripción del proyecto

Este repositorio parte del laboratorio práctico de **visión artificial y fundamentos de MLOps**, desarrollado como parte del curso de Inteligencia Artificial de **EstudIA**, iniciativa en la que participan la Alcaldía de Medellín, el Nodo EAFIT y la Corporación Gilberto Echavarría.

El proyecto original, desarrollado por la profesora del curso, propone trabajar con el conjunto de datos **Fashion-MNIST** utilizando TensorFlow/Keras, comparar un modelo base de tipo *Multilayer Perceptron* (MLP) con una red neuronal convolucional (CNN) y explorar un flujo básico de entrenamiento y evaluación.

A partir de ese trabajo, realicé una extensión individual del laboratorio con el propósito de profundizar en el diseño de arquitecturas CNN, comparar su capacidad de aprendizaje y documentar los resultados mediante experimentos reproducibles.

**El objetivo de mi trabajo fue comprender y experimentar con diferentes configuraciones de redes convolucionales, analizar el efecto de incrementar su capacidad y evaluar si estas modificaciones mejoraban el desempeño frente a la arquitectura de referencia.**

Repositorio original del proyecto: [MELISAPARRA-AIDEV/Capa2-Project](https://github.com/MELISAPARRA-AIDEV/Capa2-Project)

Mi repositorio (fork): [jpdgz2002/Capa2-Project-JuanPabloDiazGonzalez](https://github.com/jpdgz2002/Capa2-Project-JuanPabloDiazGonzalez)

---

## 2. Problema y conjunto de datos

El problema consiste en clasificar imágenes de prendas de vestir en diez categorías. Este ejercicio permite estudiar cómo las redes neuronales aprenden características visuales y cómo las arquitecturas convolucionales aprovechan la información espacial de las imágenes.

Se utiliza **Fashion-MNIST**, publicado por Zalando Research y disponible directamente desde TensorFlow/Keras.

Características del conjunto de datos:

- 70.000 imágenes en total.
- 60.000 imágenes para entrenamiento y validación.
- 10.000 imágenes reservadas para prueba (*test*).
- Resolución de 28 × 28 píxeles.
- Imágenes en escala de grises.
- 10 clases de prendas de vestir.

Las diez categorías son:

| Etiqueta | Clase |
|---|---|
| 0 | Camiseta / Top |
| 1 | Pantalón |
| 2 | Suéter |
| 3 | Vestido |
| 4 | Abrigo |
| 5 | Sandalia |
| 6 | Camisa |
| 7 | Zapatilla |
| 8 | Bolso |
| 9 | Botín |

### Preparación de los datos

Para mis experimentos utilicé la siguiente distribución:

| Conjunto | Imágenes | Proporción |
|---|---:|---:|
| Entrenamiento | 48.000 | 80 % del conjunto original de entrenamiento |
| Validación | 12.000 | 20 % del conjunto original de entrenamiento |
| Prueba (*test*) | 10.000 | Conjunto independiente |

La partición se realizó con semilla aleatoria `42`, buscando mantener la reproducibilidad de los experimentos.

Las imágenes se normalizaron al rango `[0, 1]`, utilizando `float32`, y se adaptaron a la forma `(28, 28, 1)` para su procesamiento mediante las capas convolucionales.

---

## 3. ¿Qué desarrollé a partir del proyecto original?

Conservé el planteamiento general del laboratorio de la profesora, pero amplié la experimentación y reorganización del proyecto.

Mis principales aportes fueron:

1. **Reorganización de la notebook:** estructuré el flujo de trabajo para facilitar la lectura, ejecución y comparación de los experimentos.
2. **Experimentación con arquitecturas CNN:** implementé tres configuraciones adicionales, modificando progresivamente la cantidad de filtros convolucionales.
3. **Comparación de modelos:** evalué el MLP de referencia, la CNN de la profesora y mis arquitecturas experimentales bajo el mismo esquema de validación.
4. **Registro de resultados:** organicé métricas, configuraciones, reportes de clasificación, matrices de confusión y curvas de aprendizaje.
5. **Evaluación final:** seleccioné el modelo con menor pérdida de validación (`val_loss`) y realicé su evaluación sobre el conjunto de prueba.
6. **Documentación:** incorporé una estructura de artefactos por experimento y una ficha descriptiva del modelo seleccionado (`model_card.md`).

### Arquitecturas evaluadas

| Experimento | Arquitectura | Filtros convolucionales |
|---|---|---|
| EXP-01 | MLP baseline | No aplica |
| EXP-01 | CNN de referencia (profesora) | 16 / 32 |
| EXP-02 | CNN experimental | 8 / 16 |
| EXP-03 | CNN experimental | 32 / 64 |
| EXP-04 | CNN experimental | 64 / 128 |

La intención de esta experimentación fue observar cómo cambia el desempeño al modificar la capacidad de extracción de características de la red.

Para mantener la comparación, utilicé un protocolo común de entrenamiento, con optimizador Adam, tasa de aprendizaje de `0.001`, tamaño de lote de `128` y un máximo de cuatro épocas. Se incorporó Early Stopping con seguimiento de la pérdida de validación y restauración de los mejores pesos.

---

## 4. Resultados de validación

La siguiente tabla resume los resultados obtenidos durante la comparación de arquitecturas.

| Modelo | Parámetros | Tiempo de entrenamiento (s) | Val. loss | Val. accuracy | F1 macro |
|---|---:|---:|---:|---:|---:|
| MLP baseline | 50.890 | 7,15 | 0,3762 | 86,98 % | 87,11 % |
| CNN profesora | 56.714 | 20,08 | 0,3199 | 88,04 % | 88,09 % |
| CNN EXP-02 (8/16) | 27.562 | 15,45 | 0,3721 | 86,35 % | 86,16 % |
| CNN EXP-03 (32/64) | 121.930 | 37,55 | 0,2902 | 89,27 % | 89,24 % |
| CNN EXP-04 (64/128) | 280.010 | 91,58 | 0,2791 | 89,76 % | 89,82 % |

### Comparación con la CNN de referencia

La CNN de referencia de la profesora obtuvo una exactitud de validación del **88,04 %**, mientras que mi mejor arquitectura, CNN EXP-04, alcanzó **89,76 %**.

Esto representa:

- Una mejora de aproximadamente **1,72 puntos porcentuales** en exactitud de validación.
- Una mejora de aproximadamente **1,73 puntos porcentuales** en F1 macro.
- Una reducción aproximada del **12,74 %** en la pérdida de validación.

Sin embargo, esta mejora tuvo un costo computacional: EXP-04 utilizó aproximadamente 4,94 veces más parámetros y requirió aproximadamente 4,56 veces más tiempo de entrenamiento que la CNN de referencia, según los tiempos registrados en estos experimentos.

### Interpretación de los experimentos

- **EXP-02:** la arquitectura de menor capacidad no superó a la CNN de referencia ni al MLP en exactitud. Reducir filtros no necesariamente conserva la capacidad de representación necesaria para clasificar las prendas.
- **EXP-03:** el incremento de filtros a 32 y 64 produjo una mejora clara, alcanzando una exactitud de validación del 89,27 %.
- **EXP-04:** la arquitectura de 64 y 128 filtros obtuvo el mejor resultado de validación. No obstante, el incremento de capacidad también elevó el número de parámetros y el tiempo de entrenamiento.

En conjunto, los resultados muestran que aumentar la capacidad de una CNN puede mejorar su desempeño en este problema, aunque la ganancia debe analizarse frente al costo computacional.

---

## 5. Evaluación final sobre el conjunto de prueba

El modelo seleccionado fue **CNN EXP-04**, utilizando como criterio de selección la menor pérdida de validación (`val_loss`).

Una vez seleccionado, se realizó la evaluación final sobre las 10.000 imágenes del conjunto de prueba, que se mantuvo separado de la selección de arquitecturas.

| Métrica | Resultado |
|---|---:|
| Modelo seleccionado | CNN EXP-04 |
| Test loss | 0,3013 |
| Test accuracy | 89,22 % |
| Test F1 macro | 89,25 % |
| Semilla | 42 |

La exactitud obtenida en prueba fue ligeramente inferior a la de validación, lo cual es razonable y permite observar cómo se comporta el modelo ante datos que no participaron en el entrenamiento ni en la selección de arquitectura.

No se debe interpretar la exactitud como una medida suficiente por sí sola: también es importante estudiar las métricas por clase, las matrices de confusión y los ejemplos de error.

---

## 6. Análisis de errores y limitaciones

Fashion-MNIST contiene imágenes pequeñas, centradas y en escala de grises. Por esta razón, algunas prendas presentan características visuales similares y pueden generar confusiones.

Entre las confusiones observadas se encuentran:

- Zapatilla y sandalia.
- Botín y sandalia.
- Abrigo y suéter.
- Vestido y abrigo.
- Camisa y camiseta / top.

Estas confusiones pueden estar relacionadas con similitudes en la silueta, textura y forma de las prendas, especialmente por la baja resolución de las imágenes.

### Limitaciones

- Fashion-MNIST es un conjunto de datos didáctico y no representa todas las condiciones de imágenes reales.
- Los resultados no garantizan el mismo desempeño sobre fotografías tomadas con celulares o cámaras.
- Los cambios de iluminación, fondos, perspectiva y presencia de varias prendas pueden afectar las predicciones.
- Una probabilidad `softmax` elevada no garantiza que una predicción sea confiable.
- El mejor resultado de validación no implica que una arquitectura sea necesariamente la más eficiente para cualquier aplicación.

---

## 7. Conclusiones

1. **Las CNN ofrecen ventajas frente al MLP para este problema de clasificación.** La CNN de referencia superó al MLP en exactitud y F1 macro, lo que respalda la utilidad de las operaciones convolucionales para extraer características espaciales de las imágenes.

2. **La capacidad de la arquitectura influye en el desempeño.** La CNN EXP-02, con menos filtros, obtuvo resultados inferiores a la referencia. En cambio, EXP-03 y EXP-04 mejoraron progresivamente las métricas de validación.

3. **EXP-04 obtuvo el mejor desempeño entre las arquitecturas evaluadas.** Alcanzó 89,76 % de exactitud de validación y 89,22 % en el conjunto de prueba. Frente a la CNN de referencia, la mejora en validación fue de aproximadamente 1,72 puntos porcentuales.

4. **Un mayor desempeño implica un costo computacional.** La CNN EXP-04 necesitó más parámetros y tiempo de entrenamiento. Por tanto, no basta con elegir la arquitectura que obtiene la mayor exactitud: también deben considerarse los recursos disponibles y los requisitos de la aplicación.

5. **La evaluación debe ir más allá de una sola métrica.** Las matrices de confusión, el F1 macro y el análisis de ejemplos incorrectamente clasificados permiten comprender mejor las limitaciones del modelo.

6. **La reproducibilidad y la organización de los artefactos son parte del desarrollo de modelos de IA.** Documentar configuraciones, métricas, versiones y resultados permite comparar experimentos y dar seguimiento al proceso de desarrollo.

7. **No existe una única arquitectura óptima para todos los escenarios.** La CNN EXP-02 presentó la menor complejidad entre las arquitecturas convolucionales evaluadas, con 27.562 parámetros y un tiempo de entrenamiento de 15,45 segundos, manteniendo una exactitud de validación del 86,35 %. Por su parte, EXP-04 obtuvo el mayor desempeño predictivo, con una exactitud del 89,76 %. Esto evidencia un compromiso entre capacidad de clasificación y complejidad computacional.

8. **La selección del modelo debe responder a los requisitos de la aplicación.** Si se prioriza el desempeño de clasificación, EXP-04 es la alternativa más favorable según las métricas evaluadas. Si se busca una arquitectura más compacta, EXP-02 representa una alternativa que podría resultar suficiente. Para determinar cuál es más conveniente en un entorno de despliegue, sería necesario complementar el análisis con mediciones de latencia de inferencia, consumo de memoria y recursos de hardware.

En conclusión, este trabajo me permitió pasar de ejecutar un laboratorio de clasificación a diseñar y evaluar experimentos propios con redes convolucionales, entendiendo mejor la relación entre arquitectura, capacidad de aprendizaje, desempeño y costo computacional.

---

## 8. Estructura del repositorio

```text
Capa2-Project-JuanPabloDiazGonzalez/
│
├── EstudIA_C2_FashionMNIST_MLOps_Reorganizado.ipynb
│
├── artifacts/
│   ├── EXP-01/
│   │   ├── CNN_docente/
│   │   ├── MLP_baseline/
│   │   └── comparacion_validacion.json
│   │
│   ├── EXP-02/
│   ├── EXP-03/
│   ├── EXP-04/
│   │
│   ├── evaluacion_final/
│   │   ├── metricas_test.json
│   │   ├── matriz_confusion_test.png
│   │   ├── ejemplos_error_test.png
│   │   ├── reporte_clasificacion_test.json
│   │   └── model_card.md
│   │
│   └── referencias/
│       ├── dataset.json
│       └── versiones.json
│
├── samples/
│   └── fashion_clase_0.png ... fashion_clase_9.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

Los directorios de experimentos contienen los modelos entrenados, configuraciones, métricas y visualizaciones correspondientes. La carpeta `evaluacion_final/` conserva los resultados del modelo seleccionado sobre el conjunto de prueba.

---

## 9. Instalación y ejecución

Clonar el repositorio:

```bash
git clone https://github.com/jpdgz2002/Capa2-Project-JuanPabloDiazGonzalez.git
cd Capa2-Project-JuanPabloDiazGonzalez
```

Crear y activar un entorno virtual:

```bash
python -m venv .venv
```

En Windows:

```powershell
.venv\Scripts\Activate.ps1
```

En Linux/macOS:

```bash
source .venv/bin/activate
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Ejecutar la notebook:

```bash
jupyter notebook EstudIA_C2_FashionMNIST_MLOps_Reorganizado.ipynb
```

---

## 10. Tecnologías utilizadas

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Git y GitHub

---

**Autor:** Juan Pablo Díaz González  
**Contexto académico:** EstudIA — Curso de Inteligencia Artificial  
**Proyecto base:** Laboratorio Capa 2 — Fashion-MNIST  
**Enfoque de extensión:** experimentación con arquitecturas CNN, evaluación comparativa y fundamentos de MLOps.
