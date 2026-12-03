# Model Card · Fashion-MNIST · EstudIA C2 (reorganizado)

## Propósito
Ejercicio educativo de clasificación de 10 categorías de prendas de Fashion-MNIST.
Comparación controlada de un MLP baseline y cuatro variantes de CNN con distinto número de filtros.

## Dataset
Zalando Research Fashion-MNIST vía Keras.
- Entrenamiento: 48000 ejemplos (80 % del original de 60k)
- Validación: 12000 ejemplos (20 %)
- Test: 10000 ejemplos (reservado, no usado en selección)

SHA-256 train: 2e487a6c89124f78f2d7521542223cafe96f7123c3ca13d447772ac6ecbb3012
SHA-256 test:  c867c93ff95360594e8ec3287995350b824dd110b11595c0e13d5423f621867a

## Modelo seleccionado
- Nombre: CNN_EXP04
- Criterio: menor val_loss
- val_loss (validación): 0.279133
- val_accuracy: 0.8976

## Resultado final (test)
- test_loss: 0.301324
- test_accuracy: 0.8922
- test_f1_macro: 0.8925

## Entrada / salida
- Entrada: arreglo float32 (28, 28, 1) normalizado entre 0 y 1.
- Salida: 10 valores softmax. No interpretar como probabilidades calibradas.

## Limitaciones
- No entrenado para fotografías reales, fondos complejos ni imágenes de mayor resolución.
- No aplicar directamente a decisiones comerciales automatizadas sin validación externa.
- El rendimiento en Fashion-MNIST no garantiza el mismo comportamiento bajo domain shift.

## Reproducibilidad
- Semilla: 42
- Split: train_test_split(test_size=0.20, random_state=42, stratify=...)
- Versiones registradas en artifacts/referencias/versiones.json
- Configuraciones por experimento en cada carpeta EXP-XX/
