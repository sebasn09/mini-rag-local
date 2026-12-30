# Apuntes de redes neuronales

Un perceptrón multicapa calcula combinaciones lineales de sus entradas seguidas de una función de activación no lineal, como ReLU. Sin activaciones no lineales, apilar muchas capas equivaldría matemáticamente a una única transformación lineal.

Durante el entrenamiento, la función de pérdida mide la distancia entre la salida del modelo y la etiqueta esperada. La retropropagación calcula el gradiente de la pérdida respecto a cada peso mediante la regla de la cadena. Un optimizador como Adam actualiza los pesos en dirección opuesta al gradiente multiplicado por la tasa de aprendizaje.

El sobreajuste ocurre cuando el rendimiento en los datos de entrenamiento sigue mejorando mientras que el rendimiento en validación empeora o deja de mejorar. Una práctica habitual consiste en separar entrenamiento, validación y prueba, y reservar el conjunto de prueba para una evaluación final que no guíe decisiones de hiperparámetros.
