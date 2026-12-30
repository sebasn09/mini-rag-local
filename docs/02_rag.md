# ¿Qué es RAG?

RAG significa generación aumentada por recuperación (Retrieval-Augmented Generation). Combina un sistema de búsqueda de información con un modelo de lenguaje. En lugar de reentrenar el modelo, RAG recupera fragmentos relevantes de una colección de documentos y los incluye en el contexto de la pregunta.

Un modelo de embeddings transforma textos en vectores numéricos de tal manera que los textos con significado parecido quedan próximos en el espacio vectorial. La similitud coseno mide el coseno del ángulo entre dos vectores y se usa para ordenar los fragmentos recuperados.

RAG no garantiza respuestas correctas. Si los fragmentos recuperados no contienen la respuesta, el modelo puede equivocarse o inventar información. Por eso es útil separar la búsqueda de fragmentos del paso de generación y revisar siempre qué fuentes se entregaron al modelo.

Fine-tuning y RAG resuelven necesidades distintas. RAG inyecta conocimiento documental en tiempo de inferencia sin modificar pesos. Fine-tuning actualiza los pesos de un modelo mediante nuevos ejemplos de entrenamiento y suele utilizarse para adaptar formato, estilo o comportamiento.
