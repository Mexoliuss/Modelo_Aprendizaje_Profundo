# Modelo\_Aprendizaje\_Profundo

Corresponde al trabajo realizado por Lucas Gasparutti y Nicolas Mora para la materia optativa: Aprendizaje Profundo. El trabajo consiste en un modelo de Deep Learning que aprende a identificar personas a través de imágenes de sus caras.



El modelo consiste en el modelo ResNet-50, quitándole la salida lineal y agregándole una propia. La salida del modelo ResNet-50 es un vector de embedding de 2048 características. Esa salida alimenta la entrada de un modelo multicapa, que pasa de 2048 características a 512, y de 512 a la cantidad de identidades que se buscan reconocer.



En una primera instancia, las identidades son 1000, usando la base de datos de CelebA (contiene imágenes de famosos). Para esta parte, los pesos entrenables son los del MLP y, de la ResNet, los pesos desde la capa 2 hasta la salida de 2048 características.

Cada una de las 1000 identidades contaba con 30 imágenes. En cada conjunto de datos (entrenamiento, validación y testeo), se encontraban presentes todas las identidades. Esto con el fin de poder validar y probar que el modelo completo lograba reconocer las identidades con las que entrenaba.

Lo que se buscaba con esto es que el modelo ResNet-50 aprenda a identificar características de rostros que permitan definir a qué persona corresponden.

La tasa de aciertos obtenida en la validación final del modelo fue de 41,5%.



En la segunda instancia, las identidades son 13, obtenidas de una base de datos local formada con 10 imágenes por identidad. Las identidades de la base se corresponden con los desarrolladores del proyecto, y otras 11 personas colaboradoras que nos brindaron su ayuda para formar la base.

Al igual que en el caso anterior, las imágenes se distribuyen en tres conjuntos (entrenamiento, validación y pruebas). En cada uno de los conjuntos se encuentran presentes las 13 identidades.

A partir de acá, únicamente se entrenan los pesos del MLP. Los de la ResNet quedan fijos, ya que identifican características de rostros luego del fine-tuning anterior. El objetivo de esta etapa era que el modelo aprenda específicamente a reconocer a las 13 personas de la base de datos local.

Los resultados obtenidos fueron los siguientes:

&#x09;-> Tasa de aciertos: 96,15%

&#x09;-> Recall-macro: 0,9615

&#x09;-> Precision-macro: 0,9744

&#x09;-> F1-macro: 0,9550

Estos resultados nos permiten determinar que el modelo está reconociendo correctamente la gran mayoría de identidades.



Finalmente, para las pruebas quisimos proponer algo distinto. Al principio, cuando se presentaba una imagen con lo que el modelo no se entrenó, distribuía las probabilidades en las distintas identidades del modelo. Lo que buscamos hacer es que el modelo determine cuando no reconoce una imagen.

Se utilizó entonces el método de Monte-Carlo DropOut: se hacen 100 pasadas de una imagen al modelo, y se analizan las probabilidades que da como resultado. El reconocer o no la identidad se determina a través de la media y el desvió de los resultados. Si la probabilidad promedio de la identidad más probable superaba el 70% y el desvió no era mayor al 10%, entonces la identidad es reconocida. En caso de que alguna de esas condiciones no se cumpla, el modelo no afirma a que identidad pertenece la imagen.



Para las imágenes también se hizo un análisis de Grad-CAM. Esto permite ver, a través de los gradientes calculados respecto a las entradas, en qué se fija el modelo para determinar que cada imagen es de cierta identidad. Los resultados obtenidos demostraban que había una fuerte atención en el rostro de las personas. Sin embargo, también aparecían puntos calientes en fondos, lo cual deja ver un defecto en el modelo, ya que al cambiar el fondo de la imagen, la probabilidad de la identidad correcta bajaba.



A modo de conclusión, se determino que el modelo cumple con la función planteada. Sin embargo, consideramos adecuado tener en cuenta que la variabilidad de datos de la base es un componente indispensable. Para un trabajo futuro, se podrían hacer modificaciones en las imágenes de las distintas identidades y volver a entrenar el modelo, forzándolo a aprender las características invariantes de los rostros.

