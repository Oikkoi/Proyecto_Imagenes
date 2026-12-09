# Proyecto Final: Reconstrucción automática de mosaicos de parches
**Para hacer este proyecto, fueron utilizadas las librerías `numpy` y `skimage` (módulo `io`). Además, se usaron los módulos de la librería estándar `argparse`, `json`, `csv`, `time`, `random`, `os` y `pathlib`.**

El programa recibe una imagen RGB de 8 bits formada por una grilla de R filas y C columnas de parches rectangulares, permutados aleatoriamente y separados por franjas de ceros de ancho `d` (con `d` en {0, 1, 3, 5}), y reconstruye el orden original de los parches. El valor de `d` **no** se entrega al ensamblador, sino que se estima automáticamente a partir de la imagen. No se utiliza ningún método de machine learning.

**Convención de índices:** todo lo que ve el usuario (anclaje, `P_hat`, `P_GT`) usa índices **desde 1**. El anclaje `(rs, cs) -> (rt, ct)` indica que la pieza que está en la posición `(rs, cs)` del mosaico de entrada va en la posición `(rt, ct)` de la imagen reconstruida. Cada elemento de `P_hat` es el identificador `k = (rs - 1)*C + cs` de la pieza de entrada que quedó en esa posición. Internamente, dentro de `Resolvedor`, los índices se pasan a base 0 y al final se suma 1 a la grilla para entregar `P_hat`.

## Instalación y dependencias
Se necesita Python 3.9 o superior. Desde la carpeta del repositorio:
```
pip install -r requirements.txt
```
`requirements.txt` contiene solamente `numpy` y `scikit-image`.

## Resumen de los archivos
- `randomizador.py`: genera un mosaico desordenado y su ground truth a partir de una imagen cualquiera.
- `estimador_d.py`: estima `d` y extrae los parches del mosaico.
- `compatibilidad.py`: descriptor de bordes y costos de unión horizontal y vertical.
- `resolvedor.py`: estrategia de ensamblaje (clase `Resolvedor`).
- `ensamblar.py`: **punto de entrada del ensamblador**.
- `interpolacion.py`: rellena las franjas de ceros, solo para visualizar.
- `evaluador.py`: calcula `A_pos` y `A_adj` usando el ground truth.
- `benchmark.py`: corre muchos casos aleatorios y resume las métricas.
- `main.py`: randomiza, ensambla y evalúa en un solo comando.

# Randomizador (`randomizador.py`):
**Para hacer esta parte, se utilizaron las librerías `numpy` y `skimage`.**

Se definieron las siguientes funciones:
1. *verificar_imagen*: Recibe como argumento la ruta de la imagen en formato *str*. Usa `os.path.join` junto a `os.path.dirname(__file__)`, por lo que una ruta relativa se interpreta **relativa a `randomizador.py`** (una ruta absoluta funciona igual). Revisa que el archivo exista y lo lee con la función `imread` del módulo `io` de `skimage`. Levanta un **ValueError** si el archivo no existe, si la imagen no tiene tres canales o si su tipo de dato no es `uint8`. Retorna el tensor de la imagen.

2. *verificar_medidas*: Recibe la imagen, `R`, `C` y `d`. Revisa que `R` y `C` pertenezcan a (4, 5, 6, 7, 8, 9) y que `d` pertenezca a (0, 1, 3, 5). Luego calcula el tamaño de cada celda como `s_alto = alto // R` y `s_ancho = ancho // C`, y el tamaño útil del parche como `s - d`. Si el alto o el ancho del parche quedan fuera del rango entre 64 y 512 píxeles, levanta un **ValueError**, de modo que la configuración se rechaza explícitamente. Retorna una tupla con el tamaño de celda, el tamaño de parche y la tupla `(R, C, d)`.

3. *generar_mosaico*: Recibe la imagen, la tupla retornada por *verificar_medidas* y la semilla. Primero hace un crop centrado de dimensiones `H = R*s_alto` y `W = C*s_ancho`, y crea un lienzo de ceros con `np.zeros` de ese tamaño. Define el margen como `d // 2`, de manera que quedan `d // 2` píxeles de cero antes del parche y `d - d // 2` después. Genera la permutación con `np.random.default_rng(seed).permutation`, por lo que el resultado es reproducible al fijar la semilla. Luego, con un bucle `for` sobre la permutación, copia cada parche útil a su nueva posición en el lienzo y guarda en `matriz_identificadores` el identificador `k + 1` de la posición que ocupó en el mosaico desordenado. Finalmente sortea el anclaje con la misma semilla (en base 1). Retorna el mosaico, la matriz de identificadores (que es el ground truth `P_GT`) y la tupla del anclaje `((rs, cs), (rt, ct))`.

## Uso de `randomizador.py`:
Se ejecuta desde la terminal con los argumentos obligatorios imagen, `R`, `C` y `d`:
```
python randomizador.py imagen.jpg 6 7 3 --seed 1 --salida caso1
```
Los parámetros opcionales son `--seed` (por defecto `0`) y `--salida`, la carpeta donde se guardan los resultados (por defecto, la carpeta actual).

Genera tres archivos en la carpeta de salida: `mosaico.png` (la entrada del ensamblador), `referencia.npz` (que contiene **solamente** `P_GT`) y `anclaje.json` (con `rs`, `cs`, `rt`, `ct` y los parámetros usados). El anclaje se guarda en un archivo aparte porque es una entrada legítima del ensamblador, mientras que el ground truth nunca debe ser accesible para él. Además imprime en pantalla los cuatro números del anclaje.

# Estimación de d y extracción de parches (`estimador_d.py`):
**Para hacer esta parte, se utilizó la librería `numpy`.**

Se definieron las siguientes funciones:
1. *estimar_d*: Recibe el mosaico, `R` y `C`. Si las dimensiones del mosaico no son divisibles por la grilla, levanta un **ValueError**. Calcula el tamaño de celda y usa `reshape` para ordenar el mosaico con ejes (fila de celda, fila local, columna de celda, columna local, RGB). Luego prueba los valores de `d` en el orden (5, 3, 1, 0), saltándose los que dejarían parches fuera del rango de 64 a 512 píxeles. Para cada candidato, extrae las franjas superior, inferior, izquierda y derecha de **todas** las celdas a la vez (con `q = d // 2` píxeles antes y `d - q` después del parche) y usa `np.any` para revisar si hay algún valor distinto de cero. El primer `d` cuyas franjas son completamente cero en todas las celdas es el valor estimado. Como se exige que las franjas sean cero simultáneamente en las R*C celdas, una línea o un bloque negro que aparezca en el contenido de la imagen no basta para engañar al estimador. Si ningún valor es compatible, levanta un **ValueError**.

2. *extraer_parches*: Recibe el mosaico, `R`, `C` y `d`. Calcula el tamaño útil del parche y crea con `np.empty` un arreglo de forma `(R*C, p_h, p_w, 3)`. Con dos bucles `for` anidados (filas y columnas) copia cada parche usando slicing simple, saltándose los `q` píxeles de cero iniciales. El parche de la celda `(r, c)` queda en el índice `r*C + c` (base 0), es decir, el identificador de la convención es ese índice más 1.

# Compatibilidad (`compatibilidad.py`):
**Para hacer esta parte, se utilizó la librería `numpy`.**

Se definieron las siguientes funciones:
1. *_perfil*: Recibe una fila o columna de borde, la fila o columna interior (la tercera desde el borde) y un signo. Convierte el borde a `float32` y calcula el gradiente como `signo * (borde - interior) / 2`. El signo se escoge de manera que el gradiente de los cuatro lados quede medido en la misma dirección (hacia la derecha para los lados izquierdo y derecho, hacia abajo para los lados superior e inferior). Retorna el par (borde, gradiente).

2. *describir_bordes*: Recibe el arreglo de parches y retorna un diccionario con el perfil de los cuatro bordes (`izquierdo`, `derecho`, `superior` e `inferior`) de todos los parches, usando slicing sobre los ejes de fila y columna.

3. *costos_uniones*: Recibe el perfil del borde del parche que "sale" (el de la derecha o el de abajo), el perfil del borde del parche que "entra" y `d`. Como entre dos parches vecinos hay `d` píxeles perdidos, extrapola el color de cada borde hacia la mitad de la franja: `color_s = B_s + mitad * G_s` y `color_e = B_e - mitad * G_e`, con `mitad = 0.5 * (d + 1) / 2`. Luego, para cada parche `i` calcula (con `np.abs` y `mean`) la diferencia de color extrapolado y la diferencia de gradiente contra todos los demás parches, y suma ambas. Rellena la diagonal con infinito usando `np.fill_diagonal`, ya que un parche no puede ser vecino de sí mismo. Retorna una matriz de costos de tamaño N x N, donde la posición `[i, j]` es el costo de poner el parche `j` a continuación del parche `i`.

4. *calcular_costos*: Recibe los parches y `d`. Llama a *describir_bordes* y a *costos_uniones* dos veces: con los bordes derecho e izquierdo para obtener la matriz horizontal `D_H`, y con los bordes inferior y superior para obtener la matriz vertical `D_V`. Retorna ambas matrices.

# Resolvedor (`resolvedor.py`):
**Para hacer esta parte, se utilizó la librería `numpy` y el módulo `time` para medir los tiempos de cada etapa.**

Se definió la clase `Resolvedor`, que recibe la imagen, `R`, `C` y el anclaje (opcional) en base 1, y lo guarda en base 0. Sus atributos principales son `d`, `parches`, `D_H`, `D_V`, `P_hat`, `final_img` y el diccionario `tiempos`. Sus métodos son:
1. *estimar_d*: Llama a la función *estimar_d* de `estimador_d.py` y guarda el tiempo que demoró.

2. *normalizar_costos*: Recibe una matriz de costos. Usa `np.partition` para obtener el segundo menor valor de cada fila y de cada columna (el menor es el mejor vecino, por lo que se usa el segundo como referencia) y divide cada costo por el mínimo entre ambos. De esta forma un costo bajo solo es relevante si destaca respecto de las demás opciones. La diagonal vuelve a quedar en infinito.

3. *celdas_frontera*: Recibe la grilla (con -1 en las celdas vacías) y retorna la lista de celdas vacías que tienen al menos un vecino arriba, abajo, a la izquierda o a la derecha que ya fue ubicado.

4. *energia_total*: Recibe la grilla y las matrices `D_H` y `D_V`. Usa indexación avanzada de `numpy` para sumar el costo de todas las uniones horizontales y verticales de la grilla. Retorna un float, y es la función que se minimiza.

5. *seleccionar_semillas*: Se usa solo en el modo sin anclaje. Calcula un puntaje para cada parche como la desviación estándar de sus cuatro bordes (con `np.std`) dividida por la suma de sus mejores costos normalizados, y retorna los índices de los `k` parches con mayor puntaje, es decir, los más informativos.

6. *refinar_2opt*: Recibe la grilla, las matrices de costos y un booleano `permitir_mover_ancla`. Recorre todos los pares de posiciones (excluyendo la del anclaje si no se permite moverlo), intercambia las piezas y compara el costo de las uniones que tocan a ambas posiciones antes y después (descontando la unión compartida cuando son vecinas, para no contarla dos veces). Si el intercambio baja el costo, lo mantiene, y si no, lo revierte. Repite hasta que ningún intercambio mejora la grilla.

7. *reconstruir_imagen*: Recibe la grilla final y crea con `np.zeros` un lienzo del mismo tamaño que el mosaico de entrada. Copia cada parche en su celda (dejando las franjas en cero) y retorna la imagen reconstruida.

8. *ensamblar_flotante*: Se usa solo en el modo sin anclaje. Parte de una semilla ubicada al centro de un lienzo de tamaño `(2R-1) x (2C-1)` y va agregando piezas una a una, restringiendo las celdas posibles para que el rectángulo ocupado nunca supere R x C. Al final recorta ese rectángulo y lo retorna.

9. *alinear_cortes_ciclicos*: Se usa solo en el modo sin anclaje. Busca la columna y la fila donde la unión es más costosa y rota la grilla con `np.roll` para dejar ese corte en el borde.

10. *resolver_imagen*: Es el método principal. Recibe `n_semillas` (por defecto 6). Estima `d` si no se ha hecho, extrae los parches con *extraer_parches*, calcula `D_H` y `D_V` con *calcular_costos* y las normaliza. Luego:
    - **Con anclaje:** ubica la pieza del anclaje en su posición `(rt, ct)` de la grilla de R x C. En cada paso toma las celdas de la frontera y, para cada una, calcula el costo normalizado promedio de cada pieza restante respecto de sus vecinos ya ubicados. Con los dos mejores candidatos `c1` y `c2` calcula el puntaje `(0.7*c1 + 0.3*c1/c2) / (1 + 0.15*(n_vecinos - 1))` (más un desempate mínimo con el costo sin normalizar), de modo que se prefiere una pieza claramente mejor que la segunda y una celda con más vecinos. Ubica el par (celda, pieza) de menor puntaje y repite hasta llenar la grilla. Finalmente aplica *refinar_2opt* sin mover el anclaje.
    - **Sin anclaje (modo experimental):** repite *ensamblar_flotante*, *refinar_2opt*, *alinear_cortes_ciclicos* y otro *refinar_2opt* para cada una de las `n_semillas` semillas, y se queda con la grilla de menor energía.

    Guarda `P_hat` (la grilla más 1), la imagen reconstruida y los tiempos de cada etapa. Retorna la imagen reconstruida, `P_hat` y `d`.

11. *interpolar*: Llama a *interpolar_huecos* sobre la imagen reconstruida y retorna la versión visual, sin modificar `final_img`.

# Ensamblador (`ensamblar.py`):
**Para hacer esta parte, se utilizaron las librerías `numpy` y `skimage`.**

Es el punto de entrada oficial del ensamblador. Se definieron las siguientes funciones:
1. *ensamblar*: Recibe la imagen, `R`, `C` y el anclaje `((rs, cs), (rt, ct))` o `None`. Crea un `Resolvedor`, llama a *resolver_imagen* y retorna un diccionario con `P_hat`, el valor de `d` estimado, la imagen reconstruida, la imagen interpolada y los tiempos.

2. *main*: Lee los argumentos de la terminal con `argparse`, lee la imagen con `imread` de `skimage` y revisa que sea RGB de 8 bits (si trae canal alpha, se descarta). Llama a *ensamblar* y guarda los resultados en la carpeta de salida.

## Uso de `ensamblar.py`:
El ensamblador solo recibe la imagen, `R`, `C` y el anclaje. No hay parámetros que ajustar por imagen, ya que `d` se estima solo.
```
python ensamblar.py mosaico.png R C --ancla rs cs rt ct --salida salida
python ensamblar.py mosaico.png R C --sin-ancla
```
Es **necesario** entregar `--ancla` con cuatro enteros (en base 1) o `--sin-ancla`; si no se entrega ninguno, el programa se detiene con un error. `--salida` es opcional (por defecto, `salida`). El modo `--sin-ancla` es experimental y no tiene la misma exactitud que el modo principal.

Los archivos que se guardan en la carpeta de salida son:
- `P_hat.npy`: matriz de orden estimado de tamaño R x C.
- `reconstruida.png`: parches reordenados, con las mismas dimensiones de la entrada y las franjas en cero.
- `interpolada.png`: versión visual con las franjas interpoladas.
- `diagnostico.json`: `R`, `C`, `d` estimado, modo, anclaje y los tiempos (`estimar_d`, `compatibilidad`, `ensamblaje` y `total`).

# Interpolación (`interpolacion.py`):
**Para hacer esta parte, se utilizó la librería `numpy`.**

Se definió la función:
1. *interpolar_huecos*: Recibe la imagen reconstruida, `R`, `C` y `d`. Si `d` es 0, retorna una copia de la imagen. En caso contrario, calcula el tamaño de cada celda y los píxeles de cero antes y después del parche, y convierte la imagen a `float32`. Primero rellena el borde exterior repitiendo el valor del borde del parche más cercano. Luego recorre las franjas verticales y rellena cada columna con una interpolación lineal entre la última columna del parche de la izquierda y la primera del de la derecha, con peso `k / (d + 1)`. Después hace lo mismo con las franjas horizontales, pero sobre todo el ancho de la imagen, de manera que los cruces entre franjas quedan interpolados de forma bilineal. Finalmente usa `np.rint` y `np.clip` para volver al rango de 0 a 255 y retorna la imagen con el tipo de dato original. La interpolación es solo para visualizar y no se usa en la evaluación.

## Uso de `interpolacion.py`:
Se puede ejecutar el archivo desde la terminal para interpolar una imagen ya reconstruida:
```
python interpolacion.py reconstruida.png R C d --salida interpolada.png
```
`--salida` es opcional (por defecto, `interpolada.png`).

# Evaluador (`evaluador.py`):
**Para hacer esta parte, se utilizó la librería `numpy`.**

Se definieron las siguientes funciones:
1. *adyacencias*: Recibe una matriz de orden y retorna dos conjuntos (`set`): los pares (izquierda, derecha) de las uniones horizontales y los pares (arriba, abajo) de las verticales, construidos con `zip` sobre versiones desplazadas de la matriz.

2. *evaluar*: Recibe `P_hat` y `P_GT`. Levanta un **ValueError** si no son matrices del mismo tamaño o si alguna no contiene exactamente una vez cada identificador de 1 a R*C. Calcula `A_pos` como la fracción de posiciones donde ambas matrices coinciden (con `np.count_nonzero`) y `A_adj` como la cantidad de adyacencias verdaderas recuperadas (la intersección de los conjuntos de *adyacencias*) dividida por `R(C-1) + (R-1)C`. Retorna el par `(A_pos, A_adj)`.

## Uso de `evaluador.py`:
Al ejecutarlo, primero corre tres pruebas automáticas de la función *evaluar* (una reconstrucción correcta, un desplazamiento circular de una columna y una transposición). Luego evalúa los casos entregados por la terminal como pares `P_hat.npy referencia.npz`:
```
python evaluador.py salida/P_hat.npy caso1/referencia.npz
python evaluador.py P_hat1.npy ref1.npz P_hat2.npy ref2.npz
```
Si no se entregan argumentos, usa `salida/P_hat.npy` y `referencia.npz` ubicados en la carpeta de `evaluador.py`. Imprime `A_pos` y `A_adj` de cada caso y la cantidad de reconstrucciones completamente correctas (`A_pos = 1`). Esta rutina es la **única** que lee el ground truth, y solo se usa después de terminar el ensamblado.


# Ejecución simple (`main.py`):
**Para hacer esta parte, se utilizaron las librerías `numpy` y `skimage`.**

Se definió la función *main*, que recibe una imagen **original** (no un mosaico), `R`, `C` y `d`, y ejecuta todo el proceso en orden: usa *verificar_imagen*, *verificar_medidas* y *generar_mosaico* para crear el problema, llama a *ensamblar* entregándole **solamente** el mosaico, `R`, `C` y el anclaje, y recién después usa *evaluar* con el ground truth.

## Uso de `main.py`:
```
python main.py imagen.jpg R C d [--seed 0] [--salida resultados_main] [--sin-ancla]
```
`d` es el interleave que se quiere simular, no se le entrega al ensamblador. Imprime `A_pos`, `A_adj`, `d` real y estimado y el tiempo total, y guarda en la carpeta de salida `mosaico.png`, `reconstruida.png`, `interpolada.png`, `P_hat.npy`, `referencia.npz` y `diagnostico.json`. Sirve para probar rápido y para la demostración, pero el punto de entrada oficial del ensamblador es `ensamblar.py`.

# Ejemplo completo
Desde la carpeta del repositorio, con un entorno donde ya se instalaron las dependencias:
```
python randomizador.py imagen.jpg 6 7 3 --seed 1 --salida caso1
python ensamblar.py caso1/mosaico.png 6 7 --ancla 3 6 4 4 --salida caso1/salida
python evaluador.py caso1/salida/P_hat.npy caso1/referencia.npz
```
Los cuatro números después de `--ancla` son los que imprime el randomizador (también están en `caso1/anclaje.json`), por lo que cambian según la imagen y la semilla. Si todo funciona, el evaluador debe entregar `A_pos = 100%`. El mismo caso se puede correr con un solo comando usando `python main.py imagen.jpg 6 7 3 --seed 1`.

# Reproducción de los experimentos


# Declaración de uso de IA
