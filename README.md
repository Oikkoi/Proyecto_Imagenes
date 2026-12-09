Instrucciones de ejeccucion:

Correr:
# python main.py [nombre_imagen] R C d [--seed 0] [--salida resultados_main] [--sin-ancla]
desde terminal (cambiando variables dentro de corchetes a nombres reales)

El resto de datos se obtiene al ejecutar benchmark.py
python benchmark.py test_images --n 5 --seed 0 1 2 --sin-ancla --csv resultados_sin_ancla.csv

Ejemplo de linea a correr:

python main.py test_images/catedral.avif 6 5 1 --seed 676767  --salida resultados_test.csv
(EL correr esta linea replicara la figura 1 del informe)