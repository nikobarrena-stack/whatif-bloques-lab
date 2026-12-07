# Bloques · laboratorio de aprendizaje

Hace que Bloques (whatif-arch.com/bloques) aprenda solo, cada noche, en máquinas gratuitas de GitHub. No gasta usos de Claude ni recursos de la web.

## Qué hace cada noche
1. **Motor:** baja el motor y el modelo que están publicados en la web, para afinar siempre la versión real.
2. **Imágenes:** baja hasta 400 imágenes nuevas de Wikimedia Commons, **solo con licencia CC0 o dominio público**. El autor, la licencia y el origen de cada una quedan en `data/LICENCIAS.csv`. Las imágenes se acumulan de una noche a otra.
3. **Recorte:** las recorta con los mismos modelos de Google que usa la web (MediaPipe).
4. **Ajuste:** busca, para cada tipo (persona, coche, árbol…), los parámetros con los que los bloques se parecen más al estilo dibujado a mano (`lab/refstats.json`, solo cifras) y a lo que prefiere la gente que usa la app (valoraciones anónimas).
5. **Publicación:** guarda los parámetros en `out/resultado.json`. La web los recoge sola.

## Cómo aprende (v2)
1. **Estilo + fidelidad.** Optimiza que los bloques se parezcan en sus cifras a los dibujados a mano del estudio y, a la vez, que sean fieles a la foto. La fidelidad combina precisión (lo dibujado está en la tinta firme del modelo) y exhaustividad (la tinta firme queda dibujada). Así no puede ganar inventándose líneas.
2. **Valoraciones con motivo.** Tras descargar, la app pide una nota y, si quieres, el porqué («falta detalle», «sobra detalle», «cara rara», «contorno mal»). Los totales anónimos mueven el objetivo de detalle de cada tipo.
3. **Uso real.** Lee `uso.json` de la web: solo totales anónimos de qué trazos borra la gente con la goma. Si se borran muchos trazos cortos de un tipo, esos trazos pesan más en la penalización.
4. **Búsqueda eficaz.** Usa una estrategia evolutiva con paso adaptativo por parámetro (tipo CMA-ES diagonal) sobre seis parámetros, con lotes aleatorios de imágenes en cada generación.
5. **Sin sobreajuste.** Un 20 % de las imágenes nunca se usa para entrenar. Solo se publica un cambio si mejora sobre esas imágenes, y el informe por tipo queda en `out/resultado.json`.
6. **Crece cada noche.** Cada ejecución añade imágenes nuevas, con más variedad de personas (mayores, infancia, silla de ruedas, sentadas, en bici…) y de vegetación (gramíneas, arbustos, olivos, pinos…).

## Cómo llega a la web
Sin claves ni secretos. El flujo guarda cada noche `out/resultado.json` en este repositorio. La web lo lee una vez al día desde la dirección pública de GitHub, comprueba que cada parámetro esté dentro de su rango y lo aplica con historial. Desde ALDAPPA › Apps se puede volver atrás.

## Seguridad y privacidad
- **Sin secretos ni datos personales:** solo código, cifras de estilo y el resultado.
- **Permisos mínimos:** el flujo solo puede escribir en este repositorio y no se ejecuta con pull requests de terceros.
- **Imágenes:** solo de licencia libre. Su registro (`data/LICENCIAS.csv`) vive en la caché privada de GitHub Actions; no se publica.

## Probarlo en tu ordenador
```
npm install
node lab/motor.mjs
node lab/tune.mjs --data data/prep --minutes 5
```
Mete PNG recortados (con transparencia) en `data/prep/<tipo>/`, por ejemplo `data/prep/persona/`. El resultado queda en `out/resultado.json` y no se publica nada sin `--publish`.

## Siguiente fase: GPU gratis en Kaggle (aún no preparado)
Afinar el propio modelo de dibujo, *Informative Drawings* (licencia MIT), con el estilo WHAT IF. Kaggle da unas 30 h semanales de GPU gratis. El plan:
- **Material:** fotos CC0 de esta misma carpeta, más dibujos propios del estudio y bloques aprobados de la biblioteca abierta.
- **Entrenamiento:** sin parejas foto–dibujo, como el entrenamiento original del modelo.
- **Publicación:** exportar a ONNX y cuantizar (int8 y fp16), y no publicarlo hasta que Niko lo apruebe en ALDAPPA.

## Licencias
- Solo se usan imágenes CC0 o de dominio público, con su registro de licencias.
- **No** se usan bibliotecas de pago, ni con licencia de estudiante, ni de terceros. La referencia de estilo de personas sale de la biblioteca propia del estudio, y solo como cifras.
- Los modelos son MIT (Informative Drawings) y Apache 2.0 (MediaPipe).
