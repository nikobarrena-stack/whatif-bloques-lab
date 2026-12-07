# Bloques · laboratorio de aprendizaje

Hace que Bloques (whatif-arch.com/bloques) aprenda solo, cada noche, en máquinas gratuitas de GitHub. No gasta usos de Claude ni recursos de la web.

## Qué hace cada noche
1. **Motor:** baja el motor y el modelo que están publicados en la web, para afinar siempre la versión real.
2. **Imágenes:** baja hasta 400 imágenes nuevas de Wikimedia Commons, **solo con licencia CC0 o dominio público**. El autor, la licencia y el origen de cada una quedan en `data/LICENCIAS.csv`. Las imágenes se acumulan de una noche a otra.
3. **Recorte:** las recorta con los mismos modelos de Google que usa la web (MediaPipe).
4. **Ajuste:** busca, para cada tipo (persona, coche, árbol…), los parámetros con los que los bloques se parecen más al estilo dibujado a mano (`lab/refstats.json`, solo cifras) y a lo que prefiere la gente que usa la app (valoraciones anónimas).
5. **Publicación:** guarda los parámetros en `out/resultado.json`. La web los recoge sola.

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
