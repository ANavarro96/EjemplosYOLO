# Práctica III: Entrenamiento de un modelo YOLO

Este proyecto contiene ejemplos del uso de YOLO, con la idea de entrenar un modelo de detección de objetos utilizando la librería **Ultralytics**.

---

## Librerías

Hay que instalar la librería de Ultralytics para instanciar el modelo YOLO.
Aseguraos de lanzar una terminal (con el entorno de conda activo) y lanzad

```bash
pip install ultralytics
```

---
## Resultados

Los resultados del entrenamiento (vuestros modelos) se guardarán en `runs/detect/train/`.
Si lanzáis inferencias (y usáis el parámetro de save), los resultados se guardarán en `runs/detect/predict/`.

---

## Cosas a teer en cuenta

* Algunos  PCs de clase **no tienen GPU**, el entrenamiento puede tardar varios minutos. Tened paciencia....
* Si en vurestros PCs tenéis GPU NVIDIA con CUDA, YOLO la detectará automáticamente, os irá más rápido, así como en los PCs grandes de clase
* La idea es ajustar los parámetros (`epochs`, `imgsz`, `conf`) en el script para experimentar.

---
