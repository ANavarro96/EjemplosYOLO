import os
import sys
import subprocess
from pathlib import Path
import cv2
from ultralytics import YOLO
BASE = Path(__file__).resolve().parent

def main():

    modeloSinEntrenar = "yolo26n.yaml"
    modeloEntrenado = "yolo26n.pt"
    numEpochs =  # En la docu se recomienda... empezar en 100!

    model = YOLO(modeloEntrenado)


    # 1) Uso las imagenes que defino en mi .yaml
    model.train(data=str(BASE / "dataParrot.yaml"), epochs=numEpochs, imgsz=640, batch=-1)

    # 2) Vamos a ver que tal predice...
    results = model.predict(
        source="train_parrot/test/images",
        conf=0.2,
        show=True,
        save = True
    )

    # Cojo la imagn del resultado, uso la librería cv2 para sacarlo por pantalla
    img = cv2.resize(results[0].plot(), (640, 640))

    cv2.imshow("Prediccion YOLO", img)
    cv2.waitKey(0)  # CUANDO PULSE UNA TECLA SE CIERRA LA IMAGEN!
    cv2.destroyAllWindows()


    print("Los resultados tienen esta forma...")
    print(results)


if __name__ == "__main__":
    main()
