from ultralytics import YOLO


# Codigo sacado de: https://docs.ultralytics.com/es/modes/track
model = YOLO("yolo26n.pt")



def verFrameEnTiempoReal():
    for frame in  model.track(source="videoplayback.mp4", show=True, stream=True, persist=True):
        # print(frame)
        '''
        Ejemplo de sintaxis del objeto frame, de la clase Results
        boxes: ultralytics.engine.results.Boxes object
        colors: None
        depth: None
        keypoints: None
        masks: None
        names: {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'}
        obb: None
        '''

        if frame.boxes is not None and len(frame.boxes) > 0:

            #print(frame.boxes)
        
            cajas = frame.boxes
            for i in range(len(cajas)):
                '''
                Ejemplo de sintaxis de cada caja:
                video 1/1 (frame 74/10842) /home/anavcasr@informatica.edu/EjemplosYOLO/videoplayback.mp4: 384x640 1 person, 1 chair, 30.1ms
                 ultralytics.engine.results.Boxes object with attributes:
                
                cls: tensor([ 0., 56.])
                conf: tensor([0.5681, 0.6534])
                data: tensor([[108.5063,  62.0758, 478.8778, 356.6563,   1.0000,   0.5681,   0.0000],
                                [431.7068, 224.6017, 549.5294, 357.7777,   3.0000,   0.6534,  56.0000]])
                id: tensor([1., 3.])
                is_track: True
                orig_shape: (360, 640)
                shape: torch.Size([2, 7])
                xywh: tensor([[293.6921, 209.3661, 370.3715, 294.5805],
                                    [490.6181, 291.1897, 117.8225, 133.1760]])
                xywhn: tensor([[0.4589, 0.5816, 0.5787, 0.8183],
                                    [0.7666, 0.8089, 0.1841, 0.3699]])
                xyxy: tensor([[108.5063,  62.0758, 478.8778, 356.6563],
                                    [431.7068, 224.6017, 549.5294, 357.7777]])
                xyxyn: tensor([[0.1695, 0.1724, 0.7482, 0.9907],
                                    [0.6745, 0.6239, 0.8586, 0.9938]])         
                '''
                print(f'Se ha detectado un objeto de la clase {model.names[int(cajas.cls[i])]} ,con una confianza del {cajas.conf[i]}')
                print(f'Las coordenadas son {cajas.xyxy[i].tolist()}')




# Rastreador predeterminado (TrackTrack)
# results = model.track(source="http://youtu.be/LNwODJXcvt4", show=True) Me da error de certificado... ¿será la red del centro?
#results = model.track(source="videoplayback.mp4", show=True)


# Cambiar a ByteTrack
# results = model.track(source="http://youtu.be/LNwODJXcvt4", show=True, tracker="bytetrack.yaml")

# Veamos en tiempo real
verFrameEnTiempoReal()


