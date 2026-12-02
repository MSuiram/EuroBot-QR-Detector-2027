import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
from SquareDetector import SquareDetector
import matrice

is_video = False

cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)

cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cam.isOpened():
    print("Caméra non détectée, utilisation de la vidéo...")
    cam.release()
    cam = cv2.VideoCapture(r"C:\Users\mariu\OneDrive\Documents\ECAM\ECAM M1\Computer Vision\Traitement d'image\Projet\test_video.MP4")
    is_video = True

    if not cam.isOpened():
        print("Impossible d'ouvrir la vidéo")
        exit()
cv2.namedWindow("Main", cv2.WINDOW_NORMAL)

while True:

    ret, frame = cam.read()
    coords = []

    if not ret:
        if is_video:
            cam.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        else:
            break

    squares, black_doc = SquareDetector(frame)

    if len(squares) > 0:
        for square in squares:
            QRcode = matrice.window(square, frame)
            if QRcode != False:
                coords.append(QRcode)

    else:
        print("Pas de QR")

    #print(coords)

    for coord, name in coords  :
        x, y = coord
        cv2.circle(frame, (round(x), round(y)), 5, (0, 0, 255), -1)
        cv2.putText(
            frame,
            text=name,
            org=(round(x), round(y)),  # Coordonnées (x, y) du coin inférieur gauche du texte
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.0,
            color=(0, 255, 0),  # Couleur au format BGR (ici vert)
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    cv2.imshow("Main", frame)
    
    # Quitter avec ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()