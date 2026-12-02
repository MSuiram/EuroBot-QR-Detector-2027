
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

def calculate_area(points):
    area = 0

    for i in range(len(points)):
        j = (i + 1) % len(points)

        area += points[i][0] * points[j][1]
        area -= points[j][0] * points[i][1]

    return abs(area) / 2

def detect_white(img):

    # Conversion RGB vers niveaux de gris
    white = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Détection du blanc
    seuil_white= 195

    # Binarisation : blanc = 255, reste = 0
    white = np.where(white <= seuil_white, 0, 255).astype(np.uint8)

    # Erosion
    kernel = np.ones((3,3), np.uint8)
    white = cv2.dilate(white, kernel, iterations=0)

    return white

def detect_black(img):

    # Conversion RGB vers niveaux de gris
    black = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Détection du noir
    seuil_black= 135

    # Binarisation : noir = 255, reste = 0
    black = np.where(black >= seuil_black, 255, 0).astype(np.uint8)

    # Erosion
    kernel = np.ones((3,3), np.uint8)
    black = cv2.dilate(black, kernel, iterations=0)

    return black



def detect_squares(binary_img):

    binary_inv = cv2.bitwise_not(binary_img)

    contours, hierarchy = cv2.findContours(
        binary_img,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    squares = []

    for contour in contours:

        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approx) == 4:

            if cv2.isContourConvex(approx):

                area = cv2.contourArea(approx)

                if area > 100:
                    # Conversion en tableau NumPy de forme (4, 2)
                    square = approx.reshape(4, 2)

                    squares.append(square)

    return squares

def pickPoint(squares, black_doc):
    result = cv2.cvtColor(black_doc, cv2.COLOR_GRAY2BGR)
    for square in squares:

        cv2.drawContours(
            result,
            [square],
            -1,
            (0, 255, 0),
            3
        )

        # Afficher les 4 sommets
        for point in square:
            x, y = point
            cv2.circle(result, (x, y), 5, (0, 0, 255), -1)
    return result

def SquareDetector(img):

    white_doc = detect_white(img)
    black_doc = detect_black(img)

    squares = detect_squares(black_doc)

    return squares, black_doc


if __name__ == '__main__':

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

    # Création des fenêtres
    cv2.namedWindow("Image originale", cv2.WINDOW_NORMAL)
    cv2.namedWindow("White", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Resultat", cv2.WINDOW_NORMAL)

    while True:

        ret, frame = cam.read()

        if not ret:
            if is_video:
                cam.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break

        # Détection
        squares, black_doc = SquareDetector(frame)

        result = pickPoint(squares, black_doc)

        # Affichage des trois images
        cv2.imshow("Image originale", frame)
        cv2.imshow("White", black_doc)
        cv2.imshow("Resultat", result)

        # Quitter avec ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cam.release()
    cv2.destroyAllWindows()
