import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

def window(QR_coord, frame):

    width, height = 500, 500

    src = np.array([
                [0, 0],
                [width, 0],
                [width, height],
                [0, height]
            ], dtype=np.float32)
    
    dst = np.array(QR_coord, dtype=np.float32).reshape(4, 2)

    M = cv2.getPerspectiveTransform(dst, src)
    warped = cv2.warpPerspective(frame, M, (width, height))

    result, points = pickPoint(warped)

    dark_img = detect_white(warped)

    result, beQR = QRdetect(dark_img, width, height, result)

    if beQR == False:
        return False

    colors_matrice = dark_matrice(dark_img, points)

    name = compare(colors_matrice)
    if name == "None":
        return False

    if name == "?":
        # cv2.imshow(f"QR rectifie", result)
        # cv2.imshow(f"Black", dark_img)
        # print(colors_matrice)
        return False
    
    center = QRcenter(QR_coord)

    # cv2.imshow(f"QR rectifie", result)

    return center, name

def QRdetect(dark_img, width, height, result):
    beQR = True

    black_space = 50
    black_points=[
        [0+black_space, 0+black_space],
        [width-black_space, 0+black_space],
        [width-black_space, height-black_space],
        [0+black_space, height-black_space],
        [0+black_space, height/2],
        [width-black_space, height/2],
        [width/2, 0+black_space],
        [width/2, height-black_space]]

    bin_points = []

    for point in black_points:
        x, y = point
        cv2.circle(result, (round(x), round(y)), 5, (0, 255, 0), -1)
        if dark_img[round(x), round(y)] == 0:
            bin_points.append(True)
        else:
            bin_points.append(False)

    if False in bin_points:
        beQR = False

    return result, beQR


def pickPoint(img):
    a = 100
    b = 400
    c = 4

    x = np.linspace(a, b, c)
    y = np.linspace(a, b, c)
    
    xv, yv = np.meshgrid(x, y)
    
    points = np.dstack((xv, yv)).reshape(-1, 2)

    #print(points)

    result = img.copy()
    for point in points:
        x, y = point
        cv2.circle(result, (round(x), round(y)), 5, (0, 0, 255), -1)
    return result, points

def detect_white(img):

    # Conversion RGB vers niveaux de gris
    black_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Détection du blanc
    seuil = 160

    # Binarisation : blanc = 255, reste = 0
    bin = np.where(black_img <= seuil, 0, 255).astype(np.uint8)

    # Erosion
    kernel = np.ones((5,5), np.uint8)
    # black_img = cv2.erode(bin, kernel, iterations=0)
    # black_img = cv2.dilate(black_img, kernel, iterations=0)

    # cv2.imshow(f"Black", bin)

    return bin

def dark_matrice(img, points):
    colors = np.zeros((4, 4), dtype=bool)

    for k, point in enumerate(points):
        color = img[round(point[1]), round(point[0])]

        if color == 255:
            colors[k // 4, k % 4] = True
        else:
            colors[k // 4, k % 4] = False

    #print(colors)
    return colors

def compare(colors):
    rotation_colors = [
        colors,
        np.rot90(colors, 1),
        np.rot90(colors, 2),
        np.rot90(colors, -1)
    ]

    pierre = np.array([
        [True, False, True, False],
        [True, False, False, False],
        [True, False, True, True],
        [True, False, False, False]
    ])

    bas_jaune = np.array([
        [ True,  True, False, False],
        [ True,  True, False, False],
        [ True,  True, False,  True],
        [False,  True, False,  True]
        ])

    haut_jaune = np.array([
        [ True,  True, False,  True],
        [False, False, False,  True],
        [False,  True,  True, False],
        [False, False, False,  True]
        ])

    haut_bleu = np.array([
        [True,  True, False,  True],
        [False,  True, False, False],
        [False, False, False, False],
        [True,  True, False,  True]
        ])

    bas_bleu = np.array([
        [True,  True, False, True],
        [True,  True, False, True],
        [True, False, False, False],
        [False, False, True, False]
        ])

    white = np.array([
        [True,  True, True, True],
        [True,  True, True, True],
        [True, True, True, True],
        [True, True, True, True]
        ])

    black = np.array([
        [False, False, False, False],
        [False, False, False, False],
        [False, False, False, False],
        [False, False, False, False]
        ])

    for colors in rotation_colors:
        if np.array_equal(colors, white) or np.array_equal(colors, black):
            return "None"

        elif np.array_equal(colors, pierre):
            return "Pierre"

        elif np.array_equal(colors, bas_jaune):
            return "Bas Jaune"

        elif np.array_equal(colors, haut_jaune):
            return "Haut Jaune"

        elif np.array_equal(colors, bas_bleu):
            return "Bas Bleu"
        
        elif np.array_equal(colors, haut_bleu):
            return "Haut Bleu"

        
    return "?"

def QRcenter(QR_coord):
    center = [0,0]
    for corner in QR_coord:
        center += corner
    center = center/4
    return center