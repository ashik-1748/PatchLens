"""Original loading-bay simulation with a labeled texture and lighting change."""

import cv2 as cv
import numpy as np

DURATION = 14
FPS = 15


def swatch(seed=21):
    rng = np.random.default_rng(seed)
    colors = np.array([[25, 28, 17], [226, 245, 248], [194, 168, 10],
                       [22, 117, 253], [204, 230, 64]], np.uint8)
    return colors[rng.integers(0, len(colors), (16, 16))]


def scene():
    wall = np.full((450, 800, 3), (171, 158, 136), dtype=np.uint8)
    for x in range(0, 820, 86):
        cv.line(wall, (x, 0), (x, 330), (157, 141, 121), 2)
    cv.rectangle(wall, (0, 319), (800, 450), (91, 84, 69), -1)
    for x in range(-450, 1250, 190):
        cv.line(wall, (400 + (x - 400) // 2, 319), (x, 449), (79, 71, 56), 1)
    for x in (45, 465):
        cv.rectangle(wall, (x, 40), (x + 280, 324), (73, 63, 49), -1)
        cv.rectangle(wall, (x + 11, 53), (x + 269, 318), (117, 105, 88), -1)
        for y in range(55, 314, 14):
            cv.line(wall, (x + 12, y), (x + 268, y), (98, 87, 69), 2)
        for off in (-10, 280):
            cv.rectangle(wall, (x + off, 247), (x + off + 10, 328), (52, 185, 226), -1)
    cv.rectangle(wall, (350, 76), (438, 153), (76, 60, 36), -1)
    cv.putText(wall, "02", (356, 138), cv.FONT_HERSHEY_SIMPLEX, 2, (232, 235, 224), 4, cv.LINE_AA)
    cv.rectangle(wall, (0, 374), (799, 412), (49, 43, 34), -1)
    for x in range(0, 800, 36):
        cv.circle(wall, (x, 393), 11, (91, 86, 69), -1)
        cv.circle(wall, (x, 393), 6, (66, 64, 49), -1)
    return wall


BACKGROUND = scene()


def demo_frame(seconds):
    t = seconds % DURATION
    image = BACKGROUND.copy()
    x = int(56 + 52 * min(t, 9))
    cv.rectangle(image, (x, 202), (x + 202, 373), (99, 159, 214), -1)
    top = np.array([[x, 202], [x + 32, 178], [x + 234, 178], [x + 202, 202]])
    cv.fillConvexPoly(image, top, (132, 191, 233))
    cv.fillConvexPoly(image, np.array([[x + 202, 202], [x + 234, 178],
                                     [x + 234, 351], [x + 202, 373]]), (68, 117, 164))
    cv.rectangle(image, (x + 87, 201), (x + 115, 372), (136, 185, 228), -1)
    cv.putText(image, "PL / 14", (x + 12, 355), 0, .48, (41, 73, 103), 1, cv.LINE_AA)
    if 2.4 <= t < 8.4:
        image[225:325, x + 51:x + 151] = cv.resize(swatch(), (100, 100),
                                                  interpolation=cv.INTER_NEAREST)
    if 10 <= t < 12:
        image = cv.convertScaleAbs(image, alpha=.12)
    cv.putText(image, "SIMULATION    /    BAY 02", (22, 28), 0, .54,
               (245, 245, 245), 1, cv.LINE_AA)
    return image
