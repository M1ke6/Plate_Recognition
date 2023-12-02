import cv2
import numpy as np
from matplotlib import pyplot as plt


def plate_detection(image):
    """
    In this file, you need to define plate_detection function.
    To do:
        1. Localize the plates and crop the plates
        2. Adjust the cropped plate images
    Inputs:(One)
        1. image: captured frame in CaptureFrame_Process.CaptureFrame_Process function
        type: Numpy array (imread by OpenCV package)
    Outputs:(One)
        1. plate_imgs: cropped and adjusted plate images
        type: list, each element in 'plate_imgs' is the cropped image(Numpy array)
    Hints:
        1. You may need to define other functions, such as crop and adjust function
        2. You may need to define two ways for localizing plates(yellow or other colors)
    """
    hsvImage = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    minMask = np.array([7, 70, 100])
    maxMask = np.array([40, 250, 250])

    # Code for plotting h, s, v channels for color segmentation testing

    # h, s, v = hsvImage[:, :, 0], hsvImage[:, :, 1], hsvImage[:, :, 2]
    # hist_h = cv2.calcHist([h], [0], None, [256], [0, 256])
    # plt.plot(hist_h, color='r', label="hue")
    # plt.show()
    # # Isolate Saturation channel and plot its histogram
    # hist_s = cv2.calcHist([s], [0], None, [256], [0, 256])
    # plt.plot(hist_s, color='g', label="saturation")
    # plt.show()
    # # Isolate Intensity channel and plot its histogram
    # hist_v = cv2.calcHist([v], [0], None, [256], [0, 256])
    # plt.plot(hist_v, color='b', label="intensity")
    # plt.show()

    cv2.imshow('image', image)
    cv2.waitKey(0)

    mask = cv2.inRange(hsvImage, minMask, maxMask)

    medianImage = cv2.medianBlur(mask, 5)
    cv2.imshow('image', medianImage)
    cv2.waitKey(0)

    element = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    morphedImage = cv2.morphologyEx(medianImage, cv2.MORPH_CLOSE, element)

    resultMaskedImage = cv2.bitwise_and(hsvImage, hsvImage, mask=morphedImage)

    grayImage = cv2.cvtColor(cv2.cvtColor(resultMaskedImage, cv2.COLOR_HSV2RGB), cv2.COLOR_RGB2GRAY)
    contours, hierarchy = cv2.findContours(grayImage, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # cv2.drawContours(resultMaskedImage, contours, -1, (0, 255, 0), 3) #for seeing the contours
    cv2.imshow('image', resultMaskedImage)
    cv2.waitKey(0)

    # Checks for all contours how many corners it has after simplifying the contour using approxPolyDP
    rectangles = []
    for contour in contours:
        xMin = np.min(contour[:, 0, 0])
        yMin = np.min(contour[:, 0, 1])
        xMax = np.max(contour[:, 0, 0])
        yMax = np.max(contour[:, 0, 1])

        rectangle = np.array([[xMin, yMin], [xMax, yMax]])
        rectangles.append(rectangle)
        # print(rectangle)

        # epsilon = 0.04 * cv2.arcLength(contour, True)
        # approx = cv2.approxPolyDP(contour, epsilon, True)
        # if len(approx) == 4:
        #     rectangles.append(approx)
    cropped = []
    for i, rectangle in enumerate(rectangles):
        x, y, w, h = cv2.boundingRect(rectangle)
        print(w)
        print(h)
        # TODO: Add case for rotated plates
        # * 2 works better with rotated plates, but then other parts are recognized such as taillights
        if w > h * 3 and h > 20:
            cropped.append(image[y:y + h, x:x + w])

    # Crop the plate
    for crop in cropped:
        cv2.imshow('image', crop)
        cv2.waitKey(0)
    # TODO: Rotate images

    return cropped
