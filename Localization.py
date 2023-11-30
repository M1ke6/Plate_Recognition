import cv2
import numpy as np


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
    cv2.imshow('image', image)
    cv2.waitKey(0)

    hsvImage = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    minMask = np.array([10, 70, 120])
    maxMask = np.array([30, 200, 200])

    mask = cv2.inRange(hsvImage, minMask, maxMask)

    medianImage = cv2.medianBlur(mask, 5)
    cv2.imshow('image', medianImage)
    cv2.waitKey(0)

    element = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    morphedImage = cv2.morphologyEx(medianImage, cv2.MORPH_CLOSE, element)

    resultMaskedImage = cv2.bitwise_and(hsvImage, hsvImage, mask=morphedImage)
    cv2.imshow('image', resultMaskedImage)
    cv2.waitKey(0)

    # TODO: Replace the below lines with your code.
    plate_images = [image, image, image]
    return plate_images
