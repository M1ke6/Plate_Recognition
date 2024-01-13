import cv2
import numpy as np
import scipy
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
    # TODO: try to perfect the mask for few that aren't covered that well
    # minMask = np.array([7, 70, 100])    # Decrease min of intensity to 70 works better for some less visible plates
    minMask = np.array([7, 70, 70])
    maxMask = np.array([40, 250, 250])

    # Code for plotting h, s, v channels for color segmentation testing
    # image2 = cv2.imread("dataset/img1.png", -1)
    # hsvImage = cv2.cvtColor(image2, cv2.COLOR_BGR2HSV)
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

    mask = cv2.inRange(hsvImage, minMask, maxMask)

    medianImage = cv2.medianBlur(mask, 5)
    # cv2.imshow('image', medianImage)
    # cv2.waitKey(0)

    # Apply morphology to close some gaps in the plates and then through opening removing as much noise as possible.
    element5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    element7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    morphedImage = cv2.morphologyEx(medianImage, cv2.MORPH_CLOSE, element7)
    morphedImage = cv2.morphologyEx(morphedImage, cv2.MORPH_CLOSE, element7)
    morphedImage = cv2.morphologyEx(morphedImage, cv2.MORPH_CLOSE, element7)
    morphedImage = cv2.morphologyEx(morphedImage, cv2.MORPH_OPEN, element5)
    morphedImage = cv2.morphologyEx(morphedImage, cv2.MORPH_OPEN, element5)
    morphedImage = cv2.morphologyEx(morphedImage, cv2.MORPH_OPEN, element5)

    resultMaskedImage = cv2.bitwise_and(hsvImage, hsvImage, mask=morphedImage)

    # Translated the image to grayscale, which is needed for the findContours function.
    grayImage = cv2.cvtColor(cv2.cvtColor(resultMaskedImage, cv2.COLOR_HSV2RGB), cv2.COLOR_RGB2GRAY)
    contours, hierarchy = cv2.findContours(grayImage, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # cv2.drawContours(resultMaskedImage, contours, -1, (0, 255, 0), 3)  # for seeing the contours
    # cv2.imshow('image', resultMaskedImage)
    # cv2.waitKey(0)

    # The cropped array contains the rotated images and the croppedTesting array contains the non-rotated ones
    # which are used for testing the localization part of the system.
    cropped = []
    croppedTesting = []
    # Loops through all the contours that were found and finds + stores the min and max x and y values of the contour.
    for contour in contours:
        xMin = np.min(contour[:, 0, 0])
        yMin = np.min(contour[:, 0, 1])
        xMax = np.max(contour[:, 0, 0])
        yMax = np.max(contour[:, 0, 1])

        rectangle = np.array([[xMin, yMin], [xMax, yMax]])

        # The boundingRect function finds the top left x and y coördinate of the bounding box and the width and height.
        # This is used later to crop the image if it is a plate and not some noise.
        x, y, w, h = cv2.boundingRect(rectangle)

        # The bounding box of the plate is better approximated using the minAreaRect function of the cv2 library.
        (xT, yT), (wT, hT), angle = cv2.minAreaRect(contour)

        # TODO: If possible, improve check for rotated plates
        # 1 plate in category 3 has a height of 16, which is not being recognized now, but otherwise a few taillights
        # are recognized.
        # The width and height are used to check the size of the contour whether it conforms to the standard of a plate.
        if (wT > hT * 3 and hT > 20) or (hT > wT * 3 and wT > 20):
            cropImage = image[y:y + h, x:x + w]
            croppedTesting.append(cropImage)

            # If the plate is rotated anti-clockwise, we need to subtract 90 degrees from the calculated angle
            # to get the correct orientation.
            angle = angle if (angle <= 45) else angle - 90
            cropImage = scipy.ndimage.rotate(cropImage, angle)
            # TODO: Out of plane rotation of images

            # print(angle)
            # cv2.imshow('image', cropImage)
            # cv2.waitKey(0)

            if abs(angle) >= 3:
                hypotenuse = w
                height = int(np.floor(np.sin(np.deg2rad(abs(angle))) * hypotenuse))
                cropImage = cropImage[height:cropImage.shape[0]-height, :]
                # cv2.imshow('image', cropImage)
                # cv2.waitKey(0)
            cropped.append(cropImage)
    # Crop the plate
    # for crop in croppedTesting:
    #     cv2.imshow('image', crop)
    #     cv2.waitKey(0)

    return cropped
