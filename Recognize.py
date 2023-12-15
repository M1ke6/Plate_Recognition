import cv2
import numpy as np
import os


def segment_and_recognize(plate_images):
    """
    In this file, you will define your own segment_and_recognize function.
    To do:
        1. Segment the plates character by character
        2. Compute the distances between character images and reference character images(in the folder of 'SameSizeLetters' and 'SameSizeNumbers')
        3. Recognize the character by comparing the distances
    Inputs:(One)
        1. plate_imgs: cropped plate images by Localization.plate_detection function
        type: list, each element in 'plate_imgs' is the cropped image(Numpy array)
    Outputs:(One)
        1. recognized_plates: recognized plate characters
        type: list, each element in recognized_plates is a list of string(Hints: the element may be None type)
    Hints:
        You may need to define other functions.
    """
    for plate in plate_images:
        try:
            image = cv2.cvtColor(plate[0], cv2.COLOR_BGR2GRAY)
            binaryImage, tau = isodata_thresholding(image)
            #cv2.imshow('image', image)
            #cv2.waitKey(0)

        except IndexError:
            continue
    # This is only done to test the writing to the output file with the complete amount of results
    recognized_plates = np.empty(len(plate_images))
    recognized_plates.fill(None)
    return recognized_plates


def isodata_thresholding(image, epsilon=0.1):
    # Compute the histogram and set up variables
    # h, s, v = hsvImage[:, :, 0], hsvImage[:, :, 1], hsvImage[:, :, 2]
    # hist_h = cv2.calcHist([h], [0], None, [256], [0, 256])
    hist = cv2.calcHist([image], [0], None, [256], [1, 256])

    # plt.plot(hist, color='g')
    # plt.title('image histogram')
    # plt.show()
    hist = np.array(hist).flatten()

    tau = (np.min(np.nonzero(hist)) + np.max(np.nonzero(hist))) / 2
    print(tau)
    # tau = np.random.randint(hist.nonzero()[0][0], 256 - hist[::-1].nonzero()[0][0])
    old_tau = -2 * epsilon

    # Iterations of the isodata thresholding algorithm
    while abs(tau - old_tau) >= epsilon:
        m1 = 0
        for i in range(int(np.ceil(tau))):
            m1 += i * hist[i]
        m1 /= np.sum(hist[0:int(np.ceil(tau))])

        m2 = 0
        for i in range(int(np.ceil(tau)), len(hist) - 1):
            m2 += i * hist[i]
        m2 /= np.sum(hist[int(np.ceil(tau)):len(hist)])

        old_tau = tau
        tau = (m1 + m2) / 2.0

    s, foreground = cv2.threshold(image, tau, 255, cv2.THRESH_BINARY)
    print(tau)
    return foreground, tau
