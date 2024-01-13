import re
from pathlib import Path

import cv2
import numpy as np
import os

from matplotlib import pyplot as plt

import Plate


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
    recognized_plates = []
    for plate in plate_images:

        # hsvImage = cv2.cvtColor(plate[0], cv2.COLOR_BGR2HSV)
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

        image = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        binaryImage, tau = isodata_thresholding(image)

        # print(binaryImage.shape[0])
        # print(binaryImage.shape[1])
        # cv2.imshow('image', binaryImage)
        # cv2.waitKey(0)
        if binaryImage.shape[1] < 150:
            binaryImage = cv2.resize(binaryImage, (150, round(150 / binaryImage.shape[1] * binaryImage.shape[0])),
                                     interpolation=cv2.INTER_AREA)
            # Maybe denoising here for smaller images (tried a bit already which did not give great results
        # print(binaryImage.shape[0])
        # print(binaryImage.shape[1])
        # cv2.imshow('image', binaryImage)
        # cv2.waitKey(0)

        # Crop the characters out of the plate
        characters = segment_characters(binaryImage)

        # for c in characters:
        #     cv2.imshow('i', c)
        #     cv2.waitKey(0)
        # print(len(characters))

        # Check if exactly 6 chars are found
        if len(characters) != 6:
            continue
            # recognized_plates.append(recognize_characters(characters))
        newChars = []
        for c in characters:
            sum_rows = np.sum(c, axis=1)
            rows_to_remove = np.nonzero(sum_rows == 0)
            # print(rows_to_remove)
            newChars.append(np.delete(c, rows_to_remove, axis=0))

        # For loop - recognise chars - separate
        plate = recognize_characters(newChars)

        # Compare one plate in multiple frames - majority vote

        # Add dashes to the plate and add plate to returned array
        dashed_plate = add_dashes(plate)
        # print(dashed_plate)
        recognized_plates.append(dashed_plate)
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
    # print(tau)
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

    s, foreground = cv2.threshold(image, tau, 255, cv2.THRESH_BINARY_INV)
    # print(tau)
    return foreground, tau


# function scans each column and if a white pixel has been found and after that a black pixel
# (disregards noise at the top of image, NOTE: there is nothing yet for noise at the bottom of the image),
# then it considers it a character. If it can't find a black pixel anymore, then it crops the character.

# NOTE: this function doesn't give the input I expected.
# Maybe a function with DFS/BFS might work to detect the blobs of black pixels
def segment_characters(binary_image):
    sum_rows = np.sum(binary_image, axis=1)
    rows_to_remove = np.nonzero(sum_rows > 0.7 * binary_image.shape[1] * 255)
    denoised_binary_image = np.delete(binary_image, rows_to_remove, axis=0)

    sum_cols = np.sum(binary_image, axis=0)
    cols_to_remove = np.nonzero(sum_cols > 0.9 * binary_image.shape[0] * 255)
    denoised_binary_image = np.delete(denoised_binary_image, cols_to_remove, axis=1)
    # cv2.imshow('image', denoised_binary_image)
    # cv2.waitKey(0)

    sum_cols = np.sum(denoised_binary_image, axis=0)
    character = []
    characters = []
    for idx in range(denoised_binary_image.shape[1]):
        if sum_cols[idx] > 0.01 * 255 * denoised_binary_image.shape[1]:
            character.append(denoised_binary_image[:, idx])
        elif len(character) > 0:
            # store character
            character = np.transpose(np.array(character))
            if character.shape[0] / character.shape[1] < 3:
                characters.append(character)
            character = []

    # denoise?

    if len(characters) < 6:
        character = []
        characters = []
        for idx in range(denoised_binary_image.shape[1]):
            if sum_cols[idx] > 0.02 * 255 * denoised_binary_image.shape[1]:
                character.append(denoised_binary_image[:, idx])
            elif len(character) > 0:
                # store character
                character = np.transpose(np.array(character))
                if character.shape[0] / character.shape[1] < 3:
                    characters.append(character)
                character = []

    '''
    characters = []
    oldY = 0
    minY = 0
    maxY = 0
    foundPB = False  # Is true when a row with a black pixel has been found and the next column might be of the same
    # character, if not, then it crops.
    for y in range(denoised_binary_image.shape[1]):
        foundW = False  # Is true when a white pixel has been encountered in a column
        foundB = False  # Is true when a black pixel has been encountered in a column
        for x in range(denoised_binary_image.shape[0]):
            if denoised_binary_image[x][y] == 255:
                foundW = True
            if denoised_binary_image[x][y] == 0 and foundW:
                if not foundPB:
                    minY = y  # Encounters these lines when it's the first column that belongs to a new character.
                    if minY <= oldY:  # Debugger showed bug with y restarting at 0 after reaching the end of the image.
                        return characters
                    oldY = minY
                    foundPB = True
                foundB = True
                break
        if foundW and not foundB and foundPB:
            maxY = y
            characters.append(denoised_binary_image[0:denoised_binary_image.shape[0], minY:maxY])
            foundPB = False
            
    '''
    return characters


def recognize_characters(characters):
    plateChars = []
    rootDir = os.path.dirname(os.path.abspath(__file__))
    dirRefChars = os.fsencode(rootDir + '/dataset/refSet')
    dirLetters = os.fsencode(rootDir + '/dataset/SameSizeLetters')
    dirNumbers = os.fsencode(rootDir + '/dataset/SameSizeNumbers')
    for c in characters:
        # cv2.imshow('char', c)
        # cv2.waitKey(0)
        scores = []
        for file in os.listdir(dirRefChars):
            filename = os.fsdecode(os.path.join(dirRefChars, file))
            ref_image = cv2.imread(filename, 0)
            res_ref = cv2.resize(ref_image, (c.shape[1], c.shape[0]))
            # cv2.imshow('ref', res_ref)
            # cv2.waitKey(0)
            # cv2.imshow('c', c)
            # cv2.waitKey(0)
            scores.append((int(np.sum(cv2.bitwise_xor(res_ref, c))), filename))
        # for file in os.listdir(dirNumbers):
        #     filename = os.fsdecode(os.path.join(dirNumbers, file))
        #     ref_image = cv2.imread(filename, 0)
        #     res_c = cv2.resize(c, (ref_image.shape[1], ref_image.shape[0]))
        #
        #     scores.append((int(np.sum(cv2.bitwise_xor(res_c, ref_image))), filename+": N"))
        arr1 = np.array([a[0] for a in scores])
        minVal = np.argmin(arr1)
        fileChar = scores[minVal][1]
        char = Path(fileChar).stem
        plateChars.append(char)
    # print(plateChars)
    return plateChars


def add_dashes(plate):
    # letterList = ['B', 'D', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'R', 'S', 'T', 'V', 'X', 'Z']
    # numberList = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    # c1 = plate[0]
    # c2 = plate[1]
    # c3 = plate[2]
    # c4 = plate[3]
    # c5 = plate[4]
    # c6 = plate[5]
    chars = ''.join(plate)
    # XX-XX-99
    p_XX_XX_99 = re.compile('^[a-zA-Z]{4}[0-9]{2}$', re.IGNORECASE)
    # XX-99-XX
    p_XX_99_XX = re.compile('^[a-zA-Z]{2}[0-9]{2}[a-zA-Z]{2}$', re.IGNORECASE)
    # 99-XX-XX
    p_99_XX_XX = re.compile('^[0-9]{2}[a-zA-Z]{4}$', re.IGNORECASE)
    # XX-999-X
    p_XX_999_X = re.compile('^[a-zA-Z]{2}[0-9]{3}[a-zA-Z]{1}$', re.IGNORECASE)
    # X-999-XX
    p_X_999_XX = re.compile('^[a-zA-Z]{1}[0-9]{3}[a-zA-Z]{2}$', re.IGNORECASE)
    # XXX-99-X
    p_XXX_99_X = re.compile('^[a-zA-Z]{3}[0-9]{2}[a-zA-Z]{1}$', re.IGNORECASE)
    # X-99-XXX
    p_X_99_XXX = re.compile('^[a-zA-Z]{1}[0-9]{2}[a-zA-Z]{3}$', re.IGNORECASE)
    # 999-XX-9
    p_999_XX_9 = re.compile('^[0-9]{3}[a-zA-Z]{2}[0-9]{1}$', re.IGNORECASE)
    # 9-XX-999
    p_9_XX_999 = re.compile('^[0-9]{1}[a-zA-Z]{2}[0-9]{3}$', re.IGNORECASE)
    # 99-XXX-9
    p_99_XXX_9 = re.compile('^[0-9]{2}[a-zA-Z]{3}[0-9]{1}$', re.IGNORECASE)
    # 9-XXX-99
    p_9_XXX_99 = re.compile('^[0-9]{1}[a-zA-Z]{3}[0-9]{2}$', re.IGNORECASE)
    if p_XX_XX_99.match(chars) or p_XX_99_XX.match(chars) or p_99_XX_XX.match(chars):
        plate.insert(4, '-')
        plate.insert(2, '-')
        return plate
    elif p_XX_999_X.match(chars) or p_99_XXX_9.match(chars):
        plate.insert(5, '-')
        plate.insert(2, '-')
        return plate
    elif p_X_999_XX.match(chars) or p_9_XXX_99.match(chars):
        plate.insert(4, '-')
        plate.insert(1, '-')
        return plate
    elif p_XXX_99_X.match(chars) or p_999_XX_9.match(chars):
        plate.insert(5, '-')
        plate.insert(3, '-')
        return plate
    elif p_X_99_XXX.match(chars) or p_9_XX_999.match(chars):
        plate.insert(3, '-')
        plate.insert(1, '-')
        return plate
    else:
        return "Invalid"
        # return plate
