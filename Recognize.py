from pathlib import Path

import cv2
import numpy as np
import os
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
    recognized_plates = np.empty(len(plate_images))
    for plate in plate_images:
        image = cv2.cvtColor(plate[0], cv2.COLOR_BGR2GRAY)
        binaryImage, tau = isodata_thresholding(image)
        cv2.imshow('image', binaryImage)
        cv2.waitKey(0)

        # Crop the characters out of the plate
        characters = segment_characters(binaryImage)

        # for c in characters:
        #     cv2.imshow('i', c)
        #     cv2.waitKey(0)
        # print(len(characters))

        # Check if exactly 6 chars are found
        print(len(characters))
        if len(characters) != 6:
            continue
        newChars = []
        for c in characters:
            sum_rows = np.sum(c, axis=1)
            rows_to_remove = np.nonzero(sum_rows == 0)
            print(rows_to_remove)
            newChars.append(np.delete(c, rows_to_remove, axis=0))

        # For loop - recognise chars - separate
        plate = recognize_characters(newChars)

        # Compare one plate in multiple frames - majority vote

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
    print(plateChars)
    return plateChars
