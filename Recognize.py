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
    current_plates = []
    current_plates_cat3 = []
    ref_dir = read_reference_files()
    for p in plate_images:
        plate = p[0]
        image = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        binaryImage = isodata_thresholding(image)

        # cv2.imshow('image', plate)
        # cv2.waitKey(0)
        if binaryImage.shape[1] < 200:
            binaryImage = cv2.resize(binaryImage, (200, round(200 / binaryImage.shape[1] * binaryImage.shape[0])),
                                     interpolation=cv2.INTER_AREA)
            # Maybe denoising here for smaller images (tried a bit already which did not give great results
        # cv2.imshow('image', binaryImage)
        # cv2.waitKey(0)

        # Crop the characters out of the plate
        characters = segment_characters(binaryImage)

        # for c in characters:
        #     cv2.imshow('i', c)
        #     cv2.waitKey(0)
        # print(len(characters))

        # Check if exactly 6 chars are found
        newChars = []
        for c in characters:
            sum_rows = np.sum(c, axis=1)
            rows_to_remove = np.nonzero(sum_rows == 0)
            # print(rows_to_remove)
            char = np.delete(c, rows_to_remove, axis=0)
            if char.shape[1] < char.shape[0] and char.shape[0] > 0.25 * binaryImage.shape[0]:
                newChars.append(char)

        if len(newChars) != 6:
            # recognized_plates.append((recognize_characters(characters), p[1], p[2]))
            continue
        # For loop - recognise chars - separate
        recog_plate = recognize_characters(newChars, ref_dir)
        plate = Plate.Plate(recog_plate, p[1], p[2])

        voted_plate = 0
        voted_plate_cat3 = 0

        # Compare one plate in multiple frames - majority vote
        if len(current_plates) > 0:
            # If more than 3 character are the same, then it is still the same plate,
            # so add to array for majority voting and continue
            if Plate.compare_plates(current_plates[len(current_plates) - 1], plate):
                current_plates.append(plate)
                continue
            # For category 3, check if frame number is the same as previous added plate. If so, enter into elif.
            # Using a separate array to check both plates in the same frame, as the plates will be recognized as pairs,
            # so it can be assumed that the first is not like the next plate for this category.
            elif plate.frameNr == current_plates[len(current_plates) - 1].frameNr:
                if len(current_plates_cat3) > 0:
                    if Plate.compare_plates(current_plates_cat3[0], plate):
                        current_plates.append(plate)
                        continue
                    else:
                        voted_plate_cat3 = Plate.majority_vote(current_plates_cat3)
                        current_plates_cat3 = [plate]
                else:
                    current_plates_cat3.append(plate)
                    continue
            else:
                voted_plate = Plate.majority_vote(current_plates)
                current_plates = [plate]
        else:
            current_plates.append(plate)
            continue

        # Add dashes to the plate and add plate to returned array
        if voted_plate != 0:
            dashed_plate = add_dashes(voted_plate)
            if dashed_plate != "Invalid":
                recognized_plates.append((dashed_plate, voted_plate.frameNr, voted_plate.time))
        if voted_plate_cat3 != 0:
            dashed_plate = add_dashes(voted_plate_cat3)
            if dashed_plate != "Invalid":
                recognized_plates.append((dashed_plate, voted_plate_cat3.frameNr, voted_plate_cat3.time))
    if len(current_plates) != 0:
        voted_plate = Plate.majority_vote(current_plates)
        dashed_plate = add_dashes(voted_plate)
        if dashed_plate != "Invalid":
            recognized_plates.append((dashed_plate, voted_plate.frameNr, voted_plate.time))
    if len(current_plates_cat3) != 0:
        voted_plate_cat3 = Plate.majority_vote(current_plates_cat3)
        dashed_plate = add_dashes(voted_plate_cat3)
        if dashed_plate != "Invalid":
            recognized_plates.append((dashed_plate, voted_plate_cat3.frameNr, voted_plate_cat3.time))

    return recognized_plates


def read_file_char(directory):
    file_list = []
    for file in os.listdir(directory):
        filename = os.fsdecode(os.path.join(directory, file))
        ref_image = cv2.imread(filename, 0)
        file_list.append(ref_image)
    return file_list


def read_reference_files():
    charList = ['B', 'D', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'R', 'S', 'T', 'V', 'X', 'Z',
                '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    ref_dir = []
    rootDir = os.path.dirname(os.path.abspath(__file__))
    for i in charList:
        directory = os.fsencode(rootDir + '/dataset/ReferenceChars/' + i)
        ref_dir.append(read_file_char(directory))
    return ref_dir


def isodata_thresholding(image, epsilon=0.1):
    # Compute the histogram and set up variables
    hist = cv2.calcHist([image], [0], None, [256], [1, 256])
    hist = np.array(hist).flatten()

    tau = (np.min(np.nonzero(hist)) + np.max(np.nonzero(hist))) / 2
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
    return foreground


# function scans each column and if a white pixel has been found and after that a black pixel
# (disregards noise at the top of image, NOTE: there is nothing yet for noise at the bottom of the image),
# then it considers it a character. If it can't find a black pixel anymore, then it crops the character.

# NOTE: this function doesn't give the input I expected.
# Maybe a function with DFS/BFS might work to detect the blobs of black pixels
def segment_characters(binary_image):
    # Maybe make it fixed to remove 5% of border because of noise?
    borderX = int(0.05 * binary_image.shape[1])
    borderY = int(0.15 * binary_image.shape[0])
    binary_image = binary_image[borderY:binary_image.shape[0] - borderY, borderX:binary_image.shape[1] - borderX]

    sum_rows = np.sum(binary_image, axis=1)
    rows_to_remove = np.nonzero(sum_rows > 0.7 * binary_image.shape[1] * 255)
    denoised_binary_image = np.delete(binary_image, rows_to_remove, axis=0)

    # Column removal does have some problems with letters like H and T.
    # sum_cols = np.sum(binary_image, axis=0)
    # cols_to_remove = np.nonzero(sum_cols > 0.9 * binary_image.shape[0] * 255)
    # denoised_binary_image = np.delete(denoised_binary_image, cols_to_remove, axis=1)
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
            if character.shape[0] / character.shape[1] < 5:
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
                if character.shape[0] / character.shape[1] < 5:
                    characters.append(character)
                character = []
    return characters


def calc_recognition_score(directory, c_image, char):
    scores = []
    for ref_image in directory:
        res_ref = cv2.resize(ref_image, (c_image.shape[1], c_image.shape[0]))
        scores.append((int(np.sum(cv2.bitwise_xor(res_ref, c_image))), char))
    arr1 = np.array([a[0] for a in scores])
    minVal = np.argmin(arr1)
    return scores[minVal]


def recognize_characters(characters, ref_dir):
    charList = ['B', 'D', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'R', 'S', 'T', 'V', 'X', 'Z',
                '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    plateChars = []
    for c in characters:
        scores = []
        for i in range(len(charList)):
            scores.append(calc_recognition_score(ref_dir[i], c, charList[i]))
        arr1 = np.array([a[0] for a in scores])
        minVal = np.argmin(arr1)
        char = scores[minVal][1]
        plateChars.append(char)
    return plateChars


def add_dashes(plate):
    plateList = [plate.c1, plate.c2, plate.c3, plate.c4, plate.c5, plate.c6]
    chars = ''.join(plateList)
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
        plateList.insert(4, '-')
        plateList.insert(2, '-')
        return plateList
    elif p_XX_999_X.match(chars) or p_99_XXX_9.match(chars):
        plateList.insert(5, '-')
        plateList.insert(2, '-')
        return plateList
    elif p_X_999_XX.match(chars) or p_9_XXX_99.match(chars):
        plateList.insert(4, '-')
        plateList.insert(1, '-')
        return plateList
    elif p_XXX_99_X.match(chars) or p_999_XX_9.match(chars):
        plateList.insert(5, '-')
        plateList.insert(3, '-')
        return plateList
    elif p_X_99_XXX.match(chars) or p_9_XX_999.match(chars):
        plateList.insert(3, '-')
        plateList.insert(1, '-')
        return plateList
    else:
        return "Invalid"
        # return plateList
