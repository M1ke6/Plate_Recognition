import cv2
import os

import numpy as np
import pandas as pd
import Localization
import Recognize
import json


def CaptureFrame_Process(file_path, sample_frequency, save_path):
    """
    In this file, you will define your own CaptureFrame_Process funtion. In this function,
    you need three arguments: file_path(str type, the video file), sample_frequency(second), save_path(final results saving path).
    To do:
        1. Capture the frames for the whole video by your sample_frequency, record the frame number and timestamp(seconds).
        2. Localize and recognize the plates in the frame.(Hints: need to use 'Localization.plate_detection' and 'Recognize.segmetn_and_recognize' functions)
        3. If recognizing any plates, save them into a .csv file.(Hints: may need to use 'pandas' package)
    Inputs:(three)
        1. file_path: video path
        2. sample_frequency: second
        3. save_path: final .csv file path
    Output: None
    """

    # TODO: Read frames from the video (saved at `file_path`) by making use of `sample_frequency`
    frames = []  # Might be possible and more efficient to combine arrays later
    frame_nrs = []
    timestamps = []
    cap = cv2.VideoCapture(file_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        fps = cap.get(cv2.CAP_PROP_FPS)
        sample_frames = int(fps * sample_frequency)
        frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        # The sampling of frames is adjusted to the sample frequency
        if frame_count % sample_frames == 0:
            # TODO: Implement actual algorithms for Localizing Plates
            # The frame, frame number and the timestamp are saved to write later to the output array if needed
            frames.append(Localization.plate_detection(frame))
            frame_nrs.append(frame_count)
            timestamps.append(float(frame_count) / fps)
        else:
            continue
    # TODO: Implement actual algorithms for Recognizing Characters
    recog_plates = Recognize.segment_and_recognize(frames)
    output = open(save_path, "w")
    output.write("License plate,Frame no.,Timestamp(seconds)\n")

    count = 0
    # For each recognized plate the characters of the plate, the frame number and the timestamp is written to the
    # output file
    for plate in recog_plates:
        output.write(str(plate) + "," + str(frame_nrs[count]) + "," + str(timestamps[count]) + "\n")
        count += 1

    cap.release()
    cv2.destroyAllWindows()

def CaptureFrame_Evaluation():
    # path to folder with screenshots taken in advance for testing purposes
    folder = "./dataset/TestingScreenshots/"

    hardcoded_images = []
    for filename in os.listdir(folder):
        image = cv2.imread(os.path.join(folder, filename))
        img_number = filename.split('.')[0]
        # cv2.imshow('image', image)
        # cv2.waitKey(0)

        #

        if image is not None:
            # use localization algorithm to get system coordinates and cropped licence plates
            list_cropped_images, list_coordinates = Localization.plate_detection(image)

            # read annotation JSON and get annotated coordinates
            # json_coordinates

            json_file_path = './dataset/Testing_JSON_Files/' + img_number + '.json'
            with open(json_file_path, 'r') as json_file:
                contents = json.loads(json_file.read())
                boxes = contents['boxes']
                json_coordinates = []

                for i in range(0, len(boxes)):
                    xMin = int(np.floor(float(boxes[i]['x']) - 0.5*float(boxes[i]['width'])))
                    yMin = int(np.floor(float(boxes[i]['y']) - 0.5*float(boxes[i]['height'])))
                    xMax = int(np.floor(float(boxes[i]['x']) + 0.5*float(boxes[i]['width'])))
                    yMax = int(np.floor(float(boxes[i]['y']) + 0.5*float(boxes[i]['height'])))
                    json_coordinates.append(np.array([[xMin, yMin], [xMax, yMax]]))

            for image_coordinates in list_coordinates:
                # calculate accuracy score and store in list
                score = 0.0
                for annotated_box in json_coordinates:
                    score = np.maximum(score, accuracy_score(image_coordinates, annotated_box))
                print("Score for image " + str(img_number) + ": " + str(score))

def accuracy_score(system_coordinates, annotated_coordinates):
    xMin_system = system_coordinates[0][0]
    yMin_system = system_coordinates[0][1]
    xMax_system = system_coordinates[1][0]
    yMax_system = system_coordinates[1][1]

    xMin_annotated = annotated_coordinates[0][0]
    yMin_annotated = annotated_coordinates[0][1]
    xMax_annotated = annotated_coordinates[1][0]
    yMax_annotated = annotated_coordinates[1][1]

    intersection_xmin = max(xMin_annotated, xMin_system)
    intersection_ymin = max(yMin_annotated, yMin_system)

    intersection_xmax = min(xMax_annotated, xMax_system)
    intersection_ymax = min(yMax_annotated, yMax_system)

    intersection = max(0, intersection_xmax - intersection_xmin) * max(0, intersection_ymax - intersection_ymin)

    box_area = abs((xMax_annotated - xMin_annotated) * (yMax_annotated - yMin_annotated))
    mask_area = abs((xMax_system - xMin_system) * (yMax_system - yMin_system))

    score = intersection / (box_area + mask_area - intersection)
    return score

