import cv2
import os

import numpy as np
import pandas as pd
import Localization
import Recognize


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

    cap = cv2.VideoCapture(file_path)
    frames = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        fps = cap.get(cv2.CAP_PROP_FPS)
        sample_frames = int(fps * sample_frequency)
        frame_count = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        # The sampling of frames is adjusted to the sample frequency
        if frame_count % sample_frames == 0:
            # The frame, frame number and the timestamp are saved to write later to the output array if needed
            plates = Localization.plate_detection(frame)
            if len(plates) > 0:
                for plate in plates:
                    frames.append((plate, frame_count, float(frame_count) / fps))
        else:
            continue
    recog_plates = Recognize.segment_and_recognize(frames)
    output = open(save_path, "w")
    output.write("License plate,Frame no.,Timestamp(seconds)\n")

    # For each recognized plate the characters of the plate, the frame number and the timestamp is written to the
    # output file
    for p in recog_plates:
        plate = p[0]
        frame_nr = p[1]
        time = p[2]
        chars = ''.join(plate)
        output.write(str(chars) + "," + str(frame_nr) + "," + str(time) + "\n")

    cap.release()
    cv2.destroyAllWindows()
