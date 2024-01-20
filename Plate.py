from collections import Counter


def majority_vote(list_plates):
    """
    Input: A list of Plate objects, created when reading the same license plate from multiple video frames
    Output: A single Plate object
    The function outputs the most probable plate from the given readings from the video.
    In that way it minimizes the probability of a character being misrecognized.
    """
    data = Counter(list(map(lambda plate: plate.c1, list_plates)))
    c1 = data.most_common(1)[0][0]
    data = Counter(list(map(lambda plate: plate.c2, list_plates)))
    c2 = data.most_common(1)[0][0]
    data = Counter(list(map(lambda plate: plate.c3, list_plates)))
    c3 = data.most_common(1)[0][0]
    data = Counter(list(map(lambda plate: plate.c4, list_plates)))
    c4 = data.most_common(1)[0][0]
    data = Counter(list(map(lambda plate: plate.c5, list_plates)))
    c5 = data.most_common(1)[0][0]
    data = Counter(list(map(lambda plate: plate.c6, list_plates)))
    c6 = data.most_common(1)[0][0]
    print(c1, c2, c3, c4, c5, c6)
    return Plate([c1, c2, c3, c4, c5, c6], list_plates[0].frameNr, list_plates[0].time)


def compare_plates(p1, p2):
    """
    Compare if 2 plates differ by less than 2 characters. The aim is to determine if they are similar enough to
    possibly be the same plate with some characters not recognised correctly.
    """
    same_characters = (p1.c1 == p2.c1) + (p1.c2 == p2.c2) + (p1.c3 == p2.c3) + \
                      (p1.c4 == p2.c4) + (p1.c5 == p2.c5) + (p1.c6 == p2.c6)
    return same_characters >= 4


class Plate:

    def __init__(self, characters, frameNr, timestamp):
        self.c1 = characters[0]
        self.c2 = characters[1]
        self.c3 = characters[2]
        self.c4 = characters[3]
        self.c5 = characters[4]
        self.c6 = characters[5]
        self.frameNr = frameNr
        self.time = timestamp
