def majority_vote(list_plates):
    return Plate([0, 0, 0, 0, 0, 0])


def compare_plates(plate1, plate2):
    # Compare if plates have more than 4 of the same characters
    return True


class Plate:

    def __init__(self, characters):
        self.c1 = characters[0]
        self.c2 = characters[1]
        self.c3 = characters[2]
        self.c4 = characters[3]
        self.c5 = characters[4]
        self.c6 = characters[5]
