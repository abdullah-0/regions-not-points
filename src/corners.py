import cv2
import numpy as np


def corner_detector(settings_file):
    settings = cv2.FileStorage(str(settings_file), cv2.FILE_STORAGE_READ)

    def setting(name):
        return settings.getNode(f"ORBextractor.{name}").real()

    return cv2.ORB_create(
        nfeatures=int(setting("nFeatures")),
        scaleFactor=setting("scaleFactor"),
        nlevels=int(setting("nLevels")),
        fastThreshold=int(setting("iniThFAST")),
    )


def corners_on(mask, corners):
    if not corners:
        return 0
    columns, rows = np.rint(cv2.KeyPoint_convert(corners)).astype(int).T
    return int(mask[rows, columns].sum())
