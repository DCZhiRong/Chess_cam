from chessboard_location.utils_chessboard import *
from chessboard_location.utils_visual import *
from chessboard_location.chessboard_finder import get_chessboard_intersections
from piece_detection.chessboard_detector import return_board_from_image
from piece_detection.utils_chess import create_chessboard_from_board_array, output_chess_board
from piece_detection.utils_yolo import load_yolo_model

import os
import argparse
from tqdm import tqdm
import time

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('path', type=str, nargs=1)
    parser.add_argument('out', type=str, nargs=1)
    parser.add_argument(
            "-r",
            "--roboflow",
            action="store_true")
    parser.add_argument(
            "-l",
            "--local",
            action="store_true")
    
    args = parser.parse_args()

    path = args.path[0]
    out_dir = args.out[0]
    isRoboflow = args.roboflow
    isLocal = args.local

    cam = cv2.VideoCapture(0)
    #frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    #frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_width = 1280
    frame_height = 720

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, 40.0, (frame_width, frame_height))


    if not isRoboflow:
        imported_model = load_yolo_model("weights/best.pt", isLocal)
    else:
        imported_model = load_yolo_model("weights/best.pt", isLocal)

    start_time = time.time()

    #if os.path.isfile(path):
    while (1):
        #img = cv2.imread(path, cv2.IMREAD_COLOR)
        ret, img = cam.read()
        if not ret:
            print("Cam error – retrying...")
            cam.release()
            cam = cv2.VideoCapture(0)
            continue
        cv2.imshow('Camera', img)
        if cv2.waitKey(1) == ord('q'):
            break
        if (time.time() - start_time % 100):
            chessboard = return_board_from_image(img, imported_model, True, isRoboflow)
            if chessboard is None:
                print("Failed")
                continue

            output_chess_board(chessboard, file_name = os.path.join(out_dir, os.path.basename(path).split('.')[0] + ".svg"), lichess = True)
# Release the capture and writer objects
    cam.release()
    out.release()
    cv2.destroyAllWindows()
        

if __name__ == "__main__":
    main()
