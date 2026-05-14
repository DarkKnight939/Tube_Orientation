import os
import cv2
import math
import pandas as pd
import numpy as np


CSV_PATH = r"C:\Users\shirs\Downloads\annotations.csv"
IMAGE_DIR = r"C:\Users\shirs\Downloads\drive-download-20260512T165930Z-3-001"
OUTPUT_DIR = r"C:\Users\shirs\Downloads\output_visualizations"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)


def draw_rotated_box(img, cx, cy, w, h, angle_deg, color=(0, 255, 0), thickness=2):
    """
    Draw rotated rectangle.

    OpenCV uses:
    - center
    - (width,height)
    - angle in degrees

    Your annotation:
    bbox_rotation is clockwise.
    OpenCV rotation is counter-clockwise.
    """

    rect = (
        (float(cx), float(cy)),
        (float(w), float(h)),
        -float(angle_deg)  # negate because OpenCV uses CCW
    )

    box = cv2.boxPoints(rect)
    box = np.int32(box)

    cv2.drawContours(img, [box], 0, color, thickness)



grouped = df.groupby("image")

for image_name, rows in grouped:

    image_path = os.path.join(IMAGE_DIR, image_name)

    img = cv2.imread(image_path)

    if img is None:
        print(f"Could not read {image_path}")
        continue

    for _, row in rows.iterrows():

        center_x = float(row["center_x"])
        center_y = float(row["center_y"])

        bbox_x = float(row["bbox_x"])
        bbox_y = float(row["bbox_y"])

        bbox_w = float(row["bbox_w"])
        bbox_h = float(row["bbox_h"])

        bbox_rotation = float(row["bbox_rotation"])
        angle_deg = float(row["angle_deg"])

        cv2.circle(
            img,
            (int(center_x), int(center_y)),
            5,
            (0, 0, 255),
            -1
        )


        line_length = 40

        angle_rad = math.radians(angle_deg)

        # joint point
        joint_x = int(center_x - line_length * math.cos(angle_rad))
        joint_y = int(center_y + line_length * math.sin(angle_rad))

        # draw simple line from joint -> center
        cv2.line(
            img,
            (joint_x, joint_y),
            (int(center_x), int(center_y)),
            (255, 0, 0),
            2
        )

        # optional: draw joint point
        cv2.circle(
            img,
            (joint_x, joint_y),
            4,
            (0, 255, 255),
            -1
        )


        bbox_center_x = bbox_x + bbox_w / 2
        bbox_center_y = bbox_y + bbox_h / 2

        draw_rotated_box(
            img,
            bbox_center_x,
            bbox_center_y,
            bbox_w,
            bbox_h,
            bbox_rotation,
            color=(0, 255, 0),
            thickness=2
        )


        cv2.putText(
            img,
            f"{angle_deg:.1f}",
            (int(center_x) + 10, int(center_y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

    output_path = os.path.join(OUTPUT_DIR, image_name)

    cv2.imwrite(output_path, img)

    print(f"Saved: {output_path}")

print("\nDone.")