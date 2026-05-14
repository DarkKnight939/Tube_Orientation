import os
import cv2
import numpy as np
import pandas as pd

from ultralytics import YOLO
from ultralytics import SAM

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


CSV_PATH = r"C:\Users\shirs\Downloads\annotations.csv"

IMAGE_DIR = r"C:\Users\shirs\Downloads\drive-download-20260512T165930Z-3-001"

OUTPUT_DIR = r"C:\Users\shirs\Downloads\sam_outputs"

YOLO_MODEL_PATH = r"C:\Users\shirs\Robotic_Arm\runs\detect\train-5\weights\best.pt"

os.makedirs(OUTPUT_DIR, exist_ok=True)


df = pd.read_csv(CSV_PATH)

detector = YOLO(YOLO_MODEL_PATH)

sam_model = SAM("mobile_sam.pt")


grouped = df.groupby("image")

all_errors = []

image_errors = {}


y_true = []
y_pred = []

ANGLE_THRESHOLD = 10   # prediction correct if error <= 10 deg


for image_name, rows in grouped:

    image_path = os.path.join(IMAGE_DIR, image_name)

    img = cv2.imread(image_path)

    if img is None:
        continue

    output = img.copy()


    det_results = detector(
        img,
        verbose=False
    )

    if len(det_results[0].boxes) == 0:
        continue

    boxes = det_results[0].boxes.xyxy.cpu().numpy()

    bboxes = []

    for box in boxes:

        x1, y1, x2, y2 = box

        bboxes.append([x1, y1, x2, y2])

        cv2.rectangle(
            output,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2
        )

    bboxes = np.array(bboxes)


    results = sam_model(
        source=img,
        bboxes=bboxes,
        verbose=False
    )


    if results[0].masks is not None:

        masks = results[0].masks.data.cpu().numpy()

        for mask in masks:

            mask = (mask > 0.5).astype(np.uint8)

            mask = cv2.GaussianBlur(
                mask.astype(np.float32),
                (9, 9),
                0
            )

            mask = (mask > 0.5).astype(np.uint8)

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_NONE
            )

            if len(contours) == 0:
                continue

            contour = max(contours, key=cv2.contourArea)

            M = cv2.moments(contour)

            if M["m00"] == 0:
                continue

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])


            hull = cv2.convexHull(
                contour,
                returnPoints=False
            )

            if hull is None or len(hull) < 4:
                continue

            defects = cv2.convexityDefects(
                contour,
                hull
            )

            if defects is None:
                continue

            defect_points = []

            for i in range(defects.shape[0]):

                s, e, f, d = defects[i, 0]

                far = contour[f][0]

                depth = d / 256.0

                if depth > 0.5:

                    defect_points.append(
                        (depth, far)
                    )

            if len(defect_points) < 2:
                continue

            defect_points = sorted(
                defect_points,
                key=lambda x: x[0],
                reverse=True
            )

            p1 = defect_points[0][1]
            p2 = defect_points[1][1]

            x1, y1 = p1
            x2, y2 = p2


            jx = int((x1 + x2) / 2)
            jy = int((y1 + y2) / 2)


            dx = cx - jx
            dy = cy - jy

            angle_deg = np.degrees(
                np.arctan2(
                    -dy,
                    dx
                )
            )

            angle_deg = angle_deg % 360



            best_dist = 1e9
            best_gt_angle = None

            for _, gt_row in rows.iterrows():

                gx = float(gt_row["center_x"])
                gy = float(gt_row["center_y"])

                dist = np.sqrt(
                    (cx - gx) ** 2 +
                    (cy - gy) ** 2
                )

                if dist < best_dist:

                    best_dist = dist

                    best_gt_angle = float(
                        gt_row["angle_deg"]
                    )

            if best_gt_angle is None:
                continue

            gt_angle = best_gt_angle



            error = abs(angle_deg - gt_angle)

            error = min(error, 360 - error)

            all_errors.append(error)

            if image_name not in image_errors:
                image_errors[image_name] = []

            image_errors[image_name].append(error)



            # Ground truth = always valid orientation
            y_true.append(1)

            # Prediction correct if within threshold
            if error <= ANGLE_THRESHOLD:
                y_pred.append(1)
            else:
                y_pred.append(0)


            cv2.circle(
                output,
                (jx, jy),
                4,
                (0, 0, 255),
                -1
            )

            cv2.circle(
                output,
                (cx, cy),
                3,
                (255, 255, 0),
                -1
            )

            cv2.line(
                output,
                (jx, jy),
                (cx, cy),
                (255, 0, 255),
                2
            )

            cv2.putText(
                output,
                f"{angle_deg:.1f}",
                (cx + 10, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )


    output_path = os.path.join(
        OUTPUT_DIR,
        image_name
    )

    cv2.imwrite(output_path, output)

    print(f"Saved: {output_path}")



errors = np.array(all_errors)

overall_mae = np.mean(errors)

median_error = np.median(errors)

rmse = np.sqrt(np.mean(errors ** 2))

acc_5 = np.mean(errors <= 5) * 100

acc_10 = np.mean(errors <= 10) * 100

acc_15 = np.mean(errors <= 15) * 100

acc_20 = np.mean(errors <= 20) * 100

similarities = np.cos(np.radians(errors))

mean_similarity = np.mean(similarities)


precision = precision_score(y_true, y_pred)

recall = recall_score(y_true, y_pred)

f1 = f1_score(y_true, y_pred)



print(f"Mean Angular Error (MAE): {overall_mae:.2f} deg")

print(f"Median Angular Error    : {median_error:.2f} deg")

print(f"RMSE                    : {rmse:.2f} deg")

print(f"\nAccuracy @5°  : {acc_5:.2f}%")

print(f"Accuracy @10° : {acc_10:.2f}%")

print(f"Accuracy @15° : {acc_15:.2f}%")

print(f"Accuracy @20° : {acc_20:.2f}%")

print(f"\nMean Cosine Similarity: {mean_similarity:.4f}")

print("\n==============================")
print("CLASSIFICATION METRICS")
print("==============================")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1 Score  : {f1:.4f}")

print("\nDONE.")