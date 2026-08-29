import cv2
import numpy as np
import os
import sys

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def compare_images(img_base, img_test, area_threshold=50):
    """
    Compare two images and return difference info plus annotated images.

    :param img_base: base (reference) image (numpy array, BGR)
    :param img_test: test image (numpy array, BGR)
    :param area_threshold: minimum pixel area to trigger an alarm
    :return: dict {
        "alarm": bool,
        "boxes": [(x, y, w, h), ...],
        "annotated_base": numpy array (BGR),
        "annotated_test": numpy array (BGR),
        "aligned_test": numpy array (BGR),
        "diff_visual": numpy array (grayscale)
    }
    """
    gray_base = cv2.cvtColor(img_base, cv2.COLOR_BGR2GRAY)
    gray_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp_base, des_base = sift.detectAndCompute(gray_base, None)
    kp_test, des_test = sift.detectAndCompute(gray_test, None)

    if des_base is None or des_test is None or len(kp_base) < 4 or len(kp_test) < 4:
        blank_diff = np.zeros_like(img_base)
        return {"alarm": True, "boxes": [], "annotated_base": img_base, "annotated_test": img_test, "aligned_test": img_test, "diff_visual": blank_diff}

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des_base, des_test, k=2)

    good_matches = []
    for match_pair in matches:
        if len(match_pair) < 2:
            continue
        m, n = match_pair[:2]
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    if len(good_matches) < 4:
        blank_diff = np.zeros_like(img_base)
        return {"alarm": True, "boxes": [], "annotated_base": img_base, "annotated_test": img_test, "aligned_test": img_test, "diff_visual": blank_diff}

    src_pts = np.float32([kp_base[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_test[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)

    height, width = gray_base.shape
    img_test_aligned = cv2.warpPerspective(img_test, H, (width, height))
    gray_test_aligned = cv2.cvtColor(img_test_aligned, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(gray_base, gray_test_aligned)

    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    morphology_img = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(morphology_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    diff_boxes = []
    trigger_alarm = False
    annotated_img_base = img_base.copy()
    annotated_img_test = img_test_aligned.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > area_threshold:
            trigger_alarm = True
            x, y, w, h = cv2.boundingRect(cnt)
            diff_boxes.append((x, y, w, h))

            cv2.rectangle(annotated_img_base, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(annotated_img_base, "DIFF", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            cv2.rectangle(annotated_img_test, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(annotated_img_test, "DIFF", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    diff_colored = cv2.cvtColor(diff, cv2.COLOR_GRAY2BGR)

    return {
        "alarm": trigger_alarm,
        "boxes": diff_boxes,
        "annotated_base": annotated_img_base,
        "annotated_test": annotated_img_test,
        "aligned_test": img_test_aligned,
        "diff_visual": diff_colored
    }


def detect_and_alert_differences(base_img_path, test_img_path, output_path="result", area_threshold=50):
    if not os.path.exists(base_img_path) or not os.path.exists(test_img_path):
        print("Error: input image file not found, please check the path.")
        return False, []

    img_base = cv2.imread(base_img_path)
    img_test = cv2.imread(test_img_path)
    if img_base is None or img_test is None:
        print("Error: failed to read image, please check the file format.")
        return False, []

    result = compare_images(img_base, img_test, area_threshold)
    trigger_alarm = result["alarm"]
    diff_boxes = result["boxes"]

    if trigger_alarm:
        print(f"[SYSTEM ALERT] Differences detected in the objects! A total of {len(diff_boxes)} significant difference region(s).")
        base_out = f"{output_path}_base.jpg"
        test_out = f"{output_path}_test.jpg"
        diff_out = f"{output_path}_diff.jpg"
        cv2.imwrite(base_out, result["annotated_base"])
        cv2.imwrite(test_out, result["annotated_test"])
        cv2.imwrite(diff_out, result["diff_visual"])
        print(f"Annotated base image saved to: {base_out}")
        print(f"Annotated test image saved to: {test_out}")
        print(f"Diff heatmap saved to: {diff_out}")
    else:
        print("[INFO] The two images match perfectly; no abnormal differences found.")

    return trigger_alarm, diff_boxes


if __name__ == "__main__":
    BASE_FILE = "base.jpg"
    TEST_FILE = "test.jpg"

    if not os.path.exists(BASE_FILE) or not os.path.exists(TEST_FILE):
        print("Local test images not found, generating mock data automatically...")
        mock_base = np.ones((400, 400, 3), dtype=np.uint8) * 200
        cv2.rectangle(mock_base, (50, 50), (150, 150), (255, 0, 0), -1)
        cv2.circle(mock_base, (280, 280), 50, (0, 255, 0), -1)
        cv2.imwrite(BASE_FILE, mock_base)

        M = np.float32([[1, 0, 3], [0, 1, 3]])
        mock_test = cv2.warpAffine(mock_base, M, (400, 400), borderValue=(200, 200, 200))
        cv2.circle(mock_test, (283, 283), 51, (200, 200, 200), -1)
        cv2.line(mock_test, (50, 300), (180, 330), (0, 0, 255), 4)
        cv2.imwrite(TEST_FILE, mock_test)

    alarm, boxes = detect_and_alert_differences(BASE_FILE, TEST_FILE, "alert_output", area_threshold=40)
