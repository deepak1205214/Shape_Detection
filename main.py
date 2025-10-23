import cv2
import numpy as np
import os
from collections import Counter

# -------------------------------
# 🔹 Identify shape by contour vertices
# -------------------------------
def get_shape(approx, w, h):
    sides = len(approx)
    if sides == 3:
        return "Triangle"
    elif sides == 4:
        aspect_ratio = float(w) / h
        return "Square" if 0.95 < aspect_ratio < 1.05 else "Rectangle"
    elif sides == 5:
        return "Pentagon"
    elif sides == 6:
        return "Hexagon"
    elif sides > 6:
        return "Circle"
    else:
        return "Unknown"

# -------------------------------
# 🔹 Main Shape Detection Function
# -------------------------------
def detect_shapes(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 1: Blur to reduce edge noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 2: Adaptive threshold for better binary separation
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 3
    )

    # Step 3: Morphological closing to connect broken edges
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Step 4: Find external contours
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output = image.copy()
    detected_shapes = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 400:  # ignore tiny noise regions
            continue

        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        x, y, w, h = cv2.boundingRect(approx)
        shape_name = get_shape(approx, w, h)
        detected_shapes.append(shape_name)

        # 🖤 Draw contour and label in black
        cv2.drawContours(output, [approx], -1, (0, 0, 0), 2)
        cv2.putText(output, shape_name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return output, detected_shapes

# -------------------------------
# 🔹 Main Program
# -------------------------------
if __name__ == "__main__":
    image_path = os.path.join("images", "logo_binary.jpg")
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"❌ Could not load image: {image_path}")

    result, detected_shapes = detect_shapes(image)

    counts = Counter(detected_shapes)
    print("✅ Shape Detection Complete!")
    if counts:
        print("Shapes Found:")
        for shape, count in counts.items():
            print(f"  - {shape}: {count}")
    else:
        print("No clear shapes detected — check logo contrast or background.")

    cv2.imshow("Original Image", image)
    cv2.imshow("Detected Shapes (Black Outline)", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
