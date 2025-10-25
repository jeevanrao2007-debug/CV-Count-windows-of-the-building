#!/usr/bin/env python3
"""
detect_window_edges.py

Detect edges using Canny and find rectangular window-like contours.
Writes:
 - edges image (binary Canny result)
 - annotated image (original image with detected windows highlighted)
"""

import cv2
import numpy as np
import argparse
import sys

def parse_args():
    p = argparse.ArgumentParser(description="Canny + window rectangle detection")
    p.add_argument("--image", "-i", required=True, help="Input image path")
    p.add_argument("--out", "-o", default="annotated.jpg", help="Annotated output path")
    p.add_argument("--edges", "-e", default="edges.jpg", help="Canny edges output path")
    p.add_argument("--min-area", type=int, default=2000, help="Minimum contour area to consider (px)")
    p.add_argument("--th1", type=int, default=50, help="Canny threshold1 (lower)")
    p.add_argument("--th2", type=int, default=150, help="Canny threshold2 (upper)")
    p.add_argument("--blur", type=int, default=5, help="Gaussian blur kernel size (odd)")
    p.add_argument("--resize", type=int, default=1200, help="Max width/height to resize for speed (0 = keep original)")
    p.add_argument("--debug", action="store_true", help="Show debug windows (requires GUI)")
    return p.parse_args()

def resize_keep_aspect(img, max_dim):
    if max_dim <= 0: 
        return img, 1.0
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    return img, scale

def canny_edges(gray, th1, th2, blur_k=5):
    k = blur_k if blur_k % 2 == 1 else blur_k+1
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    edges = cv2.Canny(blur, th1, th2)
    # close small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.erode(edges, kernel, iterations=1)
    return edges

def find_window_like_rectangles(edges, min_area=2000):
    # find contours
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        # candidate: 4-vertex polygon
        if len(approx) == 4:
            # get bounding rect and check rectangularity/aspect ratio
            x,y,w,h = cv2.boundingRect(approx)
            aspect = float(w) / float(h) if h != 0 else 0
            rect_area = w*h
            # rectangularity: contour area should be reasonably close to bounding rect area
            rect_ratio = area / float(rect_area) if rect_area > 0 else 0
            # heuristics: aspect ratio and rect_ratio thresholds
            if 0.25 <= aspect <= 4.0 and rect_ratio > 0.3:
                rects.append((x,y,w,h,area,approx))
    # sort by area descending (largest windows first)
    rects.sort(key=lambda r: r[4], reverse=True)
    return rects

def draw_results(orig, edges, rects, scale=1.0):
    out = orig.copy()
    # overlay edges (optional): make edges red-ish on a translucent layer
    edge_col = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    mask = (edges > 0).astype("uint8") * 255
    # create translucent overlay
    overlay = out.copy()
    overlay[mask==255] = (0, 0, 255)  # red edges
    cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)

    # draw rectangles and contours
    for (x,y,w,h,area,approx) in rects:
        cv2.rectangle(out, (x,y), (x+w, y+h), (0,255,0), 2)
        # draw approximated polygon
        cv2.polylines(out, [approx], isClosed=True, color=(255,0,0), thickness=2)
        # label area and aspect
        aspect = w/h if h>0 else 0
        label = f"{int(area)} px, a={aspect:.2f}"
        cv2.putText(out, label, (x, max(y-6,10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)

    return out

def main():
    args = parse_args()
    img = cv2.imread(args.image)
    if img is None:
        print("ERROR: Could not read image:", args.image, file=sys.stderr)
        sys.exit(1)

    img_small, scale = resize_keep_aspect(img, args.resize)
    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)

    edges = canny_edges(gray, args.th1, args.th2, args.blur)
    rects = find_window_like_rectangles(edges, min_area=args.min_area)

    annotated = draw_results(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if img_small is None else img_small, edges, rects, scale=scale)

    # Save outputs (note: edges is single-channel, save as jpg/png)
    cv2.imwrite(args.edges, edges)
    cv2.imwrite(args.out, annotated)

    print(f"Saved edges -> {args.edges}")
    print(f"Saved annotated -> {args.out}")
    print(f"Found {len(rects)} rectangular candidates (area >= {args.min_area})")
    if args.debug:
        cv2.imshow("Original (resized)", img_small)
        cv2.imshow("Edges", edges)
        cv2.imshow("Annotated", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
