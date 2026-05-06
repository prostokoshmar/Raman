import sys
import os
import argparse
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
from matplotlib.patches import Rectangle
import math

#!/usr/bin/env python3
"""
totxt.py

Load a heightmap JPEG, downsample it to a desired grid (width x height) by averaging
source pixels that fall into each target cell, and save the resulting grid to a text file.

Usage:
    python totxt.py input.jpg OUT.txt 100 80
    python totxt.py input.jpg             # interactive prompt for width/height, OUT derived from input

Output format: whitespace-separated rows (one row per line), values are grayscale (0..255) floats.
"""


def aggregate_by_bins(img_arr, out_w, out_h):
    H, W = img_arr.shape
    # pixel center coordinates
    x_centers = (np.arange(W) + 0.5)
    y_centers = (np.arange(H) + 0.5)
    # bin edges that partition the image extent [0, W] and [0, H]
    x_edges = np.linspace(0.0, float(W), out_w + 1, dtype=float)
    y_edges = np.linspace(0.0, float(H), out_h + 1, dtype=float)
    # assign each source pixel column/row to a bin index 0..out_w-1 / 0..out_h-1
    col_bins = np.digitize(x_centers, x_edges) - 1
    row_bins = np.digitize(y_centers, y_edges) - 1
    # tile to full pixel grid
    col_tile = np.tile(col_bins, (H, 1))
    row_tile = np.tile(row_bins[:, None], (1, W))
    # linear bin index for each pixel
    flat_bins = (row_tile.ravel() * out_w + col_tile.ravel()).astype(np.int64)
    flat_vals = img_arr.ravel().astype(np.float64)
    n_bins = out_w * out_h
    sums = np.bincount(flat_bins, weights=flat_vals, minlength=n_bins)
    counts = np.bincount(flat_bins, minlength=n_bins)
    # avoid division by zero
    with np.errstate(invalid='ignore', divide='ignore'):
        avg = sums / counts
    avg[counts == 0] = 0.0
    return avg.reshape((out_h, out_w)), counts.reshape((out_h, out_w))

def main():
    parser = argparse.ArgumentParser(description="Convert heightmap image to averaged grid text.")
    parser.add_argument("input", help="input image (JPEG/PNG/etc)")
    parser.add_argument("output", nargs="?", help="output text file (defaults to <input>_grid.txt)")
    parser.add_argument("width", nargs="?", type=int, help="target grid width (number of columns)")
    parser.add_argument("height", nargs="?", type=int, help="target grid height (number of rows)")
    parser.add_argument("--normalize", action="store_true", help="scale output to 0..1")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print("Input file not found:", args.input, file=sys.stderr)
        sys.exit(1)

    out_path = args.output
    if out_path is None:
        base = os.path.splitext(os.path.basename(args.input))[0]
        out_path = base + "_grid.txt"

    # load image and convert to grayscale
    img = Image.open(args.input).convert("L")
    W, H = img.size
    img_arr = np.array(img, dtype=np.uint8)

    # ask for width/height if not provided
    if args.width is None or args.height is None:
        # Interactive mode: allow user to draw an ROI and preview a grid before proceeding
        print(f"Image size: {W} x {H}")

        def select_roi(image):
            fig, ax = plt.subplots()
            ax.imshow(image, cmap='gray', origin='upper')
            ax.set_title("Draw a rectangle to select ROI (click-drag). Close window when done.")
            roi = {}

            def onselect(eclick, erelease):
                x1, y1 = eclick.xdata, eclick.ydata
                x2, y2 = erelease.xdata, erelease.ydata
                if x1 is None or x2 is None or y1 is None or y2 is None:
                    return
                roi['x0'] = min(x1, x2)
                roi['x1'] = max(x1, x2)
                roi['y0'] = min(y1, y2)
                roi['y1'] = max(y1, y2)
                # draw rectangle
                ax.patches = []
                rect = Rectangle((roi['x0'], roi['y0']), roi['x1'] - roi['x0'], roi['y1'] - roi['y0'],
                                 edgecolor='red', facecolor='none', linewidth=1.5)
                ax.add_patch(rect)
                fig.canvas.draw()

            rs = RectangleSelector(ax, onselect, button=[1], spancoords='data', interactive=True)
            plt.show()
            return roi if roi else None

        roi = None
        while roi is None:
            roi = select_roi(img)
            if roi is None:
                choice = input("No ROI selected. Try again? (y/n): ").strip().lower()
                if choice != 'y':
                    print("Aborted.", file=sys.stderr)
                    sys.exit(1)

        # Crop image to ROI (integer pixel bounds) immediately so we can compute sizes
        x0f, x1f = roi['x0'], roi['x1']
        y0f, y1f = roi['y0'], roi['y1']
        x0i = max(0, int(math.floor(x0f)))
        x1i = min(W, int(math.ceil(x1f)))
        y0i = max(0, int(math.floor(y0f)))
        y1i = min(H, int(math.ceil(y1f)))
        if x1i <= x0i or y1i <= y0i:
            print("Selected ROI has zero area.", file=sys.stderr)
            sys.exit(1)
        print(f"Using ROI pixels x:{x0i}-{x1i} y:{y0i}-{y1i} -> cropped size {x1i-x0i}x{y1i-y0i}")
        cropped = img_arr[y0i:y1i, x0i:x1i]

        # Choose how to specify the output grid: explicit dimensions or cell size in source pixels
        mode = input("Specify grid as (g) width/height or (s) cell size in source pixels? [g/s]: ").strip().lower()
        try:
            if mode == 's':
                # cell size mode: ask for width/height of one grid cell in source pixels
                px_w = float(input("Enter cell width in source pixels (px per cell, X axis): ").strip())
                px_h_in = input("Enter cell height in source pixels (Y axis) or press Enter to use the same value: ").strip()
                if px_h_in == '':
                    px_h = px_w
                else:
                    px_h = float(px_h_in)
                if px_w <= 0 or px_h <= 0:
                    raise ValueError("Cell sizes must be positive")
                out_w = max(1, int(round(float(cropped.shape[1]) / px_w)))
                out_h = max(1, int(round(float(cropped.shape[0]) / px_h)))
                print(f"Computed grid: {out_w} x {out_h} from cell size {px_w:.3f} x {px_h:.3f} px")

            else:
                # fallback to explicit grid dimensions
                out_w = int(input("Desired grid width (number of X samples / columns): ").strip())
                out_h = int(input("Desired grid height (number of Y samples / rows): ").strip())
        except Exception:
            print("Invalid input for grid specification.", file=sys.stderr)
            sys.exit(1)

        # preview grid overlay and ask for confirmation
        def preview_grid(image, roi, out_w, out_h):
            fig, ax = plt.subplots()
            ax.imshow(image, cmap='gray', origin='upper')
            x0, x1 = roi['x0'], roi['x1']
            y0, y1 = roi['y0'], roi['y1']
            # draw ROI rectangle
            rect = Rectangle((x0, y0), x1 - x0, y1 - y0, edgecolor='red', facecolor='none', linewidth=1.5)
            ax.add_patch(rect)
            xs = np.linspace(x0, x1, out_w + 1)
            ys = np.linspace(y0, y1, out_h + 1)
            for x in xs:
                ax.plot([x, x], [y0, y1], color='lime', linewidth=0.8)
            for y in ys:
                ax.plot([x0, x1], [y, y], color='lime', linewidth=0.8)
            ax.set_title('Preview grid overlay. Close window to continue.')
            plt.show()

        preview_grid(img, roi, out_w, out_h)
        confirm = input("Accept this grid and proceed? (y/n): ").strip().lower()
        if confirm != 'y':
            print("Aborted by user.", file=sys.stderr)
            sys.exit(1)

    else:
        out_w = args.width
        out_h = args.height
        cropped = img_arr

    if out_w <= 0 or out_h <= 0:
        print("Width and height must be positive integers.", file=sys.stderr)
        sys.exit(1)

    sx = float(cropped.shape[1]) / out_w
    sy = float(cropped.shape[0]) / out_h
    approx_px_x = round(sx)
    approx_px_y = round(sy)
    print(f"Source image: {cropped.shape[1]}x{cropped.shape[0]}; Target grid: {out_w}x{out_h}")
    print(f"Scale factors: sx = {sx:.4f} (≈ {approx_px_x} px per cell), sy = {sy:.4f} (≈ {approx_px_y} px per cell)")

    grid, counts = aggregate_by_bins(cropped, out_w, out_h)
    if args.normalize:
        grid_min = grid.min()
        grid_max = grid.max()
        if grid_max > grid_min:
            grid = (grid - grid_min) / (grid_max - grid_min)
        else:
            grid = grid * 0.0

    # Save as text: rows from top to bottom; each row as whitespace-separated values
    np.savetxt(out_path, grid, fmt="%.6f", delimiter=" ")
    print(f"Wrote grid to {out_path}")

    # Optional quick diagnostics file
    diag_path = os.path.splitext(out_path)[0] + "_counts.txt"
    np.savetxt(diag_path, counts, fmt="%d", delimiter=" ")
    print(f"Wrote per-cell pixel counts to {diag_path}")

if __name__ == "__main__":
    main()