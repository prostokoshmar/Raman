import argparse
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import griddata

#!/usr/bin/env python3
"""
map_plot.py

Read height data from a text file and plot a 2D color map (and optional contours or 3D surface).

Supported input formats:
- Grid (matrix): rows = y, columns = x, whitespace- or delimiter-separated values (height only).
- Scattered points: three columns (x y z) or (col row height). If scipy is available, scattered data
    will be interpolated to a regular grid; otherwise a triangular contour is used.

Usage:
        python map_plot.py data.txt
        python map_plot.py data.txt --delimiter ',' --contours --surface --out map.png
"""


import matplotlib.pyplot as plt



def load_data(path: Path, delim: str | None = None):
        # Try to load numeric data. If file is empty or invalid, raise.
        arr = np.loadtxt(path, delimiter=delim)
        if arr.ndim == 1:
                # single row -> treat as 1D row grid
                arr = arr[np.newaxis, :]
        return arr

def plot_grid(Z, x=None, y=None, cmap='viridis', contours=False, surface=False, out=None):
        # x: 1D increasing array of cols positions
        # y: 1D increasing array of rows positions
        ny, nx = Z.shape
        if x is None:
                x = np.arange(nx)
        if y is None:
                y = np.arange(ny)
        X, Y = np.meshgrid(x, y)
        fig = plt.figure(figsize=(8, 6))
        if surface:
                # 3D surface plot
                from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
                ax = fig.add_subplot(111, projection='3d')
                ax.plot_surface(X, Y, Z, cmap=cmap, linewidth=0, antialiased=True)
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                ax.set_zlabel('Height')
        else:
                ax = fig.add_subplot(111)
                im = ax.pcolormesh(X, Y, Z, cmap=cmap, shading='auto')
                fig.colorbar(im, ax=ax, label='Height')
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                if contours:
                        cs = ax.contour(X, Y, Z, colors='k', linewidths=0.5)
                        ax.clabel(cs, inline=1, fontsize=8)
        fig.tight_layout()
        if out:
                fig.savefig(out, dpi=150)
        else:
                plt.show()

def plot_scattered(x, y, z, method='linear', grid_res=200, cmap='viridis', contours=False, surface=False, out=None):
        # Try to make a regular grid and interpolate scattered (x,y,z) to it.
        xi = np.linspace(np.min(x), np.max(x), grid_res)
        yi = np.linspace(np.min(y), np.max(y), grid_res)
        XI, YI = np.meshgrid(xi, yi)
        if griddata is not None:
                ZI = griddata((x, y), z, (XI, YI), method=method)
                # mask NaNs outside convex hull
                mask = np.isnan(ZI)
                if np.all(mask):
                        raise RuntimeError("Interpolation failed (all grid points are NaN). Try increasing grid range or use different method.")
                plot_grid(ZI, xi, yi, cmap=cmap, contours=contours, surface=surface, out=out)
        else:
                # fallback: use triangular contour (no regular grid)
                fig = plt.figure(figsize=(8, 6))
                if surface:
                        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
                        ax = fig.add_subplot(111, projection='3d')
                        import matplotlib.tri as mtri
                        tri = mtri.Triangulation(x, y)
                        ax.plot_trisurf(tri, z, cmap=cmap, linewidth=0.2)
                        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Height')
                else:
                        import matplotlib.tri as mtri
                        ax = fig.add_subplot(111)
                        tri = mtri.Triangulation(x, y)
                        tcf = ax.tricontourf(tri, z, cmap=cmap)
                        fig.colorbar(tcf, ax=ax, label='Height')
                        if contours:
                                ax.tricontour(tri, z, colors='k', linewidths=0.5)
                        ax.set_xlabel('X'); ax.set_ylabel('Y')
                fig.tight_layout()
                if out:
                        fig.savefig(out, dpi=150)
                else:
                        plt.show()

def main():
        p = argparse.ArgumentParser(description="Plot height map from text file (grid or x y z scattered).")
        p.add_argument('file', type=Path, help='Input text file with heights.')
        p.add_argument('--delimiter', '-d', default=None, help='Delimiter for loadtxt (default: any whitespace).')
        p.add_argument('--contours', action='store_true', help='Overlay contour lines on 2D map.')
        p.add_argument('--surface', action='store_true', help='Plot 3D surface instead of 2D color map.')
        p.add_argument('--out', '-o', help='Save plot to file instead of showing.')
        p.add_argument('--grid-res', type=int, default=300, help='Resolution for interpolated grid (scattered input).')
        p.add_argument('--interp', choices=('linear', 'nearest', 'cubic'), default='linear', help='Interpolation method for scattered data (requires scipy).')
        args = p.parse_args()

        if not args.file.exists():
                print("File not found:", args.file, file=sys.stderr)
                sys.exit(2)

        data = load_data(args.file, delim=args.delimiter)

        # Determine format
        if data.ndim == 2 and data.shape[1] == 3:
                # scattered points x,y,z
                x = data[:, 0]
                y = data[:, 1]
                z = data[:, 2]
                plot_scattered(x, y, z, method=args.interp, grid_res=args.grid_res,
                                             cmap='viridis', contours=args.contours, surface=args.surface, out=args.out)
        else:
                # treat as grid of heights
                # If file has two columns but many rows and first column looks like an index, it could be x z pairs
                if data.ndim == 2 and data.shape[1] == 2 and (data.shape[0] < 100 and np.allclose(np.diff(data[:,0]), 0) is False):
                        # ambiguous: 2-column grid might be x,z pairs; assume it's a grid row if rows==1 or many cols.
                        # In most cases user provides full matrix; we'll try to detect a rectangular grid pattern.
                        # For safety, interpret as two-column scattered (x,y) where second column is height.
                        x = data[:, 0]
                        y = np.arange(len(x))  # fallback
                        z = data[:, 1]
                        plot_scattered(x, y, z, method=args.interp, grid_res=args.grid_res,
                                                     cmap='viridis', contours=args.contours, surface=args.surface, out=args.out)
                else:
                        # Regular matrix: rows are Y, columns are X
                        plot_grid(data, cmap='viridis', contours=args.contours, surface=args.surface, out=args.out)

if __name__ == '__main__':
        main()