import numpy as np
import re
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from lmfit import Model, Parameters
from scipy import sparse
from scipy.sparse.linalg import spsolve


def load_xy(path, delimiter=None, skiprows=0, xcol=0, ycol=1):
    """Load two-column data (wavenumber, intensity) from a text file.

    Returns x (1D np.array), y (1D np.array)
    """
    data = None
    # try the fast path first
    try:
        data = np.loadtxt(path, delimiter=delimiter, skiprows=skiprows)
    except Exception:
        # fallback to genfromtxt which is more forgiving with irregular rows
        try:
            data = np.genfromtxt(path, delimiter=delimiter, skip_header=skiprows, dtype=float, filling_values=np.nan)
        except Exception:
            data = None

    if data is not None and data.size != 0:
        # if the file had only one line or one column, genfromtxt/loadtxt may return 1D
        if data.ndim == 1:
            if data.shape[0] > max(xcol, ycol):
                x = np.atleast_1d(data[xcol])
                y = np.atleast_1d(data[ycol])
                return x, y
            else:
                raise ValueError(f"File '{path}' does not contain enough columns")

        # now data is 2D
        ncols = data.shape[1]
        if xcol < ncols and ycol < ncols:
            x = data[:, xcol]
            y = data[:, ycol]
            # drop rows where x or y is NaN
            mask = ~np.isnan(x) & ~np.isnan(y)
            return x[mask], y[mask]

        # if requested columns are out of range, pick the first two numeric columns
        valid_cols = [i for i in range(ncols) if not np.all(np.isnan(data[:, i]))]
        if len(valid_cols) >= 2:
            x = data[:, valid_cols[0]]
            y = data[:, valid_cols[1]]
            mask = ~np.isnan(x) & ~np.isnan(y)
            return x[mask], y[mask]

    # Final fallback: parse file line-by-line and extract numeric tokens with regex.
    # This handles files with mixed text columns or inconsistent column counts.
    num_rows = []
    num_re = re.compile(r"[+-]?(?:\d*\.\d+|\d+\.?)(?:[eE][+-]?\d+)?")
    with open(path, 'r', errors='ignore') as fh:
        for i, line in enumerate(fh):
            if i < skiprows:
                continue
            # strip common comment markers
            line_strip = line.split('#', 1)[0].strip()
            if not line_strip:
                continue
            # if a delimiter is provided, try splitting first; otherwise fall back to regex
            tokens = []
            if delimiter is not None:
                parts = line_strip.split(delimiter)
                for p in parts:
                    p = p.strip()
                    if not p:
                        continue
                    try:
                        tokens.append(float(p))
                    except Exception:
                        # try regex inside token
                        m = num_re.findall(p)
                        for mm in m:
                            try:
                                tokens.append(float(mm))
                            except Exception:
                                pass
            else:
                # find all numeric substrings
                found = num_re.findall(line_strip)
                for f in found:
                    try:
                        tokens.append(float(f))
                    except Exception:
                        pass

            if tokens:
                num_rows.append(tokens)

    if not num_rows:
        raise ValueError(f"No numeric data found in '{path}'")

    # make a rectangular array padded with NaN for missing values
    maxc = max(len(r) for r in num_rows)
    arr = np.full((len(num_rows), maxc), np.nan, dtype=float)
    for i, r in enumerate(num_rows):
        arr[i, :len(r)] = r

    ncols = arr.shape[1]
    if xcol < ncols and ycol < ncols:
        x = arr[:, xcol]
        y = arr[:, ycol]
        mask = ~np.isnan(x) & ~np.isnan(y)
        return x[mask], y[mask]

    valid_cols = [i for i in range(ncols) if not np.all(np.isnan(arr[:, i]))]
    if len(valid_cols) >= 2:
        x = arr[:, valid_cols[0]]
        y = arr[:, valid_cols[1]]
        mask = ~np.isnan(x) & ~np.isnan(y)
        return x[mask], y[mask]

    raise ValueError(f"Could not find two numeric columns in '{path}'")


def baseline_als(y, lam=1e5, p=0.01, niter=10):
    """Asymmetric Least Squares baseline correction (Eilers 2004) using sparse matrices.

    Uses a (L-2) x L second-difference operator D so that D.T @ D is L x L.
    This avoids broadcasting shape errors and is efficient for large L.
    """
    L = len(y)
    if L < 3:
        return np.zeros_like(y)

    # second-difference operator (shape (L-2, L))
    diagonals = [np.ones(L), -2 * np.ones(L), np.ones(L)]
    D = sparse.diags(diagonals, [0, 1, 2], shape=(L-2, L))

    w = np.ones(L)
    for i in range(niter):
        W = sparse.diags(w, 0)
        Z = W + lam * (D.T @ D)
        # solve Z * baseline = w * y
        baseline = spsolve(Z.tocsc(), w * y)
        # update weights: asymmetry between above/below baseline
        w = p * (y > baseline) + (1 - p) * (y <= baseline)
    return baseline


def gaussian(x, amp, cen, wid):
    return amp * np.exp(-0.5 * ((x - cen) / wid) ** 2)


def sum_of_gaussians(x, *params):
    # params are [amp1, cen1, wid1, amp2, cen2, wid2, ...]
    y = np.zeros_like(x)
    for i in range(0, len(params), 3):
        amp, cen, wid = params[i:i+3]
        y = y + gaussian(x, amp, cen, np.abs(wid) + 1e-12)
    return y


def initial_guesses_from_peaks(x, y, peaks_idx):
    guesses = []
    for idx in peaks_idx:
        cen = x[idx]
        amp = y[idx]
        # estimate width from half prominence roughly -> default small fraction
        wid = (x[1] - x[0]) * 5
        guesses += [amp, cen, wid]
    return guesses


def fit_peaks(x, y, peaks_idx=None, max_peaks=5, prominence=None):
    """Detect peaks if peaks_idx is None, then fit sum of Gaussians to y using lmfit.

    Returns popt (fitted parameters as [amp, cen, wid, ...]), pcov (covariance from lmfit if available), detected_peaks_indices
    """
    if peaks_idx is None:
        # find peaks using prominence; if not provided, use a small fraction
        if prominence is None:
            prominence = np.max(y) * 0.05
        peaks_idx, _ = find_peaks(y, prominence=prominence)
        # keep only the top `max_peaks` by height
        if len(peaks_idx) > max_peaks:
            heights = y[peaks_idx]
            order = np.argsort(heights)[-max_peaks:]
            peaks_idx = peaks_idx[order]
            peaks_idx = np.sort(peaks_idx)

    if len(peaks_idx) == 0:
        return None, None, peaks_idx

    # Build composite lmfit model of Gaussians
    def _gauss(x, amp, cen, wid):
        return amp * np.exp(-0.5 * ((x - cen) / wid) ** 2)

    model = None
    params = Parameters()
    for i, idx in enumerate(peaks_idx):
        prefix = f'p{i}_'
        gmodel = Model(_gauss, prefix=prefix)
        if model is None:
            model = gmodel
        else:
            model = model + gmodel

        # initial guesses
        cen0 = x[idx]
        amp0 = y[idx]
        wid0 = (x[1] - x[0]) * 5

        params.add(f'{prefix}amp', value=float(max(amp0, 0.0)), min=0.0)
        params.add(f'{prefix}cen', value=float(cen0), min=float(x.min()), max=float(x.max()))
        params.add(f'{prefix}wid', value=float(wid0), min=max(1e-8, float(x[1] - x[0]) * 0.1), max=float(x.max() - x.min()))

    # perform fit
    try:
        result = model.fit(y, params, x=x)
    except Exception:
        return None, None, peaks_idx

    # extract parameters into popt list [amp, cen, wid, ...] in the same order
    popt = []
    n_peaks = len(peaks_idx)
    for i in range(n_peaks):
        prefix = f'p{i}_'
        amp = result.params[f'{prefix}amp'].value
        cen = result.params[f'{prefix}cen'].value
        wid = result.params[f'{prefix}wid'].value
        popt += [float(amp), float(cen), float(wid)]

    # try to get covariance matrix if available
    pcov = None
    if hasattr(result, 'covar') and result.covar is not None:
        pcov = result.covar

    return popt, pcov, peaks_idx


def plot_raman(x, y, baseline=None, popt=None, peaks_idx=None, ax=None, title_prefix=''):
    """Create a 3-panel plot:
      1) raw data
      2) baseline-corrected data with fitted sum
      3) individual fitted peaks

    If popt is None, panel 2 and 3 will omit fits.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    # Panel 1: raw
    ax1 = axes[0]
    ax1.plot(x, y, color='tab:blue', lw=1)
    ax1.set_ylabel('Intensity')
    ax1.set_title(f'{title_prefix}Raw spectrum')
    if baseline is not None:
        ax1.plot(x, baseline, color='tab:orange', lw=1)

    # baseline-corrected
    y_corr = y - (baseline if baseline is not None else 0)

    ax2 = axes[1]
    ax2.plot(x, y_corr, color='k', lw=1)
    ax2.set_ylabel('Intensity (baseline corrected)')
    ax2.set_title(f'{title_prefix}Baseline-corrected and fit')

    if popt is not None:
        y_fit = sum_of_gaussians(x, *popt)
        ax2.plot(x, y_fit, color='red', lw=1.2, label='sum fit')
        ax2.legend()

    # Panel 3: individual peaks
    ax3 = axes[2]
    ax3.plot(x, y_corr, color='0.6', lw=1)
    ax3.set_xlabel('Wavenumber')
    ax3.set_ylabel('Intensity')
    ax3.set_title(f'{title_prefix}Fitted peak components')

    if popt is not None:
        n_peaks = len(popt) // 3
        for i in range(n_peaks):
            amp, cen, wid = popt[3*i:3*i+3]
            comp = gaussian(x, amp, cen, np.abs(wid))
            ax3.plot(x, comp, lw=1.2, label=f'peak {i+1} @ {cen:.1f}')
        ax3.legend()

    if peaks_idx is not None and len(peaks_idx) > 0:
        ax1.plot(x[peaks_idx], y[peaks_idx], 'x', color='magenta')

    plt.tight_layout()
    return fig, axes


if __name__ == '__main__':
    # simple example of usage. Replace 'your_file.txt' with your actual file
    # or call functions from other scripts.
   
    path = '/Volumes/T7/Raman/Fe8S7/Fe7S8_100x VIS_633nm_600 (500nm)grating_highres.txt'
    x, y = load_xy(path)
    
    baseline = baseline_als(y, lam=1e5, p=0.01, niter=15)
    y_corr = y - baseline
    popt, pcov, peaks_idx = fit_peaks(x, y_corr, max_peaks=6, prominence=np.max(y_corr) * 0.05)
    fig, axes = plot_raman(x, y, baseline=baseline, popt=popt, peaks_idx=peaks_idx, title_prefix='')
    plt.show()
