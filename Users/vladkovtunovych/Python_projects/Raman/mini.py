import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import OrderedDict

# Path to your data file
filename = "/Users/vladkovtunovych/Library/Mobile Documents/com~apple~TextEdit/Documents/Untitled 2.txt"

# Ordered levels so y-axis is stable and human-readable
levels = OrderedDict([
    ("Freezing", 0),
    ("Cold", 1),
    ("Warm", 2),
    ("Getting Hot", 3),
    ("Hot", 4),
    ("Boiling", 5),
    ("Target", 6),
])

# Read the data file (expect lines: <index> <label>)
x = []
labels = []
with open(filename, "r") as f:
    for line in f:
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            xi = float(parts[0])
        except ValueError:
            continue
        lab = parts[1].strip()
        if lab in levels:
            x.append(xi)
            labels.append(lab)

if not x:
    raise SystemExit("No valid data points found to plot.")

# Sort by x so lines/ordering make sense
order = np.argsort(x)
x = np.array(x)[order]
labels = np.array(labels)[order]

# Map labels to numeric y positions
y = np.array([levels[l] for l in labels])

# Do not randomize points — show true discrete level positions
y_jitter = y

# Prepare colors per level
cmap = plt.get_cmap('tab10')
level_names = list(levels.keys())
level_vals = list(levels.values())
color_map = {name: cmap(i % 10) for i, name in enumerate(level_names)}
# base palette used as a safe fallback for any levels not present in gradient_colors
base_palette = sns.color_palette('Spectral', n_colors=len(level_vals))

# create a gradient palette for the levels (purple -> blue -> light-blue -> dark yellow -> orange -> red-orange -> dark red)
gradient_colors = {
    'Freezing': (0.48, 0.18, 0.70),  # purple
    'Cold': (0.18, 0.45, 0.90),      # blue
    'Warm': (0.20, 0.70, 0.95),      # light blue
    'Getting Hot': (0.78, 0.58, 0.10),# dark yellow/amber
    'Hot': (0.92, 0.48, 0.06),       # orange
    'Boiling': (0.88, 0.25, 0.12),   # red-orange
    'Target': (0.62, 0.05, 0.05),    # dark red
}
palette_map = {name: gradient_colors.get(name, base_palette[i]) for i, name in enumerate(level_names)}
point_colors = [palette_map[l] for l in labels]

# Plot — prettified
sns.set(style='white')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titleweight': 'bold'
})
fig, ax = plt.subplots(figsize=(14, 6))
ax.set_facecolor('#fcfcfc')

# draw wider horizontal coloured bands for each defined level across the plot range
xmin, xmax = float(min(x)), float(max(x))
band_half_height = 0.45  # half the vertical thickness of each colored band
for name, val in zip(level_names, level_vals):
    col = palette_map[name]
    # filled band
    ax.fill_between([xmin, xmax], val - band_half_height, val + band_half_height, color=col, alpha=0.14, zorder=0)
    # thin separators on top/bottom for crisp boundaries
    ax.hlines(y=val + band_half_height, xmin=xmin, xmax=xmax, colors=['#222222'], linewidth=0.6, alpha=0.06, zorder=0)
    ax.hlines(y=val - band_half_height, xmin=xmin, xmax=xmax, colors=['#222222'], linewidth=0.6, alpha=0.06, zorder=0)

# subtle shadow behind points for depth
ax.scatter(x, y_jitter, s=220, c=[(0.9,0.9,0.9,0.12)]*len(x), marker='o', linewidths=0, zorder=1)

# main points
ax.scatter(x, y_jitter, s=110, c=point_colors, edgecolors='white', linewidths=0.9, alpha=0.95, zorder=2)

# highlight target points with a bold red X marker
is_target = (labels == 'Target')
if is_target.any():
    ax.scatter(x[is_target], y_jitter[is_target], s=240, marker='X', c='red', edgecolors='black', linewidths=1.2, zorder=4, label='Target')

# Draw a smooth polynomial fit and plot as dashed line
if len(x) >= 2:
    # Try a cubic smoothing spline (requires scipy). Fall back to a polynomial fit if scipy isn't available.
    if len(x) >= 3:
        try:
            from scipy.interpolate import UnivariateSpline
            # k=3 -> cubic spline, s controls smoothing (0 -> interpolating spline)
            spline = UnivariateSpline(x, y, k=3, s=1.0)
            x_fit = np.linspace(min(x), max(x), 800)
            y_fit = spline(x_fit)
            label_fit = 'Cubic spline fit'
            y_pred_pts = spline(x)
        except Exception:
            # fallback: use a low-degree polynomial (up to cubic)
            deg = min(3, max(1, len(x) - 1))
            coeffs = np.polyfit(x, y, deg=deg)
            poly = np.poly1d(coeffs)
            x_fit = np.linspace(min(x), max(x), 400)
            y_fit = poly(x_fit)
            label_fit = f'Poly deg {deg} fit'
            y_pred_pts = poly(x)
    else:
        # only two points -> straight line
        deg = 1
        coeffs = np.polyfit(x, y, deg=deg)
        poly = np.poly1d(coeffs)
        x_fit = np.linspace(min(x), max(x), 400)
        y_fit = poly(x_fit)
        label_fit = 'Fit'
        y_pred_pts = poly(x)

    ax.plot(x_fit, y_fit, linestyle='--', color='#222222', linewidth=2.2, alpha=0.95, zorder=3, label=label_fit)

    # confidence band (simple: residual std)
    resid = y - y_pred_pts
    sigma = np.std(resid) if len(resid) > 1 else 0.0
    if sigma > 0:
        ax.fill_between(x_fit, y_fit - sigma, y_fit + sigma, color='#222222', alpha=0.08, zorder=2)

# tidy axes: descriptive y-axis, limits, grid, and remove spines
# Set x-axis to full 0..360 degrees and show ticks every 30°
ax.set_xlim(0, 360)
ax.set_xticks(np.arange(0, 361, 30))
ax.set_xticklabels([f'{int(t)}°' for t in ax.get_xticks()])

# y ticks: use the exact labels/ranges provided by the user
# order must match level_names: Freezing, Cold, Warm, Getting Hot, Hot, Boiling, Target
ytick_labels = ['Freezing(±100+)', 'Cold(±99)', 'Warm(±49)', 'Getting Hot(±19)', 'Hot(±9)', 'Boiling(±4)', 'Target(0)']
ax.set_yticks(level_vals)
ax.set_yticklabels(ytick_labels, fontsize=11)

ax.set_ylim(min(level_vals) - 0.8, max(level_vals) + 0.8)
ax.set_xlabel('Angle', fontsize=12)
#ax.set_ylabel('Level', fontsize=12)
ax.set_title('Angle vs Level', fontsize=14)

# counts per level on the top-right (moved from bottom-right)
from collections import Counter
counts = Counter(labels)
text_lines = [f'{lvl}: {counts.get(lvl,0)}' for lvl in level_names]
ax.text(0.99, 0.98, '\n'.join(text_lines), transform=ax.transAxes, ha='right', va='top', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#dddddd', alpha=0.95))

# legend for fit/targets
ax.legend(frameon=False, loc='upper left')

# cosmetic tweaks
sns.despine(trim=True, left=False)
ax.grid(axis='x', color='#eeeeee')
plt.tight_layout()
plt.savefig('pretty_temperature_plot.png', dpi=500)
plt.show()