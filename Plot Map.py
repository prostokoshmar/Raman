import matplotlib.pyplot as plt
import numpy as np
import re


filename = "/Volumes/T7/Raman/Fe8S7/Fe7S8_100x VIS_633nm_600 (500nm)highres_map.txt"

# === Step 1: Read Raman shift axis from header ===
print("Reading Raman shift header...")
encoding_used = 'utf-8'

def _is_float(s):
    try:
        float(s)
        return True
    except Exception:
        return False

# Try reading the first header line with UTF-8, fall back to latin-1 if necessary
try:
    with open(filename, 'r', encoding=encoding_used) as f:
        header_line = f.readline()
except UnicodeDecodeError:
    encoding_used = 'latin-1'
    with open(filename, 'r', encoding=encoding_used) as f:
        header_line = f.readline()
    print("Warning: file not UTF-8; opened with latin-1 encoding.")

# Attempt to parse numeric tokens from the header line. If the header contains
# metadata (e.g. '#Acq. time (s)=') the numeric Raman shift axis might be on
# the same or a following line — scan a few lines if necessary.
# Split on any whitespace (tabs or spaces) to be more robust.
fields = re.split(r"\s+", header_line.strip())
numeric_tokens = [t for t in fields if _is_float(t)]

# require at least this many numeric tokens to consider the line a valid header
MIN_NUMERIC_TOKENS = 5

if len(numeric_tokens) < MIN_NUMERIC_TOKENS:
    # scan up to the next 200 lines for a line that contains enough numeric tokens
    with open(filename, 'r', encoding=encoding_used) as f:
        # advance past the first line we already inspected
        _ = f.readline()
        for _ in range(200):
            line = f.readline()
            if not line:
                break
            fields = re.split(r"\s+", line.strip())
            numeric_tokens = [t for t in fields if _is_float(t)]
            if len(numeric_tokens) >= MIN_NUMERIC_TOKENS:
                header_line = line
                break

if not numeric_tokens:
    raise ValueError("Could not find numeric Raman shift values in header. Please check file format.")

raman_shift = np.array([float(v) for v in numeric_tokens])
print(f"Raman shift axis: {len(raman_shift)} points")

# === Step 2: Determine indices to integrate over ===
rs_min = 260
rs_max = 320
rs_mask = (raman_shift >= rs_min) & (raman_shift <= rs_max)
rs_indices = np.where(rs_mask)[0]

print(f"Integrating over Raman range {rs_min}–{rs_max} cm⁻¹ "
      f"({len(rs_indices)} points)")

# === Step 3: Stream data and sum ===
print("Streaming and integrating data...")
y_list, x_list, summed_list = [], [], []

with open(filename, 'r', encoding=encoding_used) as f:
    _ = f.readline()  # skip header

    for i, line in enumerate(f):
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 3:
            continue  # malformed

        # filter out empty spectrum fields so indices match header_fields above
        spectrum_fields = [v for v in parts[2:] if v.strip() != '']
        if len(spectrum_fields) < len(raman_shift):
            # malformed or truncated line
            continue

        try:
            y_val = float(parts[0])
            x_val = float(parts[1])
            spectrum = [float(v) for v in spectrum_fields]
            spectrum_sum = np.sum([spectrum[j] for j in rs_indices])
        except Exception:
            continue

        y_list.append(y_val)
        x_list.append(x_val)
        summed_list.append(spectrum_sum)

        if i % 50000 == 0:
            print(f"  Processed {i:,} lines...")

print("Finished streaming.")

# === Step 4: Normalize ===
summed_array = np.array(summed_list)
intensity_min = summed_array.min()
intensity_max = summed_array.max()
normalized = (summed_array - intensity_min) / (intensity_max - intensity_min + 1e-12)

print(f"Normalized: min={intensity_min:.3f}, max={intensity_max:.3f}")

# === Step 5: Reshape to grid ===
y = np.array(y_list)
x = np.array(x_list)
unique_x = np.unique(x)
unique_y = np.unique(y)

if len(unique_x) * len(unique_y) != len(x):
    raise ValueError("Data grid mismatch. Check for duplicates or missing points.")

grid_x, grid_y = np.meshgrid(unique_x, unique_y)
intensity_grid = normalized.reshape(len(unique_y), len(unique_x))



# === Optional Stripe Artifact Removal ===
print("Removing vertical stripe artifacts by subtracting column means...")

column_means = np.mean(intensity_grid, axis=0, keepdims=True)
corrected_grid = intensity_grid - column_means

# Optional: re-add global mean to keep contrast
global_mean = np.mean(intensity_grid)
corrected_grid += global_mean

# Plot result
plt.figure(figsize=(8, 6))
plt.pcolormesh(grid_x, grid_y, 
               corrected_grid, shading='auto', vmin=0.025, vmax=0.055)


plt.gca().set_aspect("equal")
plt.title("Improved Vertical Alignment")
plt.xlabel("X")
plt.ylabel("Y")
plt.colorbar(label="Normalized Intensity")
plt.ylim(-25, 25)
plt.xlim(-20, 25)
plt.tight_layout()
plt.show()

