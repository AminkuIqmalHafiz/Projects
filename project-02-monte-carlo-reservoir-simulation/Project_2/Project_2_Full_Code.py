import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# STEP 1: Load the well and keep only the reservoir zone
well_file = r"C:\Users\Aminku Iqmal\OneDrive\Documents\XGBOOST Project\Training_wells\16_2-7.csv"     # your well log file (change this)
top, base = 1940,1965         # reservoir depth range in metres (change these accordingly)

df = pd.read_csv(well_file)
df = df[(df["DEPTH_MD"] >= top) & (df["DEPTH_MD"] <= base)]

# Distance between two log readings (metres). Needed to measure thickness.
step = np.median(np.diff(df["DEPTH_MD"]))

# Remove rows with missing logs
df = df.dropna(subset=["RHOB", "RDEP", "GR"])
df = df[df["RDEP"] > 0]

# STEP 2: Porosity from the density log (RHOB)
rho_matrix = 2.65   # rock grain density, sandstone (g/cc). Limestone = 2.71
rho_fluid = 1.0     # fluid density (g/cc)

df["PHI"] = (rho_matrix - df["RHOB"]) / (rho_matrix - rho_fluid)
df["PHI"] = df["PHI"].clip(0.001, 0.5)   # keep porosity in a sensible range


# STEP 3: Water saturation from Archie's equation
Rw = 0.05   # formation water resistivity (ohm-m). This is a GUESS. Use your well's real value.
a, m, n = 1.0, 2.0, 2.0 # We use the default values for clean sandstone. Change these if you have a different rock type.

df["SW"] = ((a * Rw) / ((df["PHI"] ** m) * df["RDEP"])) ** (1 / n)
df["SW"] = df["SW"].clip(0, 1)


# STEP 4: Identify the "pay" rows
# Next, we pick the "pay" rows, which only include good porosity, low water saturation, and low gamma ray (clean sandstone). You can change these cut-offs to suit your reservoir. 
pay = df[(df["PHI"] > 0.10) & (df["SW"] < 0.60) & (df["GR"] < 75)]

if len(pay) == 0:
    raise ValueError("No pay rows found. Please check your depth range, Rw, or cut-offs.")

h_m = len(pay) * step            # net pay thickness in metres
h_ft = h_m * 3.28084             # convert to feet

phi_mean, phi_std = pay["PHI"].mean(), pay["PHI"].std()
sw_mean, sw_std = pay["SW"].mean(), pay["SW"].std()

print(f"Net pay thickness : {h_ft:.1f} ft")
print(f"Porosity          : mean {phi_mean:.3f}, std {phi_std:.3f}")
print(f"Water saturation  : mean {sw_mean:.3f}, std {sw_std:.3f}")


# STEP 5: Monte Carlo simulation
trial = 10000

def ooip_function(A, h, phi_mean, phi_std, sw_mean, sw_std, B, B_std):
    phi = np.random.normal(phi_mean, phi_std, trial).clip(0.01, 0.5)
    sw = np.random.normal(sw_mean, sw_std, trial).clip(0, 1)
    Bo = np.random.normal(B, B_std, trial)
    # 7758 converts acre-ft to barrels. A is in acres, h is in feet.
    return 7758 * A * h * phi * (1 - sw) / Bo

A = 1000    # area in acres (from your map / seismic, NOT from the well log)
Bo = 1.2    # oil formation volume factor (from lab PVT report, NOT from the well log)
Bo_std = 0.05  # standard deviation of Bo

ooip = ooip_function(A, h_ft, phi_mean, phi_std, sw_mean, sw_std, Bo, Bo_std) / 1e6  # in MMSTB

# STEP 6: Results of the Monte Carlo simulation
# Oil industry rule: P90 is the LOW case (90% chance to have at least this much)
p90 = np.percentile(ooip, 10)
p50 = np.percentile(ooip, 50)
p10 = np.percentile(ooip, 90)

plt.hist(ooip, bins=40, color="lightgray", edgecolor="black")
plt.axvline(p90, color="r", linestyle="dashed", linewidth=1.5, label=f"P90: {p90:.2f}")
plt.axvline(p50, color="g", linestyle="dashed", linewidth=1.5, label=f"P50: {p50:.2f}")
plt.axvline(p10, color="b", linestyle="dashed", linewidth=1.5, label=f"P10: {p10:.2f}")
plt.legend()
plt.title("Monte Carlo Simulation of OOIP (from well log)")
plt.xlabel("OOIP (MMSTB)")
plt.ylabel("Frequency")
plt.show()