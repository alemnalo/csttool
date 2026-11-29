"""
Pipeline defaults shared between the CLI and the library.

Deliberately dependency-free, and deliberately not inside `csttool.preprocess`: `denoise.py`
needs these values and is itself imported by `csttool/preprocess/__init__.py`, so a constant
living there could not be read from the modules that need it without a circular import. A leaf
module with no imports of its own can be read from anywhere — CLI parser construction, command
wrappers, or library code — regardless of import order.
"""

# Denoising method used when the caller does not choose one.
#
# MPPCA estimates its own noise level from the eigenvalue distribution of local PCA patches.
# Unlike nlmeans it therefore needs neither a receiver-coil count nor an assumption about the
# noise distribution being Gaussian or Rician, and unlike patch2self it does not need bvals.
# It also exposes no thread-count or seed parameter, so the multithreading non-determinism
# that affected nlmeans cannot arise. See docs/explanation/design-decisions.md.
#
# This is the single source of truth. The default was previously restated in eight places and
# a change applied to only one of them left every CLI command silently on nlmeans, so read it
# from here rather than repeating the literal.
DEFAULT_DENOISE_METHOD = "mppca"

# Tensor fit method for DTI.
#
# DIPY's TensorModel default is version-dependent (OLS in older versions, WLS in
# recent ones). Pinning this removes a silent reproducibility hazard and ensures
# the parameter sweep can include it. Options: 'OLS' (ordinary least squares,
# log-linear), 'WLS' (weighted least squares), 'NLLS' (non-linear least squares,
# reference standard), 'RT' (robust tensor fitting / RESTORE).
#
# WLS is the DIPY 1.9+ default and preserves backward compatibility with all
# previously reported csttool FA/MD values.
DEFAULT_FIT_METHOD = "WLS"

# Maximum number of ODF peaks retained per voxel during direction estimation.
#
# Applies to every tracking path: whole-brain (estimate_directions, used by
# --extraction-method passthrough/endpoint) as well as roi-seeded and
# bidirectional. Those paths previously left this unset and inherited DIPY's
# version-dependent default; pinning it makes the behaviour consistent and
# reproducible across DIPY versions.
#
# >1 retains secondary peaks in crossing-fibre regions (the corona radiata,
# where the CST crosses the SLF and callosum). Two consequences, both from
# DIPY's LocalTracking:
#   - initial_direction returns every retained peak at the seed, and csttool
#     leaves max_cross unset (None), so ONE STREAMLINE IS LAUNCHED PER PEAK
#     PER SEED. Streamline counts scale with this value.
#   - the deterministic direction getter gains additional mid-track candidates.
# Selection remains deterministic in both cases: PeaksAndMetrics subclasses
# EuDXDirectionGetter, documented as a "Deterministic Direction Getter based on
# peak directions". This does not make tracking probabilistic.
#
# 2 is the production default since the TractoInferno evaluation (reported in
# the thesis, Section 4.3.3) satisfied the previous decision rule ("raise the
# default only if Dice improves across the board"): Dice improved from 0.271
# (npeaks=1) to 0.321 (npeaks=2), confirmed in held-out subjects, with no
# further gain at 3 or 5 peaks, at a consistent candidate-specificity cost of
# 0.033 (approx. 4.1% relative). 1 remains selectable via --npeaks 1. The
# observations carried over from the call site (commit a6ac60e) are confirmed:
#   - on the anom dataset, npeaks >= 2 changes results relative to 1
#   - npeaks 2, 3 and 5 are stable, with minimal perturbation between them
DEFAULT_NPEAKS = 2

# --- B-value threshold for partitioning b=0 vs DWI volumes ---
#
# Hardcoded as <50 in seven places before AU20. A dataset with b=30 shells or a
# non-zero lowest b-value would be silently mis-partitioned. 50 s/mm² is the
# conventional DWI threshold; exposed on --b0-threshold for edge cases.
DEFAULT_B0_THRESHOLD = 50

# --- Whole-brain tracking ---
DEFAULT_FA_THRESHOLD = 0.2          # FA threshold for stopping and seeding
DEFAULT_SEED_DENSITY = 1            # seeds per voxel (whole-brain)
DEFAULT_STEP_SIZE = 0.5             # mm
DEFAULT_SH_ORDER = 6                # CSA ODF spherical harmonic order
DEFAULT_RNG_SEED = 42               # reproducibility seed
DEFAULT_SPHERE_NAME = "symmetric362"  # ODF sphere

# --- Peak extraction (whole-brain, estimate_directions) ---
DEFAULT_RELATIVE_PEAK_THRESHOLD = 0.8
DEFAULT_MIN_SEPARATION_ANGLE = 45   # degrees

# --- ROI-seeded / bidirectional extraction ---
DEFAULT_SEED_FA_THRESHOLD = 0.15    # FA threshold for roi-seeded/bidirectional
DEFAULT_SEED_DENSITY_EXTRACT = 2    # seeds per voxel for extraction methods
DEFAULT_MIN_LENGTH = 30.0           # mm (roi-seeded/bidirectional)
DEFAULT_MAX_LENGTH = 200.0          # mm (roi-seeded/bidirectional)

# --- Passthrough / endpoint extraction ---
DEFAULT_MIN_LENGTH_PASSTHROUGH = 20.0
DEFAULT_MAX_LENGTH_PASSTHROUGH = 200.0

# --- ROI dilation ---
DEFAULT_DILATE_BRAINSTEM = 2        # dilation iterations for brainstem ROI
DEFAULT_DILATE_MOTOR = 1            # dilation iterations for motor cortex ROI

# --- White-matter mask sources (whole-brain tracking) ---
#
# Policy chain, in precedence order (see tracking/modules/wm_mask.py):
# external --wm-mask > DAM tissue segmentation > legacy FA-threshold mask.
# 'auto' follows the chain; 'dam' / 'legacy' pin a source so results are
# reproducible. 'legacy' is the historical dilate((FA > fa_thr) & brain_mask)
# and stays the effective default for single-shell acquisitions, which DAM
# cannot segment (it fits a slope across >= 2 non-b0 shells).
DEFAULT_WM_METHOD = "auto"

# DAM classifier thresholds. wm_threshold is the P-map slope cut below which a
# voxel counts as white matter (0.5 is the value used in DIPY's own tissue
# segmentation example; treat it as a starting point, not a calibrated constant
# — it is recorded in the provenance block either way). low_signal_threshold
# is in raw DWI signal units and gates voxels whose b=0 mean is too low to fit;
# a dataset rescaled to small magnitudes would need it lowered or every voxel
# is rejected and the mask falls back to legacy with a warning.
DEFAULT_DAM_WM_THRESHOLD = 0.5
DEFAULT_DAM_LOW_SIGNAL = 50.0

# --- Preferred CST pipeline (--tracking-mode preferred) ---
# Role-separated, PLIC-seeded, dual-target. Legacy FA behaviour is preserved
# under --tracking-mode legacy-fa. The default is set by the validation gates.
DEFAULT_TRACKING_MODE = "legacy-fa"
DEFAULT_PLIC_SEED_DENSITY = 4      # seeds per voxel in the PLIC seed region
DEFAULT_PREFERRED_MIN_LENGTH = 40.0   # mm — a plausible CST is long
DEFAULT_PREFERRED_MAX_LENGTH = 300.0  # mm

# --- Midline exclusion (passthrough filtering) ---
DEFAULT_MIDLINE_TOLERANCE_MM = 8.0  # allowed medial excursion before exclusion

# --- Laterality index interpretation bands ---
DEFAULT_LI_SYMMETRIC = 0.05
DEFAULT_LI_MILD = 0.10
DEFAULT_LI_MODERATE = 0.20

# --- Bidirectional artifact index threshold ---
DEFAULT_ARTIFACT_INDEX_THRESHOLD = 0.20
