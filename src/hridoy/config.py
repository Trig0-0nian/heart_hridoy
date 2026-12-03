"""Every setting I use, in one place. Change nothing here unless you want a different experiment."""
import os

SEED = 42

# ---------------- data ----------------
DATA_DIR = os.environ.get("HRIDOY_DATA_DIR", "/content/circor")   # folder that holds training_data.csv
if not os.path.exists(os.path.join(DATA_DIR, "training_data.csv")):          # the PhysioNet zip adds one folder level
    import glob as _glob
    _hits = _glob.glob(os.path.join(DATA_DIR, "*", "training_data.csv"))
    if _hits:
        DATA_DIR = os.path.dirname(_hits[0])
DATASET_VERSION = "1.0.3"
EXPECTED_PATIENTS = 942
EXPECTED_RECORDINGS = 3163
SITES = ["AV", "PV", "TV", "MV"]          # standard auscultation sites; "Phc" = any other site

# ---------------- split ----------------
TEST_FRACTION = 0.25      # children locked away for the final test
N_CV_FOLDS = 5            # folds inside the training part

# ---------------- signal processing (mirrored exactly in docs/index.html) ----------------
SR = 4000                 # all CirCor recordings are 4 kHz
N_FFT = 256               # 64 ms Hann window -> 15.6 Hz per bin
HOP = 80                  # 20 ms between frames
F_LO_BIN = 2              # first kept bin  = 31 Hz
F_HI_BIN = 50             # last kept bin is 49 = 766 Hz (heart sounds and murmurs live here)
N_BINS = F_HI_BIN - F_LO_BIN
LOG_EPS = 1e-10
WIN_S = 4.0               # model looks at 4 s at a time (3 to 8 heartbeats in a child)
WIN_HOP_S = 2.0           # windows overlap by half
WIN_FRAMES = 1 + int((WIN_S * SR - N_FFT) // HOP)   # 197 frames
WIN_HOP_FRAMES = int(WIN_HOP_S * SR // HOP)          # 100 frames
# quality index: how periodic the low-band energy is (a clean heartbeat repeats; noise does not)
QI_BAND = (2, 11)         # 31-156 Hz, where S1 and S2 sit
QI_MIN_LAG, QI_MAX_LAG = 14, 75   # 0.28-1.5 s between beats = 40-214 beats per minute

# ---------------- CNN training ----------------
CNN_CHANNELS = (16, 32, 48, 64)
CNN_DROPOUT = 0.3
EPOCHS = 40
BATCH = 64
CROPS_PER_REC = 2         # random 4 s crops per recording per epoch
LR = 2e-3
WEIGHT_DECAY = 1e-3
TIME_MASK = 20            # SpecAugment-style masks (frames / bins), training only
FREQ_MASK = 6

# ---------------- decision rule (thresholds are chosen on cross-validation, never on test) ----------------
TARGET_SENSITIVITY = 0.90     # I would rather send some healthy children for a check than miss a murmur
BOOTSTRAP_REPS = 2000

# ---------------- PhysioNet 2022 cost model (Reyna et al., PLOS Digital Health 2023) ----------------
COST_ALGORITHM = 10
COST_TREATMENT = 10000
COST_ERROR = 50000


def expert_cost(n_referred, n_patients):
    """Expert screening cost from the PhysioNet 2022 Challenge: cheap per child when few are referred,
    expensive when the cardiology service is flooded."""
    r = n_referred / n_patients
    return (25 + 397 * r - 1718 * r ** 2 + 11296 * r ** 4) * n_patients
