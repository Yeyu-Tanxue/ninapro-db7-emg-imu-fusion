"""
项目全局配置（NinaPro DB7 基础任务）。
所有路径、采样率、滤波与滑窗参数集中在此管理，便于小组统一实验口径。
"""

from pathlib import Path

# 项目根目录与子目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "DB7"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# 自动确保输出目录存在
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# NinaPro DB7 基本参数
FS = 2000                  # 采样率 (Hz)
N_EMG_CHANNELS = 12        # 12 路 sEMG
N_IMU_AXES_PER_SENSOR = 3  # 每个传感器各 3 轴 acc/gyro/mag（共 36 维/模态）
EXERCISES = (1, 2)         # DB7 包含 Exercise 1 (17 动作) 和 Exercise 2 (23 动作)

# 受试者分组（NinaPro DB7 官方编号：S1-S20 健全人，S21-S22 经桡骨截肢者）
INTACT_SUBJECTS = list(range(1, 21))
AMPUTEE_SUBJECTS = [21, 22]
ALL_SUBJECTS = INTACT_SUBJECTS + AMPUTEE_SUBJECTS

# 预处理滤波参数
EMG_BANDPASS = (20.0, 450.0)  # sEMG 带通范围 (Hz)
EMG_NOTCH_FREQ = 50.0         # 工频陷波频率 (Hz)，欧洲/中国均为 50 Hz
EMG_NOTCH_Q = 30.0            # 陷波品质因数
FILTER_ORDER = 4              # Butterworth 滤波器阶数
IMU_LOWPASS = 20.0            # IMU 低通截止频率 (Hz)

# 滑窗分割参数（200 ms 窗长，100 ms 步长 = 50% 重叠，NinaPro 标准配置）
WINDOW_MS = 200               # 窗长 200 ms -> 400 个采样点
STEP_MS = 100                 # 步长 100 ms -> 200 个采样点
WINDOW_SAMPLES = int(FS * WINDOW_MS / 1000)
STEP_SAMPLES = int(FS * STEP_MS / 1000)

# NinaPro 标准重复划分协议（subject-dependent）
TRAIN_REPS = [1, 3, 4, 6]
TEST_REPS = [2, 5]

# 随机种子
RANDOM_STATE = 42
