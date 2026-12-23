"""Единая конфигурация путей и гиперпараметров проекта."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

DEFAULT_DATASET_PATH = DATA_DIR / "dataset.csv"
DEFAULT_TRAIN_PATH = DATA_DIR / "train.csv"
DEFAULT_TEST_PATH = DATA_DIR / "test_fixed.csv"

DEFAULT_LANGUAGE_MODEL_PATH = MODELS_DIR / "language.pkl"
DEFAULT_TOPIC_MODEL_PATH = MODELS_DIR / "topic.pkl"

DEFAULT_ALPHA = 0.5
DEFAULT_TOPIC_THRESHOLD = 0.6
