"""Shared project paths."""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
EXTERNAL_DIR = os.path.join(PROJECT_ROOT, "data", "external")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
TARGET = "aqi"
TIME_COL = "timestamp"
