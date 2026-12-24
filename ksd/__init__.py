"""Kidney stone detection. The Keras backend must be chosen before keras is imported anywhere."""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")
