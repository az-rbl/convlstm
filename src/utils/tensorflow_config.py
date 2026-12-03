"""TensorFlow runtime configuration helpers."""

import tensorflow as tf


def configure_gpu_memory_growth() -> None:
    """Enable incremental GPU memory allocation for each detected GPU."""
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
