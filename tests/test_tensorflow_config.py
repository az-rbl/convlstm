from src.utils import tensorflow_config


def test_configure_gpu_memory_growth_for_each_gpu(monkeypatch):
    gpu_devices = [object(), object()]
    calls = []
    monkeypatch.setattr(
        tensorflow_config.tf.config,
        "list_physical_devices",
        lambda device_type: gpu_devices if device_type == "GPU" else [],
    )
    monkeypatch.setattr(
        tensorflow_config.tf.config.experimental,
        "set_memory_growth",
        lambda gpu, enabled: calls.append((gpu, enabled)),
    )

    tensorflow_config.configure_gpu_memory_growth()

    assert calls == [(gpu_devices[0], True), (gpu_devices[1], True)]
