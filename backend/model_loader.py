import json
import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _apply_activation(x, activation):
    if activation == "relu":
        return np.maximum(x, 0.0)
    if activation == "sigmoid":
        x_clip = np.clip(x, -88.0, 88.0)
        return 1.0 / (1.0 + np.exp(-x_clip))
    if activation in (None, "linear"):
        return x
    raise ValueError(f"Unsupported activation: {activation}")


def _conv2d_valid(x, kernel, bias, strides, activation):
    # x: (N, H, W, C_in), kernel: (kH, kW, C_in, C_out)
    kh, kw, cin, cout = kernel.shape
    sh, sw = strides
    windows = sliding_window_view(x, (kh, kw), axis=(1, 2))
    # sliding_window_view appends window dims at the end: (N, H_out, W_out, C_in, kH, kW)
    windows = windows[:, ::sh, ::sw, :, :, :]
    windows = np.transpose(windows, (0, 1, 2, 4, 5, 3))
    n, h_out, w_out = windows.shape[:3]
    cols = windows.reshape(n * h_out * w_out, kh * kw * cin)
    w_mat = kernel.reshape(kh * kw * cin, cout)
    out = cols @ w_mat
    if bias is not None:
        out = out + bias
    out = out.reshape(n, h_out, w_out, cout)
    return _apply_activation(out, activation)


def _batch_norm(x, gamma, beta, moving_mean, moving_variance, epsilon):
    scale = gamma / np.sqrt(moving_variance + epsilon)
    return (x - moving_mean) * scale + beta


def _max_pool2d_valid(x, pool_size, strides):
    ph, pw = pool_size
    sh, sw = strides
    n, h, w, c = x.shape
    h_out = (h - ph) // sh + 1
    w_out = (w - pw) // sw + 1
    if ph == sh and pw == sw:
        cropped = x[:, : h_out * ph, : w_out * pw, :]
        return cropped.reshape(n, h_out, ph, w_out, pw, c).max(axis=(2, 4))
    windows = sliding_window_view(x, (ph, pw), axis=(1, 2))
    windows = windows[:, ::sh, ::sw, :, :, :]
    return windows.max(axis=(4, 5))


def _find_layer_weights(weights_group, layer_name):
    found = {}
    if layer_name not in weights_group:
        return found

    def _visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            key = name.rsplit("/", 1)[-1]
            found[key] = np.array(obj, dtype=np.float32)

    weights_group[layer_name].visititems(_visit)
    return found


class H5SequentialModel:
    """Minimal NumPy/h5py inference engine for Keras Sequential CNN .h5 models."""

    def __init__(self, model_path):
        self.layers = []
        with h5py.File(model_path, "r") as f:
            raw_cfg = f.attrs.get("model_config")
            if raw_cfg is None:
                raise ValueError(f"No model_config found in {model_path}")
            if isinstance(raw_cfg, bytes):
                raw_cfg = raw_cfg.decode("utf-8")
            model_cfg = json.loads(raw_cfg)
            weights_group = f["model_weights"]

            for layer in model_cfg["config"]["layers"]:
                cls_name = layer["class_name"]
                cfg = layer.get("config", {})
                name = cfg.get("name", "")
                if cls_name in ("InputLayer", "Dropout"):
                    continue
                if cls_name == "Conv2D":
                    if cfg.get("padding", "valid") != "valid":
                        raise ValueError(f"Unsupported Conv2D padding in {name}")
                    w = _find_layer_weights(weights_group, name)
                    self.layers.append(
                        (
                            "Conv2D",
                            w["kernel"],
                            w.get("bias"),
                            tuple(cfg.get("strides", (1, 1))),
                            cfg.get("activation", "linear"),
                        )
                    )
                elif cls_name == "BatchNormalization":
                    w = _find_layer_weights(weights_group, name)
                    epsilon = np.float32(cfg.get("epsilon", 0.001))
                    gamma = w.get("gamma", np.float32(1.0))
                    beta = w.get("beta", np.float32(0.0))
                    self.layers.append(
                        (
                            "BatchNormalization",
                            gamma,
                            beta,
                            w["moving_mean"],
                            w["moving_variance"],
                            epsilon,
                        )
                    )
                elif cls_name == "MaxPooling2D":
                    if cfg.get("padding", "valid") != "valid":
                        raise ValueError(f"Unsupported MaxPooling2D padding in {name}")
                    pool_size = tuple(cfg.get("pool_size", (2, 2)))
                    strides = tuple(cfg.get("strides", pool_size))
                    self.layers.append(("MaxPooling2D", pool_size, strides))
                elif cls_name == "Flatten":
                    self.layers.append(("Flatten",))
                elif cls_name == "Dense":
                    w = _find_layer_weights(weights_group, name)
                    self.layers.append(
                        (
                            "Dense",
                            w["kernel"],
                            w.get("bias"),
                            cfg.get("activation", "linear"),
                        )
                    )
                else:
                    raise ValueError(f"Unsupported layer type: {cls_name}")

    def predict(self, x):
        out = np.asarray(x, dtype=np.float32)
        for spec in self.layers:
            kind = spec[0]
            if kind == "Conv2D":
                _, kernel, bias, strides, activation = spec
                out = _conv2d_valid(out, kernel, bias, strides, activation)
            elif kind == "BatchNormalization":
                _, gamma, beta, mean, var, eps = spec
                out = _batch_norm(out, gamma, beta, mean, var, eps)
            elif kind == "MaxPooling2D":
                _, pool_size, strides = spec
                out = _max_pool2d_valid(out, pool_size, strides)
            elif kind == "Flatten":
                out = out.reshape(out.shape[0], -1)
            elif kind == "Dense":
                _, kernel, bias, activation = spec
                out = out @ kernel
                if bias is not None:
                    out = out + bias
                out = _apply_activation(out, activation)
        return out
