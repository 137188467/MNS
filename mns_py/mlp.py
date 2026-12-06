from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .types import EpochMetric, Sample

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False


class CpuMlp:
    """
    CPU-first Multi-Layer Perceptron with tanh hidden activations, linear output layer,
    and Adam optimizer. Uses vectorized NumPy on Google Colab / NumPy environments and
    automatically falls back to pure Python stdlib when NumPy is absent.
    """

    def __init__(self, layer_sizes: Sequence[int] = (2, 32, 32, 1), seed: int = 42) -> None:
        self.layer_sizes: List[int] = list(layer_sizes)
        rng = random.Random(seed)

        self.weights: List[List[List[float]]] = []
        self.biases: List[List[float]] = []

        for l in range(len(self.layer_sizes) - 1):
            in_dim = self.layer_sizes[l]
            out_dim = self.layer_sizes[l + 1]
            scale = math.sqrt(2.0 / (in_dim + out_dim))
            w_layer = [
                [rng.gauss(0.0, 1.0) * scale for _ in range(in_dim)]
                for _ in range(out_dim)
            ]
            b_layer = [0.0 for _ in range(out_dim)]
            self.weights.append(w_layer)
            self.biases.append(b_layer)

        self._reset_adam()

    def _reset_adam(self) -> None:
        self.adam_step = 0
        self.m_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
        self.v_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
        self.m_b = [[0.0 for _ in layer] for layer in self.biases]
        self.v_b = [[0.0 for _ in layer] for layer in self.biases]

    @property
    def parameter_count(self) -> int:
        total = 0
        for l, w_layer in enumerate(self.weights):
            total += len(w_layer) * len(w_layer[0]) + len(self.biases[l])
        return total

    def export_parameters(self) -> Tuple[List[List[List[float]]], List[List[float]]]:
        return (
            [[list(row) for row in layer] for layer in self.weights],
            [list(layer) for layer in self.biases],
        )

    def import_parameters(
        self,
        weights: List[List[List[float]]],
        biases: List[List[float]],
    ) -> None:
        self.weights = [[list(row) for row in layer] for layer in weights]
        self.biases = [list(layer) for layer in biases]
        self._reset_adam()

    def clone(self) -> "CpuMlp":
        """Returns a fully isolated deep copy of this MLP for transactional staging training."""
        replica = CpuMlp(layer_sizes=self.layer_sizes, seed=1)
        weights, biases = self.export_parameters()
        replica.import_parameters(weights, biases)
        return replica

    def predict(self, x: Sequence[float]) -> float:
        cur: List[float] = [float(v) for v in x]
        num_layers = len(self.weights)
        for l in range(num_layers):
            w_layer = self.weights[l]
            b_layer = self.biases[l]
            is_out = l == num_layers - 1
            nxt: List[float] = []
            for o, w_row in enumerate(w_layer):
                s = b_layer[o]
                for i, val in enumerate(cur):
                    s += w_row[i] * val
                nxt.append(s if is_out else math.tanh(s))
            cur = nxt
        return cur[0]

    def predict_batch(self, inputs: Sequence[Sequence[float]]) -> List[float]:
        if HAS_NUMPY and len(inputs) > 0:
            x_arr = np.asarray(inputs, dtype=np.float64)
            cur = x_arr
            num_layers = len(self.weights)
            for l in range(num_layers):
                w = np.asarray(self.weights[l], dtype=np.float64)  # (out, in)
                b = np.asarray(self.biases[l], dtype=np.float64)  # (out,)
                z = cur @ w.T + b
                cur = z if l == num_layers - 1 else np.tanh(z)
            return [float(v) for v in cur.reshape(-1)]
        return [self.predict(pt) for pt in inputs]

    def evaluate_mse(self, samples: Sequence[Sample]) -> float:
        if not samples:
            return 0.0
        if HAS_NUMPY:
            x_arr = np.asarray([s.x for s in samples], dtype=np.float64)
            y_arr = np.asarray([s.y for s in samples], dtype=np.float64).reshape(-1, 1)
            cur = x_arr
            num_layers = len(self.weights)
            for l in range(num_layers):
                w = np.asarray(self.weights[l], dtype=np.float64)
                b = np.asarray(self.biases[l], dtype=np.float64)
                z = cur @ w.T + b
                cur = z if l == num_layers - 1 else np.tanh(z)
            return float(np.mean((cur - y_arr) ** 2))

        sq_err = 0.0
        for s in samples:
            diff = self.predict(s.x) - s.y
            sq_err += diff * diff
        return sq_err / len(samples)

    def fit(
        self,
        samples: Sequence[Sample],
        epochs: int,
        batch_size: int = 64,
        learning_rate: float = 0.012,
        seed: int = 1001,
        on_evaluate_epoch: Optional[Callable[[int, float], Optional[Dict[str, float]]]] = None,
        lr_decay: str = "cosine",
    ) -> List[EpochMetric]:
        if not samples:
            return []
        if HAS_NUMPY:
            return self._fit_numpy(
                samples, epochs, batch_size, learning_rate, seed, on_evaluate_epoch, lr_decay
            )
        return self._fit_pure_python(
            samples, epochs, batch_size, learning_rate, seed, on_evaluate_epoch, lr_decay
        )

    def _fit_numpy(
        self,
        samples: Sequence[Sample],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        seed: int,
        on_evaluate_epoch: Optional[Callable[[int, float], Optional[Dict[str, float]]]],
        lr_decay: str = "cosine",
    ) -> List[EpochMetric]:
        np_rng = np.random.default_rng(seed)
        x_all = np.asarray([s.x for s in samples], dtype=np.float64)
        y_all = np.asarray([s.y for s in samples], dtype=np.float64).reshape(-1, 1)
        n = x_all.shape[0]
        bs = min(batch_size, n)

        num_layers = len(self.weights)
        w_np = [np.asarray(layer, dtype=np.float64) for layer in self.weights]  # (out, in)
        b_np = [np.asarray(layer, dtype=np.float64) for layer in self.biases]
        mw_np = [np.asarray(layer, dtype=np.float64) for layer in self.m_w]
        vw_np = [np.asarray(layer, dtype=np.float64) for layer in self.v_w]
        mb_np = [np.asarray(layer, dtype=np.float64) for layer in self.m_b]
        vb_np = [np.asarray(layer, dtype=np.float64) for layer in self.v_b]

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        min_lr = learning_rate * 0.12
        curve: List[EpochMetric] = []

        for epoch in range(1, epochs + 1):
            if lr_decay == "cosine" and epochs > 1:
                current_lr = min_lr + 0.5 * (learning_rate - min_lr) * (
                    1.0 + math.cos(math.pi * (epoch - 1) / (epochs - 1))
                )
            else:
                current_lr = learning_rate

            perm = np_rng.permutation(n)
            epoch_loss_sum = 0.0

            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                xb = x_all[idx]
                yb = y_all[idx]
                cur_bs = xb.shape[0]

                activations = [xb]
                cur = xb
                for l in range(num_layers):
                    z = cur @ w_np[l].T + b_np[l]
                    cur = z if l == num_layers - 1 else np.tanh(z)
                    activations.append(cur)

                err = cur - yb
                epoch_loss_sum += float(np.sum(err * err))

                delta = 2.0 * err  # (bs, 1)
                grads_w: List[Optional[np.ndarray]] = [None] * num_layers
                grads_b: List[Optional[np.ndarray]] = [None] * num_layers

                for l in range(num_layers - 1, -1, -1):
                    prev_act = activations[l]
                    grads_w[l] = (delta.T @ prev_act) / cur_bs
                    grads_b[l] = np.mean(delta, axis=0)
                    if l > 0:
                        act = activations[l]
                        delta = (delta @ w_np[l]) * (1.0 - act * act)

                self.adam_step += 1
                bc1 = 1.0 - (beta1 ** self.adam_step)
                bc2 = 1.0 - (beta2 ** self.adam_step)

                for l in range(num_layers):
                    gw = grads_w[l]
                    gb = grads_b[l]
                    assert gw is not None and gb is not None
                    mw_np[l] = beta1 * mw_np[l] + (1.0 - beta1) * gw
                    vw_np[l] = beta2 * vw_np[l] + (1.0 - beta2) * (gw * gw)
                    w_np[l] -= current_lr * (mw_np[l] / bc1) / (np.sqrt(vw_np[l] / bc2) + eps)

                    mb_np[l] = beta1 * mb_np[l] + (1.0 - beta1) * gb
                    vb_np[l] = beta2 * vb_np[l] + (1.0 - beta2) * (gb * gb)
                    b_np[l] -= current_lr * (mb_np[l] / bc1) / (np.sqrt(vb_np[l] / bc2) + eps)

            # Sync back to plain lists for clean snapshot/JSON portability
            self.weights = [arr.tolist() for arr in w_np]
            self.biases = [arr.tolist() for arr in b_np]
            self.m_w = [arr.tolist() for arr in mw_np]
            self.v_w = [arr.tolist() for arr in vw_np]
            self.m_b = [arr.tolist() for arr in mb_np]
            self.v_b = [arr.tolist() for arr in vb_np]

            train_loss = epoch_loss_sum / n
            extra = on_evaluate_epoch(epoch, train_loss) if on_evaluate_epoch else None
            curve.append(
                EpochMetric(
                    epoch=epoch,
                    train_loss=train_loss,
                    new_task_mse=extra.get("new_task_mse") if extra else None,
                    old_task_mse=extra.get("old_task_mse") if extra else None,
                )
            )

        return curve

    def _fit_pure_python(
        self,
        samples: Sequence[Sample],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        seed: int,
        on_evaluate_epoch: Optional[Callable[[int, float], Optional[Dict[str, float]]]],
        lr_decay: str = "cosine",
    ) -> List[EpochMetric]:
        rng = random.Random(seed)
        n = len(samples)
        bs = min(batch_size, n)
        indices = list(range(n))
        num_layers = len(self.weights)

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        min_lr = learning_rate * 0.12
        curve: List[EpochMetric] = []

        for epoch in range(1, epochs + 1):
            if lr_decay == "cosine" and epochs > 1:
                current_lr = min_lr + 0.5 * (learning_rate - min_lr) * (
                    1.0 + math.cos(math.pi * (epoch - 1) / (epochs - 1))
                )
            else:
                current_lr = learning_rate

            rng.shuffle(indices)
            epoch_loss_sum = 0.0

            for start in range(0, n, bs):
                end = min(start + bs, n)
                cur_bs = end - start

                grad_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
                grad_b = [[0.0 for _ in layer] for layer in self.biases]

                for idx in indices[start:end]:
                    s = samples[idx]
                    activations: List[List[float]] = [[float(v) for v in s.x]]
                    cur = activations[0]

                    for l in range(num_layers):
                        w_l = self.weights[l]
                        b_l = self.biases[l]
                        is_out = l == num_layers - 1
                        nxt = [0.0] * len(w_l)
                        for o, w_row in enumerate(w_l):
                            total = b_l[o]
                            for i, a_val in enumerate(cur):
                                total += w_row[i] * a_val
                            nxt[o] = total if is_out else math.tanh(total)
                        activations.append(nxt)
                        cur = nxt

                    err = cur[0] - s.y
                    epoch_loss_sum += err * err

                    deltas: List[List[float]] = [[0.0] * len(b) for b in self.biases]
                    deltas[-1][0] = 2.0 * err

                    for l in range(num_layers - 2, -1, -1):
                        next_w = self.weights[l + 1]
                        next_delta = deltas[l + 1]
                        act = activations[l + 1]
                        cur_delta = deltas[l]
                        for o in range(len(cur_delta)):
                            back = 0.0
                            for k, nd in enumerate(next_delta):
                                back += next_w[k][o] * nd
                            a_o = act[o]
                            cur_delta[o] = back * (1.0 - a_o * a_o)

                    for l in range(num_layers):
                        prev_act = activations[l]
                        cur_delta = deltas[l]
                        gw_l = grad_w[l]
                        gb_l = grad_b[l]
                        for o, d in enumerate(cur_delta):
                            gb_l[o] += d
                            gw_row = gw_l[o]
                            for i, a_i in enumerate(prev_act):
                                gw_row[i] += d * a_i

                self.adam_step += 1
                bc1 = 1.0 - (beta1 ** self.adam_step)
                bc2 = 1.0 - (beta2 ** self.adam_step)
                inv_bs = 1.0 / cur_bs

                for l in range(num_layers):
                    for o in range(len(self.weights[l])):
                        gb = grad_b[l][o] * inv_bs
                        self.m_b[l][o] = beta1 * self.m_b[l][o] + (1.0 - beta1) * gb
                        self.v_b[l][o] = beta2 * self.v_b[l][o] + (1.0 - beta2) * gb * gb
                        self.biases[l][o] -= (
                            current_lr
                            * (self.m_b[l][o] / bc1)
                            / (math.sqrt(self.v_b[l][o] / bc2) + eps)
                        )

                        w_row = self.weights[l][o]
                        mw_row = self.m_w[l][o]
                        vw_row = self.v_w[l][o]
                        gw_row = grad_w[l][o]
                        for i in range(len(w_row)):
                            gw = gw_row[i] * inv_bs
                            mw_row[i] = beta1 * mw_row[i] + (1.0 - beta1) * gw
                            vw_row[i] = beta2 * vw_row[i] + (1.0 - beta2) * gw * gw
                            w_row[i] -= (
                                current_lr
                                * (mw_row[i] / bc1)
                                / (math.sqrt(vw_row[i] / bc2) + eps)
                            )

            train_loss = epoch_loss_sum / n
            extra = on_evaluate_epoch(epoch, train_loss) if on_evaluate_epoch else None
            curve.append(
                EpochMetric(
                    epoch=epoch,
                    train_loss=train_loss,
                    new_task_mse=extra.get("new_task_mse") if extra else None,
                    old_task_mse=extra.get("old_task_mse") if extra else None,
                )
            )

        return curve

    # ------------------------------------------------------------------
    # M1 Multi-Class Softmax / Cross-Entropy Support (for Sequence NER)
    # ------------------------------------------------------------------

    def predict_logits(self, x: Sequence[float]) -> List[float]:
        cur: List[float] = [float(v) for v in x]
        num_layers = len(self.weights)
        for l in range(num_layers):
            w_layer = self.weights[l]
            b_layer = self.biases[l]
            is_out = l == num_layers - 1
            nxt: List[float] = []
            for o, w_row in enumerate(w_layer):
                s = b_layer[o]
                for i, val in enumerate(cur):
                    s += w_row[i] * val
                nxt.append(s if is_out else math.tanh(s))
            cur = nxt
        return cur

    @staticmethod
    def _softmax_vec(logits: Sequence[float]) -> List[float]:
        max_v = max(logits)
        exps = [math.exp(v - max_v) for v in logits]
        denom = max(1e-12, sum(exps))
        return [e / denom for e in exps]

    def predict_proba(self, x: Sequence[float]) -> List[float]:
        return self._softmax_vec(self.predict_logits(x))

    def predict_proba_batch(self, inputs: Sequence[Sequence[float]]) -> List[List[float]]:
        if not inputs:
            return []
        if HAS_NUMPY:
            cur = np.asarray(inputs, dtype=np.float64)
            num_layers = len(self.weights)
            for l in range(num_layers):
                w = np.asarray(self.weights[l], dtype=np.float64)
                b = np.asarray(self.biases[l], dtype=np.float64)
                z = cur @ w.T + b
                cur = z if l == num_layers - 1 else np.tanh(z)
            shifted = cur - np.max(cur, axis=1, keepdims=True)
            exps = np.exp(shifted)
            probs = exps / np.maximum(1e-12, np.sum(exps, axis=1, keepdims=True))
            return probs.tolist()
        return [self.predict_proba(pt) for pt in inputs]

    def fit_classification(
        self,
        inputs: Sequence[Sequence[float]],
        targets: Sequence[object],
        *,
        epochs: int = 40,
        batch_size: int = 64,
        learning_rate: float = 0.012,
        seed: int = 1001,
        lr_decay: str = "cosine",
        on_evaluate_epoch: Optional[Callable[[int, float], Optional[Dict[str, float]]]] = None,
    ) -> List[EpochMetric]:
        """
        Trains multi-class MLP with Softmax + Cross-Entropy loss.
        `targets` accepts either hard integer class IDs `int` (one-hot encoded)
        or soft probability distributions `Sequence[float]` (for sequence distillation).
        """
        if not inputs:
            return []
        num_classes = self.layer_sizes[-1]
        n = len(inputs)
        soft_targets: List[List[float]] = []
        for t in targets:
            if isinstance(t, (int,)):
                vec = [0.0] * num_classes
                vec[int(t)] = 1.0
                soft_targets.append(vec)
            else:
                soft_targets.append([float(v) for v in t])  # type: ignore[union-attr]

        if HAS_NUMPY:
            return self._fit_classification_numpy(
                inputs,
                soft_targets,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed,
                lr_decay=lr_decay,
                on_evaluate_epoch=on_evaluate_epoch,
            )
        return self._fit_classification_pure_python(
            inputs,
            soft_targets,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            lr_decay=lr_decay,
            on_evaluate_epoch=on_evaluate_epoch,
        )

    def _fit_classification_numpy(
        self,
        inputs: Sequence[Sequence[float]],
        soft_targets: List[List[float]],
        *,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        seed: int,
        lr_decay: str,
        on_evaluate_epoch: Optional[Callable[[int, float], Optional[Dict[str, float]]]],
    ) -> List[EpochMetric]:
        x_all = np.asarray(inputs, dtype=np.float64)
        y_all = np.asarray(soft_targets, dtype=np.float64)
        n = x_all.shape[0]
        bs = min(batch_size, n)
        rng = random.Random(seed)
        indices = list(range(n))

        num_layers = len(self.weights)
        w_np = [np.asarray(w, dtype=np.float64) for w in self.weights]
        b_np = [np.asarray(b, dtype=np.float64) for b in self.biases]
        mw_np = [np.asarray(mw, dtype=np.float64) for mw in self.m_w]
        vw_np = [np.asarray(vw, dtype=np.float64) for vw in self.v_w]
        mb_np = [np.asarray(mb, dtype=np.float64) for mb in self.m_b]
        vb_np = [np.asarray(vb, dtype=np.float64) for vb in self.v_b]

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        min_lr = learning_rate * 0.12
        curve: List[EpochMetric] = []

        for epoch in range(1, epochs + 1):
            if lr_decay == "cosine" and epochs > 1:
                current_lr = min_lr + 0.5 * (learning_rate - min_lr) * (
                    1.0 + math.cos(math.pi * (epoch - 1) / (epochs - 1))
                )
            else:
                current_lr = learning_rate

            rng.shuffle(indices)
            epoch_loss_sum = 0.0

            for start in range(0, n, bs):
                batch_idx = indices[start : start + bs]
                xb = x_all[batch_idx]
                yb = y_all[batch_idx]
                cur_bs = xb.shape[0]

                activations = [xb]
                cur = xb
                for l in range(num_layers):
                    z = cur @ w_np[l].T + b_np[l]
                    cur = z if l == num_layers - 1 else np.tanh(z)
                    activations.append(cur)

                shifted = cur - np.max(cur, axis=1, keepdims=True)
                exps = np.exp(shifted)
                probs = exps / np.maximum(1e-12, np.sum(exps, axis=1, keepdims=True))
                epoch_loss_sum += float(-np.sum(yb * np.log(np.maximum(1e-12, probs))))

                delta = (probs - yb) / cur_bs
                self.adam_step += 1
                bc1 = 1.0 - (beta1 ** self.adam_step)
                bc2 = 1.0 - (beta2 ** self.adam_step)

                for l in range(num_layers - 1, -1, -1):
                    gw = delta.T @ activations[l]
                    gb = np.sum(delta, axis=0)

                    if l > 0:
                        delta = (delta @ w_np[l]) * (1.0 - activations[l] ** 2)

                    mw_np[l] = beta1 * mw_np[l] + (1.0 - beta1) * gw
                    vw_np[l] = beta2 * vw_np[l] + (1.0 - beta2) * (gw * gw)
                    w_np[l] -= current_lr * (mw_np[l] / bc1) / (np.sqrt(vw_np[l] / bc2) + eps)

                    mb_np[l] = beta1 * mb_np[l] + (1.0 - beta1) * gb
                    vb_np[l] = beta2 * vb_np[l] + (1.0 - beta2) * (gb * gb)
                    b_np[l] -= current_lr * (mb_np[l] / bc1) / (np.sqrt(vb_np[l] / bc2) + eps)

            self.weights = [arr.tolist() for arr in w_np]
            self.biases = [arr.tolist() for arr in b_np]
            self.m_w = [arr.tolist() for arr in mw_np]
            self.v_w = [arr.tolist() for arr in vw_np]
            self.m_b = [arr.tolist() for arr in mb_np]
            self.v_b = [arr.tolist() for arr in vb_np]

            train_loss = epoch_loss_sum / n
            extra = on_evaluate_epoch(epoch, train_loss) if on_evaluate_epoch else None
            curve.append(
                EpochMetric(
                    epoch=epoch,
                    train_loss=train_loss,
                    new_task_mse=extra.get("new_task_mse") if extra else None,
                    old_task_mse=extra.get("old_task_mse") if extra else None,
                )
            )
        return curve

    def _fit_classification_pure_python(
        self,
        inputs: Sequence[Sequence[float]],
        soft_targets: List[List[float]],
        *,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        seed: int,
        lr_decay: str,
        on_evaluate_epoch: Optional[Callable[[int, float], Optional[Dict[str, float]]]],
    ) -> List[EpochMetric]:
        rng = random.Random(seed)
        n = len(inputs)
        bs = min(batch_size, n)
        indices = list(range(n))
        num_layers = len(self.weights)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        min_lr = learning_rate * 0.12
        curve: List[EpochMetric] = []

        for epoch in range(1, epochs + 1):
            current_lr = (
                min_lr + 0.5 * (learning_rate - min_lr) * (1.0 + math.cos(math.pi * (epoch - 1) / (epochs - 1)))
                if (lr_decay == "cosine" and epochs > 1)
                else learning_rate
            )
            rng.shuffle(indices)
            epoch_loss_sum = 0.0

            for start in range(0, n, bs):
                batch_idx = indices[start : start + bs]
                cur_bs = len(batch_idx)
                grad_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
                grad_b = [[0.0 for _ in layer] for layer in self.biases]

                for idx in batch_idx:
                    activations: List[List[float]] = [[float(v) for v in inputs[idx]]]
                    cur = activations[0]
                    for l in range(num_layers):
                        w_l = self.weights[l]
                        b_l = self.biases[l]
                        is_out = l == num_layers - 1
                        nxt = [0.0] * len(w_l)
                        for o, w_row in enumerate(w_l):
                            total = b_l[o]
                            for i, a_val in enumerate(cur):
                                total += w_row[i] * a_val
                            nxt[o] = total if is_out else math.tanh(total)
                        activations.append(nxt)
                        cur = nxt

                    probs = self._softmax_vec(cur)
                    y_vec = soft_targets[idx]
                    for c_i, p_c in enumerate(probs):
                        if y_vec[c_i] > 0:
                            epoch_loss_sum += -y_vec[c_i] * math.log(max(1e-12, p_c))

                    deltas: List[List[float]] = [[0.0] * len(b) for b in self.biases]
                    deltas[-1] = [probs[c_i] - y_vec[c_i] for c_i in range(len(probs))]

                    for l in range(num_layers - 2, -1, -1):
                        next_w = self.weights[l + 1]
                        next_d = deltas[l + 1]
                        act = activations[l + 1]
                        cur_d = deltas[l]
                        for o in range(len(cur_d)):
                            back = 0.0
                            for k in range(len(next_d)):
                                back += next_w[k][o] * next_d[k]
                            cur_d[o] = back * (1.0 - act[o] * act[o])

                    for l in range(num_layers):
                        prev_act = activations[l]
                        cur_d = deltas[l]
                        gw_l = grad_w[l]
                        gb_l = grad_b[l]
                        for o, d in enumerate(cur_d):
                            gb_l[o] += d
                            gw_row = gw_l[o]
                            for i, a_i in enumerate(prev_act):
                                gw_row[i] += d * a_i

                self.adam_step += 1
                bc1 = 1.0 - (beta1 ** self.adam_step)
                bc2 = 1.0 - (beta2 ** self.adam_step)
                inv_bs = 1.0 / cur_bs
                for l in range(num_layers):
                    for o in range(len(self.weights[l])):
                        gb = grad_b[l][o] * inv_bs
                        self.m_b[l][o] = beta1 * self.m_b[l][o] + (1.0 - beta1) * gb
                        self.v_b[l][o] = beta2 * self.v_b[l][o] + (1.0 - beta2) * gb * gb
                        self.biases[l][o] -= current_lr * (self.m_b[l][o] / bc1) / (math.sqrt(self.v_b[l][o] / bc2) + eps)
                        w_row = self.weights[l][o]
                        mw_row = self.m_w[l][o]
                        vw_row = self.v_w[l][o]
                        gw_row = grad_w[l][o]
                        for i in range(len(w_row)):
                            gw = gw_row[i] * inv_bs
                            mw_row[i] = beta1 * mw_row[i] + (1.0 - beta1) * gw
                            vw_row[i] = beta2 * vw_row[i] + (1.0 - beta2) * gw * gw
                            w_row[i] -= current_lr * (mw_row[i] / bc1) / (math.sqrt(vw_row[i] / bc2) + eps)

            train_loss = epoch_loss_sum / n
            extra = on_evaluate_epoch(epoch, train_loss) if on_evaluate_epoch else None
            curve.append(
                EpochMetric(
                    epoch=epoch,
                    train_loss=train_loss,
                    new_task_mse=extra.get("new_task_mse") if extra else None,
                    old_task_mse=extra.get("old_task_mse") if extra else None,
                )
            )
        return curve
