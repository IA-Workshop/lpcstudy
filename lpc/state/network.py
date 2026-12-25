"""Train the small neural networks of the state estimator and the allocator.

A *multilayer perceptron* (MLP) is a simple feed-forward neural network. In
``estimator``, it predicts a first guess of the hidden state from a noisy delay
vector. ``lpc.blend.error_predictor`` uses ``train_mlp`` too.

Training uses the Adam optimizer on the mean squared error. For the state
estimator, each minibatch gets new observation noise. Thus the network
approximates the posterior-mean estimate of the state under the attractor
prior, at the training noise level. The posterior mean is the mean of the
states that can make the observation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from lpc.digests import array_digest

# Network parameters: one (weight, bias) pair for each layer.
Params = list[tuple[jnp.ndarray, jnp.ndarray]]


def init_mlp(sizes: list[int], key: jax.Array) -> Params:
    """Make He-uniform MLP weights and zero biases.

    He-uniform draws each weight uniformly in ``[-b, b]``, with
    ``b = sqrt(6 / fan_in)``. This standard choice keeps the size of the
    signal almost constant from layer to layer. ``sizes`` holds the layer
    widths, input and output included.
    """
    params: Params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        key, sub = jax.random.split(key)
        bound = jnp.sqrt(6.0 / fan_in)
        weight = jax.random.uniform(
            sub, (fan_in, fan_out), minval=-bound, maxval=bound
        )
        params.append((weight, jnp.zeros(fan_out)))
    return params


def apply_mlp(params: Params, inputs: jnp.ndarray) -> jnp.ndarray:
    """Evaluate the MLP with GELU hidden activations and a linear output.

    GELU is a smooth activation function, similar to ReLU. The last axis of
    the inputs and of the outputs holds the values of one sample.
    """
    hidden = inputs
    for weight, bias in params[:-1]:
        hidden = jax.nn.gelu(hidden @ weight + bias)
    weight, bias = params[-1]
    return hidden @ weight + bias


@dataclass
class TrainedNetwork:
    """Hold a trained MLP and the standardization of its inputs and outputs.

    The standardization subtracts a mean and divides by a scale, so that
    the network gets values of order one. ``predict`` reverses it, so that
    the callers use the original units.
    """

    params: Params
    """Network parameters."""

    in_mean: np.ndarray
    """Mean of the inputs."""

    in_scale: np.ndarray
    """Scale of the inputs."""

    out_mean: np.ndarray
    """Mean of the outputs."""

    out_scale: np.ndarray
    """Scale of the outputs."""

    val_loss: float
    """Validation mean squared error in the original output units.

    It is the mean over the samples of the sum over the output values."""

    width: int
    """Hidden width."""

    def weights_digest(self) -> str:
        """Return the SHA-256 digest of the weights, as a provenance record.

        ``digests.array_digest`` hashes the arrays W1, b1, W2, b2, ... The
        digest excludes the standardization arrays, which are functions of
        the training data. A different digest for the same trajectory shows
        that the weights are different.

        Raises
        ------
        TypeError
            If a parameter array is not float64. No value is converted
            silently: the concatenation would promote a float32 parameter.
        """
        arrays = [np.asarray(a) for layer in self.params for a in layer]
        bad = sorted({str(a.dtype) for a in arrays if a.dtype != np.float64})
        if bad:
            raise TypeError(
                f"weights_digest needs float64 parameters, got {', '.join(bad)}"
            )
        return array_digest(np.concatenate([a.ravel() for a in arrays]))

    def predict(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """Evaluate the network in the original units."""
        scaled = (inputs - self.in_mean) / self.in_scale
        return apply_mlp(self.params, scaled) * self.out_scale + self.out_mean


def train_mlp(
    inputs: np.ndarray,
    targets: np.ndarray,
    width: int,
    epochs: int,
    rng: np.random.Generator,
    input_noise: float = 0.0,
    batch_size: int = 256,
    learning_rate: float = 2e-3,
    val_fraction: float = 0.1,
) -> TrainedNetwork:
    """Train an MLP with two hidden layers by minibatch Adam on the MSE.

    ``input_noise`` is the standard deviation of the Gaussian noise on the
    inputs. Each minibatch gets new noise, and the validation set gets noise
    once. ``learning_rate`` is the peak rate, with a cosine decay to 1 % of it.
    ``val_fraction`` of the samples are for validation.

    ``rng`` is the only source of randomness, used in a fixed order: the seeds
    of the initialization and of the epochs, the validation permutation and,
    after the training, the validation noise. The caller makes it from
    ``make_rng`` labels.
    """
    # Draw the seeds of the two 32-bit JAX keys first. The number of values
    # that Generator.permutation uses depends on len(inputs).
    init_seed = int(rng.integers(0, 2**32))
    epoch_seed = int(rng.integers(0, 2**32))
    order = rng.permutation(len(inputs))
    n_val = max(1, int(val_fraction * len(inputs)))
    val_idx, train_idx = order[:n_val], order[n_val:]
    x_train, y_train = inputs[train_idx], targets[train_idx]
    sizes = [inputs.shape[1], width, width, targets.shape[1]]
    net = TrainedNetwork(
        params=init_mlp(sizes, jax.random.PRNGKey(init_seed)),
        in_mean=x_train.mean(axis=0),
        in_scale=np.sqrt(x_train.var(axis=0) + input_noise**2),
        out_mean=y_train.mean(axis=0),
        out_scale=y_train.std(axis=0) + 1e-12,
        val_loss=np.nan,
        width=width,
    )
    net.params = _run_training(
        net.params,
        _TrainingSet(
            inputs=jnp.asarray((x_train - net.in_mean) / net.in_scale),
            targets=jnp.asarray((y_train - net.out_mean) / net.out_scale),
            noise=jnp.asarray(input_noise / net.in_scale),
        ),
        jax.random.PRNGKey(epoch_seed),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    clean = inputs[val_idx]
    noisy = clean + input_noise * rng.standard_normal(clean.shape)
    residual = np.asarray(net.predict(jnp.asarray(noisy))) - targets[val_idx]
    net.val_loss = float(np.mean(np.sum(residual**2, axis=1)))
    return net


class _TrainingSet(NamedTuple):
    """Hold the standardized samples, and the noise level of each input."""

    inputs: jnp.ndarray
    targets: jnp.ndarray
    noise: jnp.ndarray


def _run_training(
    params: Params,
    samples: _TrainingSet,
    key: jax.Array,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> Params:
    """Run all epochs of the Adam optimizer and return the parameters."""
    n_batches = max(1, len(samples.inputs) // batch_size)
    schedule = optax.cosine_decay_schedule(
        learning_rate, epochs * n_batches, alpha=0.01
    )
    optimizer = optax.adam(schedule)
    state = optimizer.init(params)
    run_epoch = _make_epoch(samples, optimizer, (n_batches, batch_size))
    for _ in range(epochs):
        key, sub = jax.random.split(key)
        params, state = run_epoch(params, state, sub)
    return params


def _make_epoch(
    samples: _TrainingSet,
    optimizer: optax.GradientTransformation,
    shape: tuple[int, int],
) -> Callable:
    """Compile one epoch: ``shape`` is (number of batches, batch size)."""

    def loss(p: Params, xb: jnp.ndarray, yb: jnp.ndarray) -> jnp.ndarray:
        """Return the mean squared error of the network on one batch."""
        return jnp.mean((apply_mlp(p, xb) - yb) ** 2)

    def step(carry, batch):
        """Apply one Adam update for one minibatch."""
        params, state = carry
        idx, noise = batch
        grads = jax.grad(loss)(
            params, samples.inputs[idx] + noise, samples.targets[idx]
        )
        updates, state = optimizer.update(grads, state, params)
        return (optax.apply_updates(params, updates), state), None

    @jax.jit
    def run_epoch(
        params: Params, state: optax.OptState, key: jax.Array
    ) -> tuple[Params, optax.OptState]:
        """Run one epoch of minibatch updates, with new noise on each batch."""
        perm_key, noise_key = jax.random.split(key)
        count, width = samples.inputs.shape
        order = jax.random.permutation(perm_key, count)
        order = order[: shape[0] * shape[1]].reshape(shape)
        noise = jax.random.normal(noise_key, (*shape, width)) * samples.noise
        carry, _ = jax.lax.scan(step, (params, state), (order, noise))
        return carry

    return run_epoch


def train_estimator(
    inputs: np.ndarray,
    targets: np.ndarray,
    noise: float,
    widths: tuple[int, ...],
    epochs: int,
    stream: Callable[[int], np.random.Generator],
) -> tuple[TrainedNetwork, dict[int, float]]:
    """Train the state estimator ``psi`` at several widths, and select one.

    The capacity rule keeps the smallest width with a validation error in
    5 % of the best. Thus the study does not use a larger network that is
    not clearly better.

    ``inputs`` are delay vectors without noise, and ``targets`` the whitened
    latent states. ``noise`` is the training level of the observation noise
    (fraction of sigma_x). ``stream`` gives a new generator for each width,
    from ``make_rng`` labels that include the width. Thus no width depends on
    the other widths.

    Returns the selected network, and the validation loss of each width.
    """
    nets = {
        w: train_mlp(inputs, targets, w, epochs, stream(w), input_noise=noise)
        for w in widths
    }
    losses = {w: net.val_loss for w, net in nets.items()}
    best = min(losses.values())
    chosen = min(w for w, loss in losses.items() if loss <= 1.05 * best)
    return nets[chosen], losses
