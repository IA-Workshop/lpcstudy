"""Train the small neural networks of the state estimator and the allocator.

The study design is docs/study/proposal_and_methods_v3.md (v3). A
*multilayer perceptron* (MLP) is a simple feed-forward neural network. The
physics-based forecaster (PLP) estimates the hidden state from a noisy delay
vector. ``estimation.py`` does this in two stages. The first stage is an MLP
from this module, which predicts a first guess of the state. The
model-based refinement then improves that guess. ``allocation.py`` uses
``train_mlp`` for its learned error predictor.

Training uses the Adam optimizer on the mean squared error. For the state
estimator, each minibatch gets new observation noise. Thus the network
approximates the posterior-mean estimate of the state under the attractor
prior, at the training noise level. The posterior mean is the mean of the
states that can make the observation. ``train_estimator`` trains several
widths and keeps the smallest width that is almost as good as the best.
``TrainedNetwork.weights_digest`` makes a fingerprint of the weights with
the digest of ``provenance.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .provenance import array_digest

# Network parameters: one (weight, bias) pair for each layer.
Params = list[tuple[jnp.ndarray, jnp.ndarray]]


def init_mlp(sizes: list[int], key: jax.Array) -> Params:
    """Make He-uniform MLP weights and zero biases.

    He-uniform draws each weight uniformly in ``[-b, b]``, with
    ``b = sqrt(6 / fan_in)``. This standard choice keeps the size of the
    signal almost constant from layer to layer.

    Parameters
    ----------
    sizes : list[int]
        Layer widths, input and output included.
    key : jax.Array
        Key of the JAX pseudo-random number generator.

    Returns
    -------
    Params
        One ``(weight, bias)`` pair for each layer.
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

    GELU is a smooth activation function, similar to ReLU.

    Parameters
    ----------
    params : Params
        Network parameters.
    inputs : jnp.ndarray
        Inputs, shape ``(..., d_in)`` for ``d_in`` input values.

    Returns
    -------
    jnp.ndarray
        Outputs, shape ``(..., d_out)`` for ``d_out`` output values.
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

    Attributes
    ----------
    params : Params
        Network parameters.
    in_mean, in_scale : np.ndarray
        Mean and scale of the input standardization.
    out_mean, out_scale : np.ndarray
        Mean and scale that convert the outputs back to the original units.
    val_loss : float
        Validation mean squared error in the original output units: the
        mean over the samples of the sum over the output values.
    width : int
        Hidden width.
    """

    params: Params
    in_mean: np.ndarray
    in_scale: np.ndarray
    out_mean: np.ndarray
    out_scale: np.ndarray
    val_loss: float
    width: int

    def weights_digest(self) -> str:
        """Return the SHA-256 digest of the weights, as a provenance record.

        The arrays go in the order W1, b1, W2, b2, ..., each flattened in C
        order as float64, and ``provenance.array_digest`` hashes them. Thus
        the digest covers only ``params``. The standardization arrays are
        functions of the training data, and the digest excludes them. A
        digest difference between two runs with the same trajectory shows
        that the weights are different.

        Returns
        -------
        str
            64 lowercase hexadecimal characters.

        Raises
        ------
        TypeError
            If a parameter array is not float64. The function converts no
            value silently: the concatenation would promote a float32
            parameter next to float64 parameters.
        """
        arrays = [np.asarray(a) for layer in self.params for a in layer]
        bad = sorted({str(a.dtype) for a in arrays if a.dtype != np.float64})
        if bad:
            raise TypeError(
                f"weights_digest needs float64 parameters, got {', '.join(bad)}"
            )
        return array_digest(np.concatenate([a.ravel() for a in arrays]))

    def predict(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """Evaluate the network in the original units.

        Parameters
        ----------
        inputs : jnp.ndarray
            Inputs, shape ``(..., d_in)``.

        Returns
        -------
        jnp.ndarray
            Predictions, shape ``(..., d_out)``.
        """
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

    Parameters
    ----------
    inputs : np.ndarray
        Inputs without noise, shape ``(n, d_in)``.
    targets : np.ndarray
        Targets, shape ``(n, d_out)``.
    width : int
        Hidden width.
    epochs : int
        Number of passes over the training data.
    rng : np.random.Generator
        The only source of randomness, used in a fixed order. First come
        the two 32-bit seeds of the JAX keys (initialization, then the
        epoch stream), each ``int(rng.integers(0, 2**32))``. Then come the
        validation permutation and, after the training, the validation
        input noise. The keys come first, so that they do not depend on
        ``len(inputs)`` through the number of values that
        ``Generator.permutation`` uses. The caller makes the generator from
        ``make_rng`` labels.
    input_noise : float, optional
        Standard deviation of the Gaussian noise on the inputs. Each
        minibatch gets new noise, and the validation set gets noise once.
    batch_size : int, optional
        Minibatch size.
    learning_rate : float, optional
        Peak learning rate, with a cosine decay to 1 % of it.
    val_fraction : float, optional
        Fraction of the samples for validation.

    Returns
    -------
    TrainedNetwork
        Trained network and its validation loss.
    """
    # Draw the seeds of the two 32-bit JAX keys first. The number of values
    # that Generator.permutation uses depends on len(inputs).
    init_seed = int(rng.integers(0, 2**32))
    epoch_seed = int(rng.integers(0, 2**32))
    n_samples = len(inputs)
    order = rng.permutation(n_samples)
    n_val = max(1, int(val_fraction * n_samples))
    val_idx, train_idx = order[:n_val], order[n_val:]
    in_mean = inputs[train_idx].mean(axis=0)
    in_scale = np.sqrt(inputs[train_idx].var(axis=0) + input_noise**2)
    out_mean = targets[train_idx].mean(axis=0)
    out_scale = targets[train_idx].std(axis=0) + 1e-12
    x_train = jnp.asarray((inputs[train_idx] - in_mean) / in_scale)
    y_train = jnp.asarray((targets[train_idx] - out_mean) / out_scale)
    noise_scaled = jnp.asarray(input_noise / in_scale)

    params = init_mlp(
        [inputs.shape[1], width, width, targets.shape[1]],
        jax.random.PRNGKey(init_seed),
    )
    steps_per_epoch = max(1, len(train_idx) // batch_size)
    schedule = optax.cosine_decay_schedule(
        learning_rate, epochs * steps_per_epoch, alpha=0.01
    )
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(params)

    def loss_fn(p: Params, xb: jnp.ndarray, yb: jnp.ndarray) -> jnp.ndarray:
        """Return the mean squared error of the network on one batch."""
        return jnp.mean((apply_mlp(p, xb) - yb) ** 2)

    @jax.jit
    def run_epoch(
        p: Params, state: optax.OptState, key: jax.Array
    ) -> tuple[Params, optax.OptState]:
        """Run one epoch of minibatch updates, with new noise on each batch."""
        perm_key, noise_key = jax.random.split(key)
        perm = jax.random.permutation(perm_key, x_train.shape[0])
        perm = perm[: steps_per_epoch * batch_size].reshape(
            steps_per_epoch, batch_size
        )
        noise = (
            jax.random.normal(
                noise_key, (steps_per_epoch, batch_size, x_train.shape[1])
            )
            * noise_scaled
        )

        def step(carry, batch):
            """Apply one Adam update for one minibatch."""
            p_c, s_c = carry
            idx, eps = batch
            grads = jax.grad(loss_fn)(p_c, x_train[idx] + eps, y_train[idx])
            updates, s_c = optimizer.update(grads, s_c, p_c)
            return (optax.apply_updates(p_c, updates), s_c), None

        (p, state), _ = jax.lax.scan(step, (p, state), (perm, noise))
        return p, state

    key = jax.random.PRNGKey(epoch_seed)
    for _ in range(epochs):
        key, sub = jax.random.split(key)
        params, opt_state = run_epoch(params, opt_state, sub)

    net = TrainedNetwork(
        params=params,
        in_mean=in_mean,
        in_scale=in_scale,
        out_mean=out_mean,
        out_scale=out_scale,
        val_loss=np.nan,
        width=width,
    )
    val_inputs = inputs[val_idx] + input_noise * rng.standard_normal(
        inputs[val_idx].shape
    )
    residual = (
        np.asarray(net.predict(jnp.asarray(val_inputs))) - targets[val_idx]
    )
    net.val_loss = float(np.mean(np.sum(residual**2, axis=1)))
    return net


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

    Parameters
    ----------
    inputs : np.ndarray
        Delay vectors without noise, shape ``(n, D)`` for ``D`` delays.
    targets : np.ndarray
        Whitened latent states, shape ``(n, m)`` for ``m`` state variables.
    noise : float
        Training level of the observation noise (fraction of ``sigma_x``).
    widths : tuple[int, ...]
        Candidate hidden widths.
    epochs : int
        Training epochs.
    stream : Callable[[int], np.random.Generator]
        Gives a new generator for each width. The caller makes it from
        ``make_rng`` labels that include the width. Thus each width trains
        from an independent stream, which does not depend on the other
        widths.

    Returns
    -------
    tuple[TrainedNetwork, dict[int, float]]
        The selected network, and the validation loss of each width.
    """
    nets = {
        w: train_mlp(inputs, targets, w, epochs, stream(w), input_noise=noise)
        for w in widths
    }
    losses = {w: net.val_loss for w, net in nets.items()}
    best = min(losses.values())
    chosen = min(w for w, loss in losses.items() if loss <= 1.05 * best)
    return nets[chosen], losses
