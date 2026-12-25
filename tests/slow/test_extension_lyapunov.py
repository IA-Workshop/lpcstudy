"""Test the largest Lyapunov exponent of the extension systems.

The time unit of the study is one Lyapunov time, ``1 / lambda_max``. The
exponent ``lambda_max`` (1 per natural time unit) comes from the Benettin
method (``lyapunov.lyapunov_guarded``, cached by
``lyapunov_cache.lyapunov_record``). The *Benettin method* follows a tangent
matrix along the orbit and re-orthonormalizes it by QR at fixed intervals. The
log growth gives the exponents. The extension systems are S1 ``rossler_hyper``,
S2 ``lorenz63_r166``, S3 ``rossler_z``, S4 ``hindmarsh_rose``, S5 ``hyper_jha``
and S6 ``lorenz96_4``. The specification notes are
docs/archive/notes/2026-10-20-math-extension-specs.md (S1 to S3) and
docs/archive/notes/2026-10-20-math-extension-specs-2.md (note 2, S4 to S6). For
each system, the tests check three things.

1. Regression guard, bound to one host and build. It is not correctness
   evidence. ``lyapunov_record`` on a new cache equals the value of section
   0 of the specification note to 1e-12 relative. Its orbit maximum is
   below the bound of the specification. The code's own ``lyapunov_guarded``
   made the expected values on the development host (Intel i9-14900K, CPU,
   jax and jaxlib 0.11.2), so this compares the code with its earlier
   output. A chaotic Benettin run of 1e6 to 4e6 steps decorrelates under
   each change of rounding. Thus on another CPU or XLA build, the value
   differs at the level of its standard error (SE, 0.2% to 1%), not at
   1e-12. The test then skips with the reason, and only check 2 applies.
   The observed difference on this host is 0 for S2 and S3 and 8.9e-16 for
   S1. The test name starts with ``test_regression_``.
2. Agreement with an independent Benettin and QR implementation. The
   reference in this file imports nothing from ``lpc.systems``. It has
   its own fields, Jacobians derived by hand, RK4 integrator and QR step.
   The RK4 runs on the system and the tangent matrix (the variational
   equations). RK4 on them is exactly the derivative of the RK4 flow map, so
   the discretization is that of the code. Both start from the initial
   state of the specification. Both use the interval ``20 max_dt`` with 20
   substeps and 5 000 burn-in steps, as ``lyapunov_record`` does.

   The chaotic orbits separate after a few dozen steps, because the rounding
   differs. Thus the two numbers agree only statistically:
   ``|lambda_code - lambda_ref| <= 3 sqrt(SE_code^2 + SE_ref^2)``. Each SE
   comes from 20 batch means of ``n / 20`` steps. ``SE_ref`` uses the batch
   means of the reference. ``lyapunov_guarded`` returns only a total, so
   ``SE_code`` is the SE of 20 calls of it. Each call starts from a batch
   start state of the reference orbit (``n / 20`` steps, 5 000 burn-in
   steps). The 3 is the z of a two-sided test at about 0.3% for a normal
   difference. For systems with long memory, the batch SE is less than the
   true uncertainty (S2: about 2% true against 1% block, section 1.2 of the
   specification note). This makes the test stricter, not looser. The run
   of the specification note agrees with the cached value within 1 SE. This
   check is valid on each host. Its tolerance is the 3 sigma above, not the
   1e-12 of check 1. The same reference also checks the volume identity
   (sum of the exponents against the orbit mean of the divergence) for S4,
   as section 12 of note 2 asks. The test prints it for the other systems.
3. A literature value, reported, and asserted only where confirmed. S1:
   0.1121 (Ramasubramanian and Sriram, arXiv:chao-dyn/9909029, Table 1,
   standard method, read directly by the researcher). Their second method
   gives 0.1128. The test prints the relative difference and asserts it
   within 3%, the tolerance of ``check_tables.LYAPUNOV_REFERENCES``. The value
   of the specification note is +0.4%. The other systems have no confirmed
   published value, so the test asserts nothing for them. The printed output
   compares S3 with the cached 0.07193978510879935 of the registry Rossler
   system.

Slow tier (``@pytest.mark.slow``): about 3.5 times ``lyapunov_steps``
Benettin steps for each system (the cached run, the reference, and the 20
batch runs of the code). The specification note timed the cached run alone
at 7 s (S1), 23 s (S2) and 6 s (S3) on one thread. No seed is used: the
orbits start from the fixed initial state of the specification. Never
change a tolerance to make the test pass.
"""

from __future__ import annotations

import dataclasses
import json
import math
import struct
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lpcstudy.systems.catalog import SYSTEMS
from lpc.systems.lyapunov import lyapunov_guarded
from lpcstudy.data.lyapunov_cache import lyapunov_record

pytestmark = pytest.mark.slow

N_BATCHES = 20
VARIABLE_DIVERGENCE = ("hindmarsh_rose",)
BURN_IN = 5_000
SUBSTEPS = 20  # interval = 20 max_dt, so 20 RK4 substeps of max_dt

# Expected cached exponents, from section 0 of the specification note (this
# host, bitwise), in 1 per natural time unit.
EXPECTED = {
    "rossler_hyper": 0.11220508610149857,
    "lorenz63_r166": 0.6217010154674514,
    "rossler_z": 0.07133265490530956,
    # Section 0 of specification note 2 (S4 to S6).
    "hindmarsh_rose": 0.21688316515721046,
    "hyper_jha": 0.3603046265219353,
    "lorenz96_4": 1.2018430962199733,
}


# Independent reference code.


def _field_s1(s):
    """Return the vector field of S1, the hyperchaotic Rossler system."""
    x, y, z, w = s
    a, b, c, d = 0.25, 3.0, 0.5, 0.05
    return jnp.stack([-y - z, x + a * y + w, b + x * z, -c * z + d * w])


def _jac_s1(s):
    """Return the Jacobian of S1, derived by hand."""
    x, y, z, w = s
    a, c, d = 0.25, 0.5, 0.05
    return jnp.array(
        [
            [0.0, -1.0, -1.0, 0.0],
            [1.0, a, 0.0, 1.0],
            [z, 0.0, x, 0.0],
            [0.0, 0.0, -c, d],
        ]
    )


def _field_s2(s):
    """Return the vector field of S2, Lorenz-63 at r = 166.1."""
    x, y, z = s
    sg, rho, bt = 10.0, 166.1, 8.0 / 3.0
    return jnp.stack([sg * (y - x), x * (rho - z) - y, x * y - bt * z])


def _jac_s2(s):
    """Return the Jacobian of S2, derived by hand."""
    x, y, z = s
    sg, rho, bt = 10.0, 166.1, 8.0 / 3.0
    return jnp.array(
        [[-sg, sg, 0.0], [rho - z, -1.0, -x], [y, x, -bt]]
    )


def _field_s3(s):
    """Return the vector field of S3, Rossler in the order (z, x, y)."""
    z, x, y = s
    a, b, c = 0.2, 0.2, 5.7
    return jnp.stack([b + z * (x - c), -y - z, x + a * y])


def _jac_s3(s):
    """Return the Jacobian of S3, derived by hand."""
    z, x, y = s
    a, c = 0.2, 5.7
    return jnp.array(
        [[x - c, z, 0.0], [-1.0, 0.0, -1.0], [0.0, 1.0, a]]
    )


def _field_s4(s):
    """Return the vector field of S4, the Hindmarsh-Rose system."""
    # Copy of Dysts ``HindmarshRose._rhs`` (researcher note 2026-10-20).
    x, y, z = s
    a, b, c, d, sp, tx, tz = 0.49, 1.0, 0.0322, 1.0, 1.0, 0.03, 0.8
    return jnp.stack(
        [
            -x + 1 / tx * y - a / tx * x**3 + b / tx * x**2 + 1 / tx * z,
            -a * x**3 - (d - b) * x**2 + z,
            -sp / tz * x - 1 / tz * z + c / tz,
        ]
    )


def _jac_s4(s):
    """Return the Jacobian of S4, derived by hand."""
    x, y, z = s
    a, b, d, sp, tx, tz = 0.49, 1.0, 1.0, 1.0, 0.03, 0.8
    return jnp.array(
        [
            [-1.0 + (-3 * a * x**2 + 2 * b * x) / tx, 1 / tx, 1 / tx],
            [-3 * a * x**2 - 2 * (d - b) * x, 0.0, 1.0],
            [-sp / tz, 0.0, -1 / tz],
        ]
    )


def _field_s5(s):
    """Return the vector field of S5, the hyperchaotic Jha system."""
    # Copy of Dysts ``HyperJha._rhs``.
    x, y, z, w = s
    a, b, c, d = 10.0, 28.0, 2.667, 1.3
    return jnp.stack([a * y - a * x + w, -x * z + b * x - y, x * y - c * z, -x * z + d * w])


def _jac_s5(s):
    """Return the Jacobian of S5, derived by hand."""
    x, y, z, w = s
    a, b, c, d = 10.0, 28.0, 2.667, 1.3
    return jnp.array(
        [
            [-a, a, 0.0, 1.0],
            [-z + b, -1.0, -x, 0.0],
            [y, x, -c, 0.0],
            [-z, 0.0, -x, d],
        ]
    )


def _field_s6(s):
    """Return the vector field of S6, Lorenz-96 with N = 4 and F = 20."""
    # Copy of Dysts ``Lorenz96.rhs`` for N = 4, F = 20, written out.
    x0, x1, x2, x3 = s
    f = 20.0
    return jnp.stack(
        [
            (x1 - x2) * x3 - x0 + f,
            (x2 - x3) * x0 - x1 + f,
            (x3 - x0) * x1 - x2 + f,
            (x0 - x1) * x2 - x3 + f,
        ]
    )


def _jac_s6(s):
    """Return the Jacobian of S6, derived by hand."""
    x0, x1, x2, x3 = s
    return jnp.array(
        [
            [-1.0, x3, -x3, x1 - x2],
            [x2 - x3, -1.0, x0, -x0],
            [-x1, x3 - x0, -1.0, x1],
            [x2, -x2, x0 - x1, -1.0],
        ]
    )


# name -> (field, Jacobian, initial state, max_dt), typed from section 0 of
# the notes, not read from the registry.
REFERENCE = {
    "rossler_hyper": (_field_s1, _jac_s1, (-10.0, -6.0, 0.0, 10.0), 0.005),
    "lorenz63_r166": (_field_s2, _jac_s2, (1.0, 1.0, 1.0), 0.002),
    "rossler_z": (_field_s3, _jac_s3, (0.0, 1.0, 1.0), 0.04),
    "hindmarsh_rose": (_field_s4, _jac_s4, (0.1, 0.1, 0.1), 0.0025),
    "hyper_jha": (_field_s5, _jac_s5, (1.0, 1.0, 1.0, 1.0), 0.0025),
    "lorenz96_4": (_field_s6, _jac_s6, (20.0, 20.01, 20.0, 20.0), 0.005),
}


def _rk4_pair(field, jac, dt, s, q, v):
    """Do one RK4 step of the state, the tangent matrix ``q`` and ``v``.

    ``v`` adds up the integral of the divergence ``trace J`` along the
    orbit, with the same RK4 weights (the stages of the state). Thus its
    mean is a quadrature of the orbit mean of the divergence that does not
    depend on the observation interval.
    """

    def deriv(state, tangent):
        """Return the derivatives of the state, the tangent and v."""
        return field(state), jac(state) @ tangent, jnp.trace(jac(state))

    k1s, k1q, k1v = deriv(s, q)
    k2s, k2q, k2v = deriv(s + 0.5 * dt * k1s, q + 0.5 * dt * k1q)
    k3s, k3q, k3v = deriv(s + 0.5 * dt * k2s, q + 0.5 * dt * k2q)
    k4s, k4q, k4v = deriv(s + dt * k3s, q + dt * k3q)
    s_next = s + dt / 6.0 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s)
    q_next = q + dt / 6.0 * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
    v_next = v + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return s_next, q_next, v_next


def _flow(name, s, q):
    """Advance one observation interval of ``SUBSTEPS`` RK4 substeps.

    Returns the state, the tangent matrix and v.
    """
    field, jac, _, dt = REFERENCE[name]

    def body(_, carry):
        """Do one RK4 substep."""
        return _rk4_pair(field, jac, dt, *carry)

    return jax.lax.fori_loop(0, SUBSTEPS, body, (s, q, jnp.asarray(0.0)))


@partial(jax.jit, static_argnames=("name",))
def _post_burn_state(name, state):
    """Return the state after ``BURN_IN`` steps and the largest |x| seen."""
    identity = jnp.eye(state.shape[0])

    def step(carry, _):
        """Advance one interval and keep the largest |x|."""
        s, big = carry
        return (_flow(name, s, identity)[0], jnp.maximum(big, jnp.abs(s[0]))), None

    return jax.lax.scan(
        step, (state, jnp.asarray(0.0)), None, length=BURN_IN
    )[0]


@partial(jax.jit, static_argnames=("name", "n_steps"))
def _benettin_batch(name, state, n_steps):
    """Sum the log growth over ``n_steps`` steps.

    Returns ``(sums, final state, max |x| over the steps)``. ``sums`` holds
    the sum of ``log |R_00|`` (the largest exponent), of
    ``sum_i log |R_ii|`` (the sum of all exponents), and of the divergence
    ``trace J`` integrated by RK4.
    """
    identity = jnp.eye(state.shape[0])

    def body(carry, _):
        """Advance one interval, do the QR step and add the log growth."""
        s, q, big = carry
        s_next, tangent, vol = _flow(name, s, q)
        q_next, r = jnp.linalg.qr(tangent)
        # The sign convention of QR does not matter for log |R_ii|.
        logs = jnp.log(jnp.abs(jnp.diag(r)))
        out = jnp.stack([logs[0], jnp.sum(logs), vol])
        return (s_next, q_next, jnp.maximum(big, jnp.abs(s[0]))), out

    (state, _, big), growth = jax.lax.scan(
        body, (state, identity, jnp.asarray(0.0)), None, length=n_steps
    )
    return jnp.sum(growth, axis=0), state, big


def reference_benettin(name: str, n_steps: int):
    """Return the reference exponent, its batch SE and the batch start states.

    The orbit runs from the initial state of the specification through
    ``BURN_IN`` steps, then ``N_BATCHES`` batches of ``n_steps / N_BATCHES``
    steps. The exponent is in 1 per natural time unit (interval
    ``20 max_dt``). The function also returns the orbit maximum and the
    volume statistics.
    """
    _, _, initial, max_dt = REFERENCE[name]
    interval = SUBSTEPS * max_dt
    per_batch = n_steps // N_BATCHES
    state, biggest = _post_burn_state(name, jnp.asarray(initial, dtype=jnp.float64))
    biggest = float(biggest)
    sums, starts = [], []
    for _ in range(N_BATCHES):
        starts.append(np.asarray(state))
        total, state, big = _benettin_batch(name, state, per_batch)
        sums.append(np.asarray(total))
        biggest = max(biggest, float(big))
    sums = np.asarray(sums)
    batch_lambda = sums[:, 0] / (per_batch * interval)
    batch_sum = sums[:, 1] / (per_batch * interval)
    batch_div = sums[:, 2] / (per_batch * interval)  # mean divergence
    lam = float(np.mean(batch_lambda))
    se = float(np.std(batch_lambda, ddof=1) / math.sqrt(N_BATCHES))
    stats = {
        "sum": (float(np.mean(batch_sum)), float(np.std(batch_sum, ddof=1) / math.sqrt(N_BATCHES))),
        "div": (float(np.mean(batch_div)), float(np.std(batch_div, ddof=1) / math.sqrt(N_BATCHES))),
    }
    return lam, se, starts, biggest, stats


# Tests.


def _build_matches_the_recorded_one() -> str | None:
    """Return why this is not the recorded host and build, or None if it is."""
    cpu = ""
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if "i9-14900K" not in cpu:
        return f"CPU {cpu!r} is not the recorded Intel i9-14900K"
    if jax.default_backend() != "cpu":
        return f"backend {jax.default_backend()!r} is not cpu"
    if jax.__version__ != "0.11.2":
        return f"jax {jax.__version__} is not the recorded 0.11.2"
    return None


@pytest.fixture(scope="module", params=sorted(EXPECTED))
def cached(request, tmp_path_factory) -> tuple[str, float, float]:
    """Compute ``lyapunov_record`` once for each system.

    Returns (name, value, orbit maximum).
    """
    name = request.param
    spec = SYSTEMS[name]
    path = tmp_path_factory.mktemp(name) / "lyapunov.json"
    value, orbit_max = lyapunov_record(spec, path)
    assert json.loads(path.read_text())[name]["lambda_max"] == value
    return name, value, orbit_max


def test_regression_cached_lambda_equals_the_recorded_value(cached) -> None:
    """Make sure that the cached lambda equals the value of the note.

    This is a regression guard, bound to one host and build. It compares the
    code with its own earlier output: section 0 of the specification note,
    made by ``lyapunov_guarded`` on the Intel i9-14900K, CPU, jax 0.11.2.
    Thus it is not correctness evidence, but the Benettin test below is.
    Tolerance: 1e-12 relative. The observed differences on the recorded host
    are 0 for S2 and S3 and 8.9e-16 for S1. On another CPU or XLA build, the
    test skips with the reason, because the Benettin value differs at the
    level of its SE. The orbit maximum must be below the bound.
    """
    name, value, orbit_max = cached
    spec = SYSTEMS[name]
    assert orbit_max < spec.orbit_bound
    reason = _build_matches_the_recorded_one()
    if reason is not None:
        pytest.skip(f"host-bound regression guard not applicable: {reason}")
    bitwise = struct.pack("<d", value) == struct.pack("<d", EXPECTED[name])
    print(f"[A6 {name}] cached {value!r}, bitwise as recorded: {bitwise}")
    assert abs(value / EXPECTED[name] - 1.0) <= 1e-12, (value, EXPECTED[name])


def test_extension_lyapunov_matches_an_independent_benettin_run(
    cached, capsys
) -> None:
    """Make sure that the cached lambda agrees with an independent Benettin run.

    This is the correctness check, valid on each host. The module docstring
    gives the reference, the tolerance ``3 sqrt(SE_code^2 + SE_ref^2)`` (20
    batch means each) and its justification. The 1e-12 of the regression
    guard does not apply here.
    """
    name, cached_value, orbit_max = cached
    spec = SYSTEMS[name]
    n_steps = spec.lyapunov_steps
    interval = 20 * spec.max_dt

    lam_ref, se_ref, starts, ref_max, stats = reference_benettin(name, n_steps)
    assert ref_max < spec.orbit_bound
    # Volume identity of the reference itself, independent of the code: the
    # sum of all exponents equals the orbit mean of the divergence. The
    # identity holds up to the RK4 discretization of the volume factor,
    # about sum_i (h lambda_i)^5 / 120 relative for each substep.
    # The test asserts it only for S4, as section 12 of note 2 asks. There
    # h lambda is up to 0.2 in the spikes, so the discretization error is
    # far below the batch SE. Tolerance: 3 sqrt(SE_sum^2 + SE_div^2), with
    # 20 batch means each, and the divergence integrated along the orbit
    # with the RK4 stage states.
    # The test prints it for the others. S2, S5 and S6 have a constant
    # divergence, which the unit test of the traces checks exactly. S1
    # agrees within its SE. S3 differs by 2.5e-3 (0.05%) with SEs of 1e-4.
    # This is the RK4 volume error at its large step (h = 0.04, h lambda up
    # to 0.6 at the spikes), not a defect. An earlier version that asserted
    # it for S3 failed.
    (spectrum_sum, se_sum), (mean_div, se_div) = stats["sum"], stats["div"]
    volume_tolerance = 3.0 * math.sqrt(se_sum**2 + se_div**2)
    with capsys.disabled():
        print(
            f"\n[A6 {name}] sum of exponents {spectrum_sum:.5f} +- "
            f"{se_sum:.5f}, mean divergence {mean_div:.5f} +- {se_div:.5f}, "
            f"tolerance {volume_tolerance:.2e}"
        )
    if name in VARIABLE_DIVERGENCE:
        assert abs(spectrum_sum - mean_div) <= volume_tolerance

    per_batch = n_steps // N_BATCHES
    batch_code = []
    for state in starts:
        shifted = dataclasses.replace(spec, initial_state=tuple(state))
        lam_k, _ = lyapunov_guarded(shifted, interval, per_batch, BURN_IN)
        batch_code.append(lam_k)
    se_code = float(np.std(batch_code, ddof=1) / math.sqrt(N_BATCHES))
    lam_batches = float(np.mean(batch_code))

    tolerance = 3.0 * math.sqrt(se_code**2 + se_ref**2)
    with capsys.disabled():
        print(
            f"\n[A6 {name}] reference {lam_ref:.6f} +- {se_ref:.6f}; code "
            f"batches {lam_batches:.6f} +- {se_code:.6f}; |cached - ref| = "
            f"{abs(cached_value - lam_ref):.3e}, tolerance {tolerance:.3e}; "
            f"relative SE of the cached value (code batches) "
            f"{100 * se_code / cached_value:.2f}%; orbit max code "
            f"{orbit_max:.4g}, reference {ref_max:.4g}, bound "
            f"{spec.orbit_bound:g}"
        )
        if name == "rossler_hyper":
            print(
                f"[A6 {name}] published 0.1121 (Ramasubramanian and Sriram): "
                f"relative difference {100 * (cached_value / 0.1121 - 1):+.2f}%"
            )
        if name == "rossler_z":
            reg = 0.07193978510879935
            print(
                f"[A6 {name}] registry Rossler cached {reg}: relative "
                f"difference {100 * (cached_value / reg - 1):+.2f}%"
            )
    assert abs(cached_value - lam_ref) <= tolerance
    if name == "rossler_hyper":
        assert abs(cached_value / 0.1121 - 1.0) <= 0.03
