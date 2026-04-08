"""
Shaped Composite Pulses for IQM Pulla / IQM Pulse
===================================================

Implements shaped composite pulses: a smooth amplitude envelope is divided
into N thin segments, each with a different constant phase φ_k.

    s(t) = A(t) · exp(i φ_k)    for t ∈ segment k

The I/Q decomposition per sample is:
    I(t) = A(t) · cos(φ_k)
    Q(t) = A(t) · sin(φ_k)

This module provides:
  - ShapedCompositePulse: dataclass holding envelope + phases
  - build_iq_waveform(): converts (envelope, phases) → (I_samples, Q_samples)
  - inject_shaped_composite_pulse(): replaces a gate in a compiled schedule
  - run_shaped_composite_circuit(): full end-to-end convenience function

Requirements:
    pip install iqm-pulla[notebook,qiskit]
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Sequence, Callable, Optional

# ---------------------------------------------------------------------------
# 1.  Data structure for shaped composite pulses
# ---------------------------------------------------------------------------

@dataclass
class ShapedCompositePulse:
    """A shaped composite pulse: smooth envelope + piecewise-constant phases.

    Parameters
    ----------
    n_segments : int
        Number of phase segments the pulse is divided into.
    phases : np.ndarray
        Array of shape (n_segments,) with the constant phase (radians)
        for each segment.
    total_duration_samples : int
        Total pulse length in AWG samples. Must satisfy the hardware
        granularity (multiple of 8 for IQM, minimum 8).
    envelope_fn : callable
        Function (t_normalised: np.ndarray) → np.ndarray returning the
        amplitude envelope.  t_normalised runs from 0 to 1.
        Default: Gaussian truncated at ±2σ.
    amplitude : float
        Overall amplitude scale factor (dimensionless, typically < 1).
    """

    n_segments: int
    phases: np.ndarray
    total_duration_samples: int
    amplitude: float = 0.05
    envelope_fn: Callable[[np.ndarray], np.ndarray] = None

    def __post_init__(self):
        if self.envelope_fn is None:
            self.envelope_fn = _default_gaussian_envelope
        self.phases = np.asarray(self.phases, dtype=np.float64)
        assert self.phases.shape == (self.n_segments,), (
            f"phases must have shape ({self.n_segments},), "
            f"got {self.phases.shape}"
        )
        # Check IQM granularity: multiples of 8, minimum 8
        assert self.total_duration_samples >= 8, (
            "Minimum pulse duration is 8 samples (4 ns at 2 GS/s)."
        )
        assert self.total_duration_samples % 8 == 0, (
            "Pulse duration must be a multiple of 8 samples for IQM hardware."
        )


def _default_gaussian_envelope(t_norm: np.ndarray, subtract_bg=False) -> np.ndarray:
    """Gaussian envelope truncated at ±2σ, centred at 0.5, σ = 0.25."""
    sigma = 0.25
    centre = 0.5
    raw = np.exp(-0.5 * ((t_norm - centre) / sigma) ** 2)
    if subtract_bg:
        # Subtract the edge values so the pulse starts and ends at 0
        edge = np.exp(-0.5 * ((0.0 - centre) / sigma) ** 2)
        return (raw - edge) / (1.0 - edge)
    return raw


def cosine_envelope(t_norm: np.ndarray) -> np.ndarray:
    """Cosine (Hann-like) envelope: sin²(π t)."""
    return np.sin(np.pi * t_norm) ** 2


def flat_top_gaussian_envelope(
    t_norm: np.ndarray, rise_fraction: float = 0.2
) -> np.ndarray:
    """Flat-top Gaussian: Gaussian rise/fall with constant middle."""
    env = np.ones_like(t_norm)
    sigma = rise_fraction / 4.0

    rise_mask = t_norm < rise_fraction
    fall_mask = t_norm > (1.0 - rise_fraction)

    env[rise_mask] = np.exp(
        -0.5 * ((t_norm[rise_mask] - rise_fraction) / sigma) ** 2
    )
    env[fall_mask] = np.exp(
        -0.5 * ((t_norm[fall_mask] - (1.0 - rise_fraction)) / sigma) ** 2
    )
    return env


# ---------------------------------------------------------------------------
# 2.  Build I/Q waveform arrays
# ---------------------------------------------------------------------------

def build_iq_waveform(
    pulse: ShapedCompositePulse,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a ShapedCompositePulse into I and Q sample arrays.

    Returns
    -------
    wave_i, wave_q : np.ndarray
        Real-valued arrays of length `total_duration_samples`.
        These are the baseband I/Q waveforms (before up-conversion).
        Already scaled by `pulse.amplitude`.
    """
    N = pulse.total_duration_samples
    n_seg = pulse.n_segments

    # Time axis normalised to [0, 1)
    t_norm = (np.arange(N) + 0.5) / N  # sample centres

    # Compute smooth envelope
    envelope = pulse.envelope_fn(t_norm) * pulse.amplitude

    # Assign each sample to a segment
    segment_indices = np.minimum(
        (np.arange(N) * n_seg) // N, n_seg - 1
    ).astype(int)

    # Build I/Q by applying the per-segment phase
    phi = pulse.phases[segment_indices]
    wave_i = envelope * np.cos(phi)
    wave_q = envelope * np.sin(phi)

    return wave_i, wave_q


# ---------------------------------------------------------------------------
# 3.  Visualise (standalone, no IQM connection needed)
# ---------------------------------------------------------------------------

def plot_shaped_composite_pulse(pulse: ShapedCompositePulse, ax=None):
    """Plot I, Q, amplitude envelope, and phase profile.

    Returns the matplotlib figure (creates one if `ax` is None).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection
    import matplotlib.colors as mcolors

    wave_i, wave_q = build_iq_waveform(pulse)
    N = pulse.total_duration_samples
    t_ns = np.arange(N) / 2.0  # 2 GS/s → 0.5 ns per sample

    if ax is None:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    else:
        fig = ax[0].get_figure()
        axes = ax

    # --- Top: I/Q waveforms ---
    axes[0].plot(t_ns, wave_i, label="I", linewidth=1.2)
    axes[0].plot(t_ns, wave_q, label="Q", linewidth=1.2)
    amplitude = np.sqrt(wave_i**2 + wave_q**2)
    axes[0].plot(
        t_ns, amplitude, "--", color="gray", alpha=0.6, label="|A(t)|"
    )
    axes[0].set_ylabel("Amplitude (a.u.)")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Shaped Composite Pulse – I/Q waveforms")

    # Shade segments
    seg_len = N / pulse.n_segments
    cmap = plt.cm.twilight
    for k in range(pulse.n_segments):
        t_start = k * seg_len / 2.0
        t_end = (k + 1) * seg_len / 2.0
        colour = cmap(pulse.phases[k] / (2 * np.pi) % 1.0)
        axes[0].axvspan(t_start, t_end, alpha=0.10, color=colour)

    # --- Bottom: phase profile ---
    segment_indices = np.minimum(
        (np.arange(N) * pulse.n_segments) // N, pulse.n_segments - 1
    ).astype(int)
    phase_profile = pulse.phases[segment_indices]
    axes[1].step(t_ns, np.degrees(phase_profile), where="mid", color="C2")
    axes[1].set_ylabel("Phase (deg)")
    axes[1].set_xlabel("Time (ns)")
    axes[1].set_title("Piecewise-constant phase profile")

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4.  IQM Pulla integration
# ---------------------------------------------------------------------------

def create_iqpulse_from_shaped_composite(
    pulse: ShapedCompositePulse,
):
    """Create an IQM Pulse IQPulse instruction from a ShapedCompositePulse.

    Returns an IQPulse instruction ready to be inserted into a Schedule.

    NOTE: This uses the `Samples` waveform class to pass arbitrary
    waveform data.  The `scale_i` and `scale_q` are set to 1.0 because
    the amplitude is already baked into the waveform arrays.
    """
    from iqm.pulse.playlist.instructions import IQPulse
    from iqm.pulse.playlist.waveforms import Samples

    wave_i, wave_q = build_iq_waveform(pulse)

    iq_pulse = IQPulse(
        wave_i=Samples(n_samples=pulse.total_duration_samples, samples=wave_i),
        wave_q=Samples(n_samples=pulse.total_duration_samples, samples=wave_q),
        scale_i=1.0,
        scale_q=1.0,
    )
    return iq_pulse


def replace_prx_with_shaped_composite(
    compiler,
    circuits: list,
    target_qubit: str,
    pulse: ShapedCompositePulse,
    gate_index: int = 0,
    shots: int = 1024,
):
    """Compile circuits and replace a specific PRX gate's drive pulse
    with a shaped composite pulse.

    This works by:
    1. Running the standard compilation to get a Schedule.
    2. Locating the IQPulse instruction on the target qubit's drive channel.
    3. Replacing it in-place with our shaped composite IQPulse.
    4. Rebuilding the playlist.

    Parameters
    ----------
    compiler : iqm.cpc.compiler.compiler.Compiler
        A Pulla compiler instance (from `p.get_standard_compiler()`).
    circuits : list
        List of circuits in IQM Pulse format (from `qiskit_to_pulla` etc.).
    target_qubit : str
        Physical qubit label, e.g. "QB1" or "0" depending on naming.
    pulse : ShapedCompositePulse
        The shaped composite pulse to insert.
    gate_index : int
        Which PRX gate (0-indexed) on that qubit to replace.
    shots : int
        Number of measurement repetitions.

    Returns
    -------
    playlist, settings, context
        Ready to submit via `p.submit_playlist(playlist, settings, context=context)`.
    """
    from iqm.pulla.utils import (
        locate_instructions,
        replace_instruction_in_place,
    )

    # Full compilation
    playlist, context = compiler.compile(circuits)

    # Locate all IQPulse instructions on the target qubit's drive channel
    drive_channel = f"{target_qubit}__drive.awg"
    locations = locate_instructions(
        playlist, channel=drive_channel, instruction_type="IQPulse"
    )

    if gate_index >= len(locations):
        raise IndexError(
            f"Requested gate_index={gate_index} but only found "
            f"{len(locations)} IQPulse instructions on {drive_channel}."
        )

    # Build the replacement IQPulse
    new_iqpulse = create_iqpulse_from_shaped_composite(pulse)

    # Replace in-place
    location = locations[gate_index]
    replace_instruction_in_place(playlist, location, new_iqpulse)

    # Build settings
    settings, context = compiler.build_settings(context, shots=shots)

    return playlist, settings, context


# ---------------------------------------------------------------------------
# 5.  Full end-to-end example (run this as a script or notebook)
# ---------------------------------------------------------------------------

def example_usage():
    """Demonstrates how to use shaped composite pulses on IQM hardware.

    This example:
    1. Connects to IQM Resonance.
    2. Creates a simple 1-qubit circuit (X gate).
    3. Compiles it with Pulla.
    4. Replaces the PRX drive pulse with a 5-segment shaped composite pulse.
    5. Submits and retrieves results.
    """
    import os
    from qiskit import QuantumCircuit
    from qiskit.compiler import transpile
    from iqm.qiskit_iqm import IQMProvider
    from iqm.pulla.pulla import Pulla
    from iqm.pulla.utils_qiskit import qiskit_to_pulla

    # ---- Connection ----
    server_url = os.environ["PULLA_IQM_SERVER_URL"]
    os.environ["IQM_TOKEN"] = os.environ.get("IQM_TOKEN", "N8fYiNiHGtsHHMkC9yhO6CJIEQwgr4Q2D6HWRkQBB/YBnW27aJp+QrVcByUn4t+b")

    p = Pulla(server_url)
    provider = IQMProvider(server_url)
    backend = provider.get_backend()

    # ---- Circuit: single X gate ----
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.measure_all()
    qc_transpiled = transpile(qc, backend=backend, optimization_level=3)

    # ---- Convert to Pulla ----
    circuits, compiler = qiskit_to_pulla(p, backend, qc_transpiled)

    # ---- Define a shaped composite pulse ----
    # 5-segment shaped composite pulse, 40 samples = 20 ns at 2 GS/s
    # These phases would come from your gradient-descent optimiser;
    # here we use placeholder values.
    phases_rad = np.array([0.0, 0.63, 1.57, 2.51, 3.14])

    scp = ShapedCompositePulse(
        n_segments=5,
        phases=phases_rad,
        total_duration_samples=40,  # 20 ns
        amplitude=0.045,  # typical PRX amplitude — check your calibration!
        envelope_fn=_default_gaussian_envelope,
    )

    # ---- Inspect the pulse ----
    print("=== Shaped Composite Pulse ===")
    print(f"  Segments:  {scp.n_segments}")
    print(f"  Phases:    {np.degrees(scp.phases).round(1)} deg")
    print(f"  Duration:  {scp.total_duration_samples} samples "
          f"= {scp.total_duration_samples / 2.0} ns")
    print(f"  Amplitude: {scp.amplitude}")

    wave_i, wave_q = build_iq_waveform(scp)
    print(f"  I range:   [{wave_i.min():.4f}, {wave_i.max():.4f}]")
    print(f"  Q range:   [{wave_q.min():.4f}, {wave_q.max():.4f}]")

    # ---- Get the physical qubit label ----
    layout = qc_transpiled.layout
    if layout is not None:
        physical_qubits = backend.physical_qubits
        # The first mapped qubit
        target_qubit = f"QB{physical_qubits[0] + 1}"
    else:
        target_qubit = "QB1"

    print(f"  Target:    {target_qubit}")

    # ---- Replace the PRX and submit ----
    playlist, settings, context = replace_prx_with_shaped_composite(
        compiler=compiler,
        circuits=circuits,
        target_qubit=target_qubit,
        pulse=scp,
        gate_index=0,
        shots=1024,
    )

    job = p.submit_playlist(playlist, settings, context=context)
    job.wait_for_completion()
    results = job.get_results()

    print("\n=== Measurement Results ===")
    print(results)

    return results


# ---------------------------------------------------------------------------
# 6.  Convenience: batch of shaped composite pulses (for parameter sweeps)
# ---------------------------------------------------------------------------

def sweep_phases(
    p,  # Pulla instance
    compiler,
    circuits: list,
    target_qubit: str,
    phase_sets: Sequence[np.ndarray],
    total_duration_samples: int = 40,
    amplitude: float = 0.045,
    envelope_fn: Callable = None,
    shots: int = 1024,
):
    """Submit a batch of circuits, each with a different set of
    composite-pulse phases.

    Parameters
    ----------
    phase_sets : sequence of np.ndarray
        Each element is a 1D array of phases (radians), one per segment.
        All must have the same length (= n_segments).
    (other params as in replace_prx_with_shaped_composite)

    Returns
    -------
    list of job results, one per phase set.
    """
    results = []
    for i, phases in enumerate(phase_sets):
        n_seg = len(phases)
        scp = ShapedCompositePulse(
            n_segments=n_seg,
            phases=phases,
            total_duration_samples=total_duration_samples,
            amplitude=amplitude,
            envelope_fn=envelope_fn,
        )

        playlist, settings, context = replace_prx_with_shaped_composite(
            compiler=compiler,
            circuits=circuits,
            target_qubit=target_qubit,
            pulse=scp,
            gate_index=0,
            shots=shots,
        )

        job = p.submit_playlist(playlist, settings, context=context)
        job.wait_for_completion()
        result = job.get_results()
        results.append(result)

        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{len(phase_sets)} phase sets.")

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # When not connected to hardware, just demonstrate the waveform build
    print("=== Shaped Composite Pulse Demo (offline) ===\n")

    phases = np.array([0.0, np.pi / 5, 2 * np.pi / 5, 3 * np.pi / 5, np.pi])
    scp = ShapedCompositePulse(
        n_segments=5,
        phases=phases,
        total_duration_samples=40,
        amplitude=0.045,
    )

    wave_i, wave_q = build_iq_waveform(scp)
    print(f"Segments:  {scp.n_segments}")
    print(f"Phases:    {np.degrees(scp.phases).round(1)} deg")
    print(f"Duration:  {scp.total_duration_samples} samples = "
          f"{scp.total_duration_samples / 2.0} ns")
    print(f"I samples: {wave_i[:8].round(5)} ...")
    print(f"Q samples: {wave_q[:8].round(5)} ...")

    try:
        fig = plot_shaped_composite_pulse(scp)
        fig.savefig("shaped_composite_pulse.png", dpi=150, bbox_inches="tight")
        print("\nPlot saved to shaped_composite_pulse.png")
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    print("\nTo run on IQM hardware, call example_usage() with "
          "PULLA_IQM_SERVER_URL and IQM_TOKEN set.")
