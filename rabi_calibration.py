"""
Rabi Oscillation Calibration for IQM Pulla
============================================

Sweeps the drive amplitude at the qubit resonant frequency to observe
Rabi oscillations and extract the π-pulse amplitude.

The experiment:
  1. Apply a PRX gate with angle θ (swept from 0 to 2π+) and phase 0.
  2. Measure.
  3. Fit P(|1⟩) vs θ to find the angle that gives P=1 → π pulse.

Since PRX on IQM scales the calibrated π-pulse amplitude linearly
with angle_t = angle / (2π), we can either:

  (A) Sweep angle_t through the standard PRX interface (high-level).
      This tells you whether the *existing* calibration is correct.

  (B) Sweep the raw IQPulse scale_i directly (low-level).
      This is a true Rabi experiment that finds the π amplitude
      independent of any existing calibration.

This script implements BOTH approaches.  Use (A) first to check the
system, then (B) for a ground-truth amplitude calibration.

Requirements:
    pip install iqm-pulla[notebook,qiskit]
    # Set environment variables:
    #   PULLA_IQM_SERVER_URL  (e.g. https://cocos.resonance.meetiqm.com/garnet)
    #   IQM_TOKEN
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

# ======================================================================
#  APPROACH A:  High-level Rabi via PRX angle sweep
# ======================================================================

def rabi_angle_sweep(
    p,          # Pulla instance
    compiler,   # from p.get_standard_compiler()
    qubit: str = "QB1",
    n_points: int = 51,
    max_angle_turns: float = 1.1,   # in turns (1 turn = 2π)
    shots: int = 1024,
):
    """Sweep PRX rotation angle from 0 to max_angle_turns × 2π.

    This uses the standard calibrated PRX gate.  If the calibration is
    correct, you should see P(|1⟩) reach 1.0 at angle_t = 0.5 (= π).

    Parameters
    ----------
    p : Pulla
        Connected Pulla instance.
    compiler : Compiler
        Standard compiler from p.get_standard_compiler().
    qubit : str
        Physical qubit name, e.g. "QB1".
    n_points : int
        Number of amplitude points in the sweep.
    max_angle_turns : float
        Maximum rotation angle in turns (1 turn = 2π = full rotation).
    shots : int
        Measurement repetitions per point.

    Returns
    -------
    angle_axis : np.ndarray
        Rotation angles in radians.
    probabilities : np.ndarray
        Excited-state probability at each angle.
    """
    from iqm.pulse import Circuit
    from iqm.pulse import CircuitOperation as Op

    # angle_t is in "turns": 0.5 turns = π, 1.0 turns = 2π
    angle_t_axis = np.linspace(0.0, max_angle_turns, n_points)

    circuits = []
    for angle_t in angle_t_axis:
        instructions = [
            Op("prx", (qubit,), args={"angle_t": angle_t, "phase_t": 0.0}),
            Op("measure", (qubit,), args={"key": "M"}),
        ]
        circuits.append(Circuit("rabi_angle", tuple(instructions)))

    # Compile & submit
    playlist, context = compiler.compile(circuits)
    settings, context = compiler.build_settings(context, shots=shots)
    settings.options.averaging_bins = 1  # server-side averaging

    job = p.submit_playlist(playlist, settings, context=context)
    job.wait_for_completion()

    # Extract P(|1⟩)
    probabilities = np.array([
        circuit_result["M"][0][0]
        for circuit_result in job.result()
    ])

    angle_axis = angle_t_axis * 2 * np.pi  # convert to radians
    return angle_axis, probabilities


# ======================================================================
#  APPROACH B:  Low-level Rabi via raw IQPulse amplitude sweep
# ======================================================================

def rabi_amplitude_sweep(
    p,          # Pulla instance
    compiler,   # from p.get_standard_compiler()
    qubit: str = "QB1",
    n_points: int = 51,
    max_amplitude: float = 0.1,
    pulse_duration_samples: int = 40,  # 20 ns at 2 GS/s
    envelope: str = "gaussian",        # "gaussian", "cosine", or "square"
    shots: int = 1024,
):
    """True Rabi experiment: sweep the raw drive amplitude.

    Constructs IQPulse instructions directly with a fixed envelope shape
    and varying scale, bypassing the calibrated PRX gate entirely.

    The qubit drive frequency is taken from the current calibration set
    (assumed to be on resonance — run a frequency sweep first if unsure).

    Parameters
    ----------
    p : Pulla
        Connected Pulla instance.
    compiler : Compiler
        Standard compiler from p.get_standard_compiler().
    qubit : str
        Physical qubit name, e.g. "QB1".
    n_points : int
        Number of amplitude points in the sweep.
    max_amplitude : float
        Maximum drive amplitude (dimensionless DAC scale, typically < 0.2).
    pulse_duration_samples : int
        Pulse length in samples (must be multiple of 8, min 8).
        At 2 GS/s: 40 samples = 20 ns, 80 samples = 40 ns.
    envelope : str
        Envelope shape: "gaussian", "cosine", or "square".
    shots : int
        Measurement repetitions per point.

    Returns
    -------
    amplitude_axis : np.ndarray
        Drive amplitudes swept.
    probabilities : np.ndarray
        Excited-state probability at each amplitude.
    calset_info : dict
        Dict with the calibration values used (drive frequency, etc.)
        for your records.
    """
    from iqm.pulse import Circuit
    from iqm.pulse import CircuitOperation as Op
    from iqm.pulse.playlist.instructions import IQPulse
    from iqm.pulse.playlist.waveforms import Samples

    assert pulse_duration_samples >= 8 and pulse_duration_samples % 8 == 0, \
        "Pulse duration must be ≥ 8 and a multiple of 8 samples."

    # --- Read current calibration info for reference ---
    calset = compiler.get_calibration_set_values()
    drive_freq_key = f"controllers.{qubit}.drive.frequency"
    awg_freq_key = f"controllers.{qubit}.drive.awg.center_frequency"

    calset_info = {}
    for key in [drive_freq_key, awg_freq_key]:
        if key in calset:
            calset_info[key] = calset[key]

    # Also grab the existing calibrated PRX amplitude for reference
    for key, val in calset.items():
        if "prx" in key and qubit in key and "amplitude" in key:
            calset_info[key] = val

    # --- Build the normalised envelope (peak = 1.0) ---
    N = pulse_duration_samples
    t_norm = (np.arange(N) + 0.5) / N

    if envelope == "gaussian":
        sigma = 0.25
        raw = np.exp(-0.5 * ((t_norm - 0.5) / sigma) ** 2)
        edge = np.exp(-0.5 * (0.5 / sigma) ** 2)
        env = (raw - edge) / (1.0 - edge)
    elif envelope == "cosine":
        env = np.sin(np.pi * t_norm) ** 2
    elif envelope == "square":
        env = np.ones(N)
    else:
        raise ValueError(f"Unknown envelope: {envelope!r}")

    # --- Build circuits: PRX(π) + measure, one per amplitude point ---
    # We use a dummy PRX(π) as a template, then replace the IQPulse.
    amplitude_axis = np.linspace(0.0, max_amplitude, n_points)

    # First, compile a single template circuit to learn the structure
    template_circuit = Circuit("rabi_template", (
        Op("prx", (qubit,), args={"angle_t": 0.5, "phase_t": 0.0}),
        Op("measure", (qubit,), args={"key": "M"}),
    ))

    # We need one circuit per amplitude point
    # Strategy: compile the same circuit n_points times, then patch
    # each copy's IQPulse amplitude.
    circuits = [template_circuit] * n_points

    playlist, context = compiler.compile(circuits)
    settings, context = compiler.build_settings(context, shots=shots)
    settings.options.averaging_bins = 1

    # --- Patch each segment's drive IQPulse ---
    # The Playlist has segments (one per circuit). Each segment has
    # instruction index lists per channel. We find IQPulse instructions
    # on the drive channel and replace the first one (the PRX drive pulse).
    drive_channel = f"{qubit}__drive.awg"

    for seg_idx, amp in enumerate(amplitude_axis):
        segment = playlist.segments[seg_idx]
        instr_indices = segment.instructions.get(drive_channel, [])

        # Find the first IQPulse instruction in this segment
        replaced = False
        for i, instr_idx in enumerate(instr_indices):
            instr = playlist.instructions[drive_channel][instr_idx]
            # Check if this is an IQPulse (the drive pulse, not a Wait etc.)
            if hasattr(instr, 'operation') and type(instr.operation).__name__ == 'IQPulse':
                # Build replacement with the swept amplitude
                wave_i = env * amp
                wave_q = np.zeros(N)

                new_iqpulse_op = IQPulse(
                    wave_i=Samples(n_samples=N, samples=wave_i),
                    wave_q=Samples(n_samples=N, samples=wave_q),
                    scale_i=1.0,
                    scale_q=1.0,
                )

                # Create a new instruction with the same duration but new operation
                from copy import deepcopy
                new_instr = deepcopy(instr)
                new_instr.operation = new_iqpulse_op
                new_instr.duration_samples = N

                # Add the new instruction to the unique instruction list
                # and update the segment's reference
                new_idx = len(playlist.instructions[drive_channel])
                playlist.instructions[drive_channel].append(new_instr)
                instr_indices[i] = new_idx

                replaced = True
                break

        if not replaced:
            # Fallback: try locate_instructions if the above fails
            try:
                from iqm.pulla.utils import (
                    locate_instructions,
                    replace_instruction_in_place,
                )
                locations = locate_instructions(
                    playlist, channel=drive_channel,
                    instruction_type="IQPulse",
                )
                # Filter for this segment
                seg_locs = [l for l in locations if l.segment == seg_idx]
                if seg_locs:
                    wave_i = env * amp
                    wave_q = np.zeros(N)
                    new_op = IQPulse(
                        wave_i=Samples(n_samples=N, samples=wave_i),
                        wave_q=Samples(n_samples=N, samples=wave_q),
                        scale_i=1.0, scale_q=1.0,
                    )
                    replace_instruction_in_place(
                        playlist, seg_locs[0], new_op
                    )
                    replaced = True
            except Exception:
                pass

        if not replaced:
            raise RuntimeError(
                f"Could not find/replace IQPulse on {drive_channel} "
                f"in segment {seg_idx}."
            )

    # --- Submit ---
    job = p.submit_playlist(playlist, settings, context=context)
    job.wait_for_completion()

    # --- Extract P(|1⟩) ---
    probabilities = np.array([
        circuit_result["M"][0][0]
        for circuit_result in job.result()
    ])

    return amplitude_axis, probabilities, calset_info


# ======================================================================
#  Fitting & Analysis
# ======================================================================

@dataclass
class RabiResult:
    """Container for Rabi oscillation fit results."""
    pi_amplitude: float         # amplitude for π rotation
    pi_half_amplitude: float    # amplitude for π/2 rotation
    rabi_frequency: float       # oscillation frequency (per unit amplitude)
    offset: float               # baseline offset
    contrast: float             # oscillation contrast (visibility)
    fit_params: tuple           # (A, f, phi, c) raw fit parameters
    x_data: np.ndarray
    y_data: np.ndarray
    y_fit: np.ndarray


def fit_rabi(
    x: np.ndarray,
    y: np.ndarray,
    x_is_angle: bool = False,
) -> RabiResult:
    """Fit Rabi oscillation data.

    Parameters
    ----------
    x : np.ndarray
        Either rotation angles (radians) or drive amplitudes.
    y : np.ndarray
        Excited-state probabilities.
    x_is_angle : bool
        True if x is in radians (approach A), False if x is raw amplitude
        (approach B).

    Returns
    -------
    RabiResult with π-pulse amplitude/angle and fit quality metrics.
    """
    from scipy.optimize import curve_fit

    def rabi_model(x, A, f, phi, c):
        """P(|1⟩) = A * sin²(π f x + phi) + c"""
        return A * np.sin(np.pi * f * x + phi) ** 2 + c

    # Initial guesses
    y_range = y.max() - y.min()
    x_range = x.max() - x.min()

    if x_is_angle:
        f0 = 1.0 / (2 * np.pi)  # expect one full oscillation per 2π
    else:
        # Estimate: find first maximum
        peak_idx = np.argmax(y[len(y) // 4:]) + len(y) // 4  # skip initial
        if peak_idx > 0:
            f0 = 0.5 / x[peak_idx]  # half-period at first peak
        else:
            f0 = 1.0 / x_range

    p0 = [y_range, f0, 0.0, y.min()]

    try:
        popt, pcov = curve_fit(
            rabi_model, x, y, p0=p0,
            bounds=(
                [0.0, 0.0, -np.pi, -0.5],
                [1.5, 10 * f0, np.pi, 1.0]
            ),
            maxfev=10000,
        )
    except RuntimeError:
        # Fallback: just use initial guess
        popt = p0
        print("WARNING: Rabi fit did not converge. Using initial guess.")

    A, f, phi, c = popt
    y_fit = rabi_model(x, *popt)

    # π pulse: sin²(π f x_π) = 1  →  π f x_π = π/2  →  x_π = 1/(2f)
    # (taking phi ≈ 0 for a well-centred pulse)
    pi_val = 1.0 / (2.0 * f) if f > 0 else np.nan
    pi_half_val = pi_val / 2.0

    return RabiResult(
        pi_amplitude=pi_val,
        pi_half_amplitude=pi_half_val,
        rabi_frequency=f,
        offset=c,
        contrast=A,
        fit_params=popt,
        x_data=x,
        y_data=y,
        y_fit=y_fit,
    )


def plot_rabi(result: RabiResult, x_label: str = "Drive amplitude", title: str = "Rabi Oscillation"):
    """Plot Rabi oscillation data with fit and annotated π-pulse."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(result.x_data, result.y_data, "o", markersize=5,
            color="#2563eb", alpha=0.7, label="Data")
    ax.plot(result.x_data, result.y_fit, "-", linewidth=2,
            color="#dc2626", label="Fit")

    # Mark π-pulse
    if np.isfinite(result.pi_amplitude):
        ax.axvline(result.pi_amplitude, linestyle="--", color="#16a34a",
                   alpha=0.8, linewidth=1.5, label=f"π = {result.pi_amplitude:.5f}")
        ax.axvline(result.pi_half_amplitude, linestyle=":", color="#9333ea",
                   alpha=0.8, linewidth=1.5, label=f"π/2 = {result.pi_half_amplitude:.5f}")

    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel("P(|1⟩)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right")
    ax.set_ylim(-0.05, 1.15)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ======================================================================
#  Full calibration workflow
# ======================================================================

def calibrate_pi_pulse(
    p,
    compiler,
    qubit: str = "QB1",
    approach: str = "both",    # "angle", "amplitude", or "both"
    n_points: int = 51,
    max_amplitude: float = 0.1,
    pulse_duration_samples: int = 40,
    envelope: str = "gaussian",
    shots: int = 1024,
    plot: bool = True,
):
    """Full Rabi calibration workflow.

    Parameters
    ----------
    approach : str
        "angle"     – sweep PRX angle (check existing calibration).
        "amplitude" – sweep raw IQPulse amplitude (ground-truth calibration).
        "both"      – run both sequentially.

    Returns
    -------
    dict with keys "angle" and/or "amplitude", each containing a RabiResult.
    """
    results = {}

    if approach in ("angle", "both"):
        print(f"=== Rabi Angle Sweep on {qubit} ===")
        angles, probs = rabi_angle_sweep(
            p, compiler, qubit=qubit,
            n_points=n_points, shots=shots,
        )
        result_a = fit_rabi(angles, probs, x_is_angle=True)
        results["angle"] = result_a
        print(f"  π angle = {result_a.pi_amplitude:.4f} rad "
              f"(expected: {np.pi:.4f})")
        print(f"  Contrast = {result_a.contrast:.3f}, "
              f"offset = {result_a.offset:.3f}")

        if plot:
            fig = plot_rabi(result_a, x_label="Rotation angle (rad)",
                           title=f"Rabi Angle Sweep — {qubit}")
            fig.savefig(f"rabi_angle_{qubit}.png", dpi=150, bbox_inches="tight")
            print(f"  Plot saved: rabi_angle_{qubit}.png")

    if approach in ("amplitude", "both"):
        print(f"\n=== Rabi Amplitude Sweep on {qubit} ===")
        amps, probs, calinfo = rabi_amplitude_sweep(
            p, compiler, qubit=qubit,
            n_points=n_points,
            max_amplitude=max_amplitude,
            pulse_duration_samples=pulse_duration_samples,
            envelope=envelope,
            shots=shots,
        )
        result_b = fit_rabi(amps, probs, x_is_angle=False)
        results["amplitude"] = result_b
        print(f"  π amplitude = {result_b.pi_amplitude:.6f}")
        print(f"  π/2 amplitude = {result_b.pi_half_amplitude:.6f}")
        print(f"  Rabi freq = {result_b.rabi_frequency:.2f} per unit amp")
        print(f"  Contrast = {result_b.contrast:.3f}, "
              f"offset = {result_b.offset:.3f}")
        print(f"  Calibration info: {calinfo}")

        if plot:
            fig = plot_rabi(result_b, x_label="Drive amplitude (DAC scale)",
                           title=f"Rabi Amplitude Sweep — {qubit} "
                                 f"({pulse_duration_samples / 2:.0f} ns {envelope})")
            fig.savefig(f"rabi_amplitude_{qubit}.png", dpi=150, bbox_inches="tight")
            print(f"  Plot saved: rabi_amplitude_{qubit}.png")

    return results


# ======================================================================
#  Convenience: update calibration with new π amplitude
# ======================================================================

def update_pi_amplitude(
    compiler,
    qubit: str,
    new_pi_amplitude: float,
    implementation: str = "drag_crf",
):
    """Update the calibration set with a new π-pulse amplitude.

    After running a Rabi amplitude sweep, use this to write back
    the measured π amplitude so that subsequent PRX gates use it.

    Parameters
    ----------
    compiler : Compiler
        The Pulla compiler instance.
    qubit : str
        Physical qubit name, e.g. "QB1".
    new_pi_amplitude : float
        The π-pulse amplitude from fit_rabi().
    implementation : str
        PRX implementation to update (e.g. "drag_crf", "drag_gaussian").
    """
    calset = compiler.get_calibration_set_values()

    amp_key = f"gates.prx.{implementation}.{qubit}.amplitude_i"

    if amp_key in calset:
        old_val = calset[amp_key]
        calset[amp_key] = new_pi_amplitude
        compiler.set_calibration_set_values(calset)
        print(f"Updated {amp_key}:")
        print(f"  old = {old_val}")
        print(f"  new = {new_pi_amplitude}")
    else:
        # Try to find the correct key
        candidates = [k for k in calset if "prx" in k and qubit in k and "amplitude" in k]
        print(f"Key {amp_key!r} not found in calibration set.")
        print(f"Candidate keys for {qubit} PRX amplitude:")
        for c in candidates:
            print(f"  {c} = {calset[c]}")
        print("Please use the correct key manually.")


# ======================================================================
#  Offline demo / self-test
# ======================================================================

def _offline_demo():
    """Demonstrate fitting with synthetic Rabi data (no hardware needed)."""
    print("=== Rabi Calibration — Offline Demo ===\n")

    # Synthetic Rabi oscillation
    np.random.seed(42)
    true_pi_amp = 0.0432
    amps = np.linspace(0, 0.1, 61)
    true_prob = 0.48 * np.sin(np.pi * amps / (2 * true_pi_amp)) ** 2 + 0.02
    noise = np.random.normal(0, 0.02, len(amps))
    measured = np.clip(true_prob + noise, 0, 1)

    result = fit_rabi(amps, measured, x_is_angle=False)

    print(f"True π amplitude:    {true_pi_amp:.5f}")
    print(f"Fitted π amplitude:  {result.pi_amplitude:.5f}")
    print(f"Error:               {abs(result.pi_amplitude - true_pi_amp):.6f}")
    print(f"Contrast:            {result.contrast:.3f}")
    print(f"Offset:              {result.offset:.3f}")

    try:
        fig = plot_rabi(
            result,
            x_label="Drive amplitude (DAC scale)",
            title="Rabi Oscillation — Synthetic Data",
        )
        fig.savefig("rabi_demo.png", dpi=150, bbox_inches="tight")
        print("\nPlot saved: rabi_demo.png")
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # Also demo angle sweep
    print("\n--- Angle sweep synthetic ---")
    angles = np.linspace(0, 2.2 * np.pi, 51)
    true_prob_a = 0.49 * np.sin(angles / 2) ** 2 + 0.01
    noise_a = np.random.normal(0, 0.015, len(angles))
    measured_a = np.clip(true_prob_a + noise_a, 0, 1)

    result_a = fit_rabi(angles, measured_a, x_is_angle=True)
    print(f"Fitted π angle:  {result_a.pi_amplitude:.4f} rad "
          f"(expected: {np.pi:.4f})")

    return result, result_a


if __name__ == "__main__":
    _offline_demo()
