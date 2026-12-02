"""First-order synchronisation overhead for the ISAC PLK protocol.

Waveform numbers are the paper's own (Sec. IV): 28 GHz, 120 kHz subcarrier
spacing, 275 RB over 400 MHz, 64 azimuth beams. The clock parameter is the base
station frequency-error limit of 3GPP TS 38.104 clause 6.5.1 (0.05 ppm wide
area, 0.1 ppm medium/local area), a worst case for the 5G NR waveform used here.

Two front ends are reported, because the acquisition time is the only term the
front end controls: analogue beam sweeping, and a fully digital array that
forms every beam from one snapshot.
"""

import numpy as np

C = 299_792_458.0
SCS = 120e3  # subcarrier spacing, Hz
B = 400e6  # occupied bandwidth, Hz
NBEAM = 64  # azimuth beams per RA-map acquisition
CP_FRAC = 0.07  # normal cyclic prefix, ~7% of the useful symbol
GAMMA = 0.5  # range-bin fraction tolerated before re-anchoring (our choice)

T_sym = (1 + CP_FRAC) / SCS
T_sweep = NBEAM * T_sym  # analogue: one symbol per beam
T_digital = T_sym  # digital: one snapshot, beams formed in baseband
d_res = C / (2 * B)
tau_res = 1 / B  # = 2*d_res/c, the delay that shifts the map one range bin

REFERENCES = [
    ("3GPP TS 38.104 wide area (0.05 ppm)", 0.05e-6),
    ("3GPP TS 38.104 medium/local (0.1 ppm)", 0.10e-6),
    ("GNSS-disciplined (typ.)", 1e-11),
]


def overhead(t_acq, eps):
    """Fraction of time spent re-anchoring the timing frame."""
    t_ref = GAMMA / (B * eps)
    return t_acq / (t_acq + t_ref), t_ref


def main():
    print(f"range resolution        {d_res * 100:8.1f} cm")
    print(f"delay tolerance 1/B     {tau_res * 1e9:8.2f} ns  (re-anchor at gamma={GAMMA})")
    print(f"T_acq, beam sweeping    {T_sweep * 1e6:8.1f} us -> {1 / T_sweep:8.0f} acq/s")
    print(f"T_acq, digital array    {T_digital * 1e6:8.2f} us -> {1 / T_digital:8.0f} acq/s")
    print()
    print(f"{'reference':>40} {'re-anchor':>12} {'sweeping':>10} {'digital':>10}")
    for label, eps in REFERENCES:
        eta_s, t_ref = overhead(T_sweep, eps)
        eta_d, _ = overhead(T_digital, eps)
        print(f"{label:>40} {t_ref * 1e3:9.2f} ms {eta_s * 100:9.3f}% {eta_d * 100:9.4f}%")
    print("\nR_eff = (1 - eta) * R_key.  eta scales linearly in gamma and, for a")
    print("fixed clock, in the acquisition time — which is what the front end sets.")


if __name__ == "__main__":
    main()
