# Residual back-drill via stubs and the 802.3dj COM (open 3-D FDTD study)

Preprint: **Residual Back-Drill Via Stubs and the 802.3dj Channel Operating Margin: An Open 3-D FDTD Study Benchmarked Against Measured Stub Resonances** — Hasan Melih Akbulut, December 2026.
Landing page: https://melihakbulut221.github.io/backdrill-stub-com/ · PDF: `paper/backdrill_stub_com_preprint.pdf`

## What is here
- `code/` — openEMS model of the host via and of the Ippich (IPC APEX 2013) validation board (`via3d.py`), PEC-connectivity check (`pec_kontrol.py`), run queue (`fdtd_kuyruk.py`), channel assembly and COM runs (`kanal.py`, `com_is.py`, `sicopr_kos.py`), analyses (`analiz_*.py`), axisymmetric electrostatic check (`eksenel_c.py`), figures and the number/table generator (`sayilar.py`). See `code/README.md`.
- `results/fdtd/<run>/` — S-parameters (`s.npz`: f, S11, S21, S12, S22, port line impedances) and `meta.json` (case, grid, effective stub) of every openEMS run, including pilots and the base-via design variants.
- `results/com/` — COM, ERL and COM logs of every channel; `results/*.json` — analysis outputs.
- `paper/` — LaTeX source, figures and PDF. `notes/` — the hypotheses written before the main runs with the deviation log (Turkish).

## Main results (one via geometry; see the paper for limits)
- openEMS reproduces the measured stub resonances of the four back-drilled coupons of Ippich (2013) that resonate inside the 40 GHz band within −2.7 … +4.6 %; the coupon without back-drill is over-predicted by 17 % (unexplained).
- Residual stubs up to 7.9 mil do not resonate below 90 GHz; they act as a shunt capacitance (0.11–0.16 fF/µm).
- 8-in host channel: ΔCOM = −0.12, −0.31, −0.54, −1.39 dB at 3.9, 6.6, 7.9, 11.8 mil; a margin-limited Task Force channel loses 1.5–2.5× more; the two vias interact strongly.
- The Task Force assumption 4 ± 2 mil costs 0.11 dB (median) / 0.19 dB (5th percentile) of COM.

## Reproduce
openEMS v0.37.0-87 (built from source, Ubuntu 24.04 arm64), Python 3.12 with numpy, scipy, scikit-rf, matplotlib; SiCoPR 1.3.0 (https://github.com/tbermen/SiCoPR) for COM; the 802.3dj CR channel files of the Task Force tools page for the Task Force context.

License: BSD-3-Clause (code and data). Cite with `CITATION.cff`.
