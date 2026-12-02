# Code

Run order (paths are relative to this folder; results go to `../results/`):
1. `python pec_kontrol.py '<case json>'` — PEC connectivity check of a model (needs openEMS Python).
2. `python fdtd_kuyruk.py <cases.json> <parallel> <threads>` — openEMS runs (`via3d.py`); case lists in `../results/isler/`.
3. `python com_is.py <jobs.json> <workers>` — COM/ERL for each channel (needs SiCoPR; set the paths at the top of `com_is.py`).
4. `python analiz_fdtd.py; python analiz_com.py; python eksenel_c.py; python analitik.py; python sayilar.py` — numbers and tables.
5. `python fig_geometri.py; python fig_sonuclar.py` — figures.

Key conventions: half model with an odd-mode PEC symmetry wall (host30), full model (Ippich); port 1 = 50 Ω air coax on top, port 2 = stripline into PML; S-parameters referenced to 50 Ω per line; stub ends snap to grid planes (effective stub in `meta.json`).
`analitik.py` imports the 2-D finite-difference solver `kesit_an.py` of the earlier stripline-FEXT preprint (copied here).
