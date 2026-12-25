# CERBER: boron-dose reconstruction

[Po polsku](#po-polsku)

Turns the counts of 478 keV prompt gammas from one scan (160 detector positions) into a 3D map of the **boron dose** in 2 cm cells.
**Simulation only**: simplified random heads and a fast physics model calibrated on a PHITS library. No measurements, not for clinical use.

## Run it

Needs Python 3.10 or newer. PHITS is not needed.

- **Windows:** double-click `00_INSTALL.bat` once, then `01_GUI.bat`.
- **macOS / Linux**, in this folder:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python gui.py
```

On Linux tkinter may need `sudo apt install python3-tk`; with Homebrew Python on macOS, `brew install python-tk`.

| Button | What it does |
|---|---|
| Nowa głowa | another random head |
| Losowe miejsce guza | puts the tumour somewhere else in the same head |
| REKONSTRUUJ | simulates a new noisy scan with the current settings and reconstructs the dose |
| Zapisz wynik (CSV) | saves the true and the reconstructed dose of every cell |

The window shows the true dose, the reconstruction and the probability of tumour in each cell. The slider above the maps changes the slice.

## Method and results

The recommended method is the average of two hybrids: "optimisation ⇄ network" and "network → Bayesian tumour model".
Error of the dose map / of the mean tumour dose, in %, on 300 cases in 30 heads and 300 cases in the phantom, none used for training:

| Method | heads 10⁹ | heads 10¹² | phantom 10⁹ | phantom 10¹² |
|---|---|---|---|---|
| no imaging (same boron everywhere) | 20.2 / 52.3 | 20.2 / 52.3 | 16.7 / 52.8 | 16.7 / 52.8 |
| baseline: 4 cm voxels, MLEM | 20.0 / 37.0 | 21.2 / 34.1 | 15.2 / 40.6 | 15.4 / 37.1 |
| optimisation only, no network | 13.9 / 29.6 | 10.5 / 21.0 | 11.5 / 35.8 | 8.9 / 27.6 |
| **recommended** | 9.4 / 18.8 | 7.1 / 7.7 | 8.7 / 29.2 | 6.6 / 17.1 |

10⁹ and 10¹² are source neutrons per detector position: a scan of about 0.5 s and 9 min with a 10⁹ n/cm²/s beam and an ideal detector.
The truth and the reconstruction come from the same family of models, so expect larger errors in reality. The round tumours in the window are easier than those in the test.
Numbers: `results/results.json`.

## Files

| File | Content |
|---|---|
| `gui.py` | the window |
| `reconstruct.py` | the recommended method; `python reconstruct.py` runs one example without the window |
| `cases.py`, `physics.py` | heads, boron, simulated counts, photon and neutron model |
| `methods.py`, `nets.py`, `hybrids.py`, `train.py` | solvers, networks, their combinations, training step (the training-data generator is not included) |
| `models/`, `data/` | trained networks; PHITS response library |

Axes run from −10 to 10 cm and neutrons enter from +z.

The PHITS response library `data/response_demo.npz` comes from the 125-voxel package by Mateusz Kaczmarek.

## Po polsku

Program zamienia zliczenia fotonów 478 keV z jednego skanu w trójwymiarową mapę **dawki borowej**. **To tylko symulacja**, bez pomiarów i nie do użytku klinicznego.

- **Windows:** raz kliknij `00_INSTALL.bat`, potem `01_GUI.bat`. Potrzebny jest Python 3.10 lub nowszy.
- **macOS / Linux:** polecenia są wyżej, w „Run it”.

W oknie wybierz głowę i guz, a potem kliknij **REKONSTRUUJ**. Zobaczysz prawdziwą dawkę, rekonstrukcję i szansę, że w danym miejscu jest guz.
Na nowych głowach błąd mapy dawki to 9,4 % dla skanu 0,5 s i 7,1 % dla 9 min, a błąd dawki w guzie 18,8 % i 7,7 %.
Na fantomie jest to odpowiednio 8,7 % i 6,6 % oraz 29,2 % i 17,1 %. Porównanie z metodami bez sieci jest w tabeli wyżej.
Prawda i rekonstrukcja pochodzą z tej samej rodziny modeli, więc w rzeczywistości błędy będą większe.

Biblioteka odpowiedzi PHITS `data/response_demo.npz` pochodzi z pakietu 125 wokseli, którego autorem jest Mateusz Kaczmarek.
