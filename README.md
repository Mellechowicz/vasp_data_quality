# vasp_data_quality
A set of tools allowing for sanity and quality checks of VASP's (and other DFT engines') output files

# Chceck sanity of `vasprun.xml` and `CHGCAR` files
Run
```bash
python3 -m dft_quality PATH_TO_vasprun.xml PATH_TO_CHGCAR
```
We provided exemplary files:
```bash
python3 -m dft_quality examples/vasprun.xml examples/CHGCAR
```
 Text output is directed to `stdout`, while figures are saved in directories provided in `PATH_TO_*`s

 # TODOs
 1. argument parser: different flags
 2. Cramér–von Mises criterion for relaxed forces
 3. checking metalicity of the output
 4. comparing DOS with IDOS
 5. full Kolmogorov-Smirnoff test
