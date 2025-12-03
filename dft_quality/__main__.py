import sys
import os
from vasp_io import VaspRunReader, ChgcarHandler
from quality_tests import BenfordAnalyzer, PhysicalValidator

def main():
    vasprun_path = "vasprun.xml"
    chgcar_path = "CHGCAR"
    if len(sys.argv) > 1:
        vasprun_path = sys.argv[1]
    if len(sys.argv) > 2:
        chgcar_path = sys.argv[2]
    # 1. Configuration
    output_chgcar = f"{chgcar_path}_rewritten"
    vasprun_dir = os.path.dirname(vasprun_path)
    chgcar_dir = os.path.dirname(chgcar_path)

    if not os.path.exists(vasprun_path) or not os.path.exists(chgcar_path):
        print("Error: Input files (vasprun.xml, CHGCAR) not found.")
        return

    print("--- Starting VASP Data Audit ---")

    # 2. IO Operations
    print(f"Reading {vasprun_path}...")
    vrun = VaspRunReader(vasprun_path)
    nelect = vrun.get_nelect()
    forces = vrun.get_forces()
    eigenvals = vrun.get_eigenvalues()
    dos = vrun.get_dos()
    print(f"  > NELECT: {nelect}")
    print(f"  > Extracted {len(forces)} force components")
    print(f"  > Extracted {len(eigenvals)} eigenvals components")
    print(f"  > Extracted {len(dos)} dos components")

    print(f"Reading {chgcar_path}...")
    chg = ChgcarHandler(chgcar_path)
    print(f"  > Grid Dimensions: {chg.grid_dims}")

    # 3. Benford's Law Analysis
    print("\n--- Statistical Analysis (Benford's Law) ---")

    # Test 1: Forces (Should fit well for relaxation runs)
    benford_forces = BenfordAnalyzer(forces, "Forces")
    res_f = benford_forces.run_tests()
    print(f"Forces Analysis:")
    print(f"  > MAD Score: {res_f['MAD']:.5f}")
    print(f"  >  KS Score: {res_f['KS']:.5f}")
    print(f"  > UNIFORM_S: {res_f['UNIFORM_STD']:.5f}")
    if res_f['MAD'] > 0.015:
        print("  > WARNING: Forces deviate significantly from Benford's Law.")
        print("    Possible causes: Already converged, symmetry constraints, or numerical noise.")
    else:
        print("  > PASS: Forces follow natural distribution.")
    benford_forces.plot(f"{vasprun_dir}/benford_forces.png")

    # Test 2: Eigenvalues (Control group - usually bad fit)
    benford_eigen = BenfordAnalyzer(eigenvals, "Eigenvalues")
    res_e = benford_eigen.run_tests()
    print(f"Eigenvalues Analysis:")
    print(f"  > MAD Score: {res_e['MAD']:.5f}")
    print(f"  >  KS Score: {res_e['KS']:.5f}")
    print(f"  > UNIFORM_S: {res_e['UNIFORM_STD']:.5f}")
    if res_e['MAD'] > 0.015:
        print("  > WARNING: Eigenvalues deviate significantly from Benford's Law.")
        print("    Possible causes: Symmetry constraints or numerical noise.")
    else:
        print("  > PASS: Eigenvalues follow natural distribution.")
    benford_eigen.plot(f"{vasprun_dir}/benford_eigen.png")

    # Test 3: DOS (Control group - usually bad fit)
    benford_dos = BenfordAnalyzer(dos, "DOS")
    res_d = benford_dos.run_tests()
    print(f"DOS Analysis:")
    print(f"  > MAD Score: {res_d['MAD']:.5f}")
    print(f"  >  KS Score: {res_d['KS']:.5f}")
    print(f"  > UNIFORM_S: {res_d['UNIFORM_STD']:.5f}")
    if res_d['MAD'] > 0.015:
        print("  > WARNING: DOS deviates significantly from Benford's Law.")
        print("    Possible causes: Symmetry constraints or numerical noise.")
    else:
        print("  > PASS: DOS follows natural distribution.")
    benford_dos.plot(f"{vasprun_dir}/benford_dos.png")

    # Test 4: CHG (Control group - usually bad fit)
    benford_chg = BenfordAnalyzer(chg.data, "Charge Density")
    res_c = benford_chg.run_tests()
    print(f"Charge Analysis:")
    print(f"  > MAD Score: {res_c['MAD']:.5f}")
    print(f"  >  KS Score: {res_c['KS']:.5f}")
    print(f"  > UNIFORM_S: {res_c['UNIFORM_STD']:.5f}")
    if res_c['MAD'] > 0.015:
        print("  > WARNING: Charge deviates significantly from Benford's Law.")
        print("    Possible causes: Symmetry constraints or numerical noise.")
    else:
        print("  > PASS: Charge follows natural distribution.")
    benford_chg.plot(f"{chgcar_dir}/benford_chg.png")

    # 4. Physical Data Quality Test
    print("\n--- Physical Validation (Charge Conservation) ---")
    phys_res = PhysicalValidator.check_charge_conservation(chg, nelect)

    print(f"Target Electrons (vasprun): {phys_res['Target NELECT']:.4f}")
    print(f"Integrated Charge (CHGCAR): {phys_res['Integrated Charge']:.4f}")
    print(f"Deviation: {phys_res['Deviation']:.4f}")

    if phys_res['Passed']:
        print("  > PASS: Charge is conserved.")
    else:
        print("  > FAIL: Significant charge discrepancy detected.")

    # 5. Write Capability Test
    print(f"\n--- Testing Write Capability ---")
    try:
        chg.write(output_chgcar)
        print(f"  > Successfully wrote {output_chgcar} in 5E18.11 format.")
    except Exception as e:
        print(f"  > Write failed: {e}")

if __name__ == "__main__":
    main()
