import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

class BenfordAnalyzer:
    """
    Performs forensic analysis on numerical data using Benford's Law.
    """
    def __init__(self, data, name="Data"):
        self.data = data
        self.name = name
        self.leading_digits = None
        self.observed_counts = np.zeros(9)
        self.observed_counts_f = np.zeros(10)
        self.benford_probs = np.log10(1 + 1/np.arange(1, 10))

        self._process_data()

    def _process_data(self):
        """Extracts leading non-zero digits."""
        clean_data = self.data[(self.data != 0) & (~np.isnan(self.data))]

        # Get leading digit: floor(10^(log10(abs(x)) % 1))
        # More robust method using strings for precision, but log10 is faster for large arrays
        abs_data = np.abs(clean_data)
        log_data = np.log10(abs_data)
        mantissa = log_data - np.floor(log_data)
        self.leading_digits = np.floor(10**mantissa).astype(int)
        abs_data = abs_data - self.leading_digits*(10**np.floor(log_data))
        log_data = np.log10(abs_data)
        mantissa = log_data - np.floor(log_data)
        self.leading_digits2= np.floor(10**mantissa).astype(int)
        abs_data = abs_data - self.leading_digits2*(10**np.floor(log_data))
        log_data = np.log10(abs_data)
        mantissa = log_data - np.floor(log_data)
        self.leading_digits3= np.floor(10**mantissa).astype(int)

        test_mask = []
        for n in range(0):
            _mask  =[]
            for i in clean_data.shape:
                _mask.append(np.random.randint(i))
            test_mask.append(_mask)
        for mask in test_mask:
            print(mask,clean_data[mask],mantissa[mask],self.leading_digits[mask],self.leading_digits2[mask])

        # Count occurrences (digits 1-9)
        for d in range(1, 10):
            self.observed_counts[d-1] = np.sum(self.leading_digits == d)
        # Count occurrences (digits 0-9)
        for d in range(0, 10):
            self.observed_counts_f[d] = np.sum(self.leading_digits2 == d)
            self.observed_counts_f[d] = np.sum(self.leading_digits3 == d)

    def run_tests(self):
        """Calculates MAD (Mean Absolute Deviation) and KS Statistic."""
        total_count = len(self.leading_digits)
        if total_count == 0:
            return {"MAD": np.nan, "KS": np.nan, "Status": "No Data"}

        observed_probs = self.observed_counts / total_count

        # Mean Absolute Deviation
        mad = np.mean(np.abs(observed_probs - self.benford_probs))

        # Uniform test
        # We compare the observed distribution to a uniform distribution
        observed_probs_f = self.observed_counts_f / total_count
        uniform_prob = 0.1
        uniform_std = np.sqrt(np.sum(np.pow(observed_probs_f - uniform_prob,2))/10)

        # Kolmogorov-Smirnov Test
        # We compare the cumulative distribution of observed vs expected
        obs_cdf = np.cumsum(observed_probs)
        exp_cdf = np.cumsum(self.benford_probs)
        ks_stat = np.max(np.abs(obs_cdf - exp_cdf))
        #_ks = stats.ks_2samp(observed_probs,self.benford_probs,alternative='greater')

        print(_ks)

        return {
                "MAD": mad,
                "KS": ks_stat,
                "UNIFORM_STD": uniform_std,
                "Observed": observed_probs
                }

    def plot(self, save_path=None):
        """Visualizes the distribution."""
        res = self.run_tests()
        digits = np.arange(1, 10)

        if "Observed" not in res:
            print("No data to plot.")
            return

        plt.figure(figsize=(8, 5))
        plt.bar(digits, res['Observed'], alpha=0.6, label='Observed (VASP)')
        plt.plot(digits, self.benford_probs, 'r-o', linewidth=2, label="Benford's Law")
        plt.title(f"Benford Analysis: {self.name}\nMAD: {res['MAD']:.5f}")
        plt.xlabel("Leading Digit")
        plt.ylabel("Frequency")
        plt.legend()
        plt.grid(alpha=0.3)

        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()

class PhysicalValidator:
    """
    Performs physical consistency checks on VASP data.
    """
    @staticmethod
    def check_charge_conservation(chgcar_obj, target_nelect):
        """
        Integrates CHGCAR grid and compares to NELECT.

        VASP CHGCAR logic: 
        The file contains rho(r) * Volume_cell. 
        Therefore, Average(File_Values) = Total Electrons.
        Ref: VASP Wiki CHGCAR format.
        """
        data = chgcar_obj.data
        if data is None or target_nelect is None:
            return None

        # Integration
        calculated_electrons = np.mean(data)

        diff = abs(calculated_electrons - target_nelect)

        # Threshold: 0.5e is a safe margin for numerical noise + partial core
        # If difference is huge, file is likely corrupt or truncated.
        passed = diff < 0.5 

        return {
                "Passed": passed,
                "Target NELECT": target_nelect,
                "Integrated Charge": calculated_electrons,
                "Deviation": diff
                }
