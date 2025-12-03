import numpy as np
from lxml import etree
import warnings
import re

class VaspRunReader:
    """
    Parses vasprun.xml to extract metadata, forces, and eigenvalues.
    Handles the common '*******' overflow error in VASP outputs.
    """
    def __init__(self, filepath):
        self.filepath = filepath
        self.tree = None
        self.root = None
        self._load_xml()

    def _load_xml(self):
        try:
            # Using lxml for performance on large XML files
            self.tree = etree.parse(self.filepath)
            self.root = self.tree.getroot()
        except Exception as e:
            raise ValueError(f"Failed to parse {self.filepath}: {e}")

    def get_nelect(self):
        """Extracts the number of electrons (NELECT) from parameters."""
        # Find NELECT in the <parameters> block to ensure we get the used value
        nelect = self.root.find(".//i[@name='NELECT']")
        if nelect is not None:
            return float(nelect.text)
        return None

    def get_forces(self):
        """
        Extracts force arrays from all ionic steps.
        Returns a flattened numpy array of all force components for Benford analysis.
        """
        forces_list = []
        # Navigate to varray with name='forces' inside calculation blocks
        force_nodes = self.root.findall(".//varray[@name='forces']/v")

        for node in force_nodes:
            text_vector = node.text.split()
            # Handle potential Fortran overflow (*******)
            clean_vector = []
            for val in text_vector:
                if '*' in val:
                    clean_vector.append(np.nan)
                else:
                    clean_vector.append(float(val))
            forces_list.extend(clean_vector)

        return np.array(forces_list)

    def get_dos(self):
        """
        Extracts dos from all ionic steps.
        Returns a flattened numpy array of all force components for Benford analysis.
        """
        dos_list = []
        # Navigate to varray with name='forces' inside calculation blocks
        for i in range(1,5):
            dos_nodes = self.root.findall(f".//total/array/set/set[@comment='spin {i}']/r")
            if dos_list is None:
                break

            for node in dos_nodes:
                text_vector = node.text.split()
                # Handle potential Fortran overflow (*******)
                clean_vector = []
                for val in text_vector:
                    if '*' in val:
                        clean_vector.append(np.nan)
                    else:
                        clean_vector.append(float(val))
                dos_list.extend(clean_vector)

        return np.array(dos_list)

    def get_eigenvalues(self):
        """Extracts electronic eigenvalues."""
        eigen_nodes = self.root.xpath("//eigenvalues/array/set/set/set/r")
        eigenvalues = []
        for node in eigen_nodes:
            vals = node.text.split()
            # Format: [Energy, Occupancy]; we only need Energy
            eigenvalues.append(float(vals[0]))
        return np.array(eigenvalues)


class ChgcarHandler:
    """
    Reads and Writes VASP CHGCAR files.
    Enforces the strict 5E18.11 Fortran formatting required for VASP inputs.
    """
    def __init__(self, filepath=None):
        self.filepath = filepath
        self.header = []
        self.grid_dims = []
        self.data = None
        self.atoms_per_type = []

        if filepath:
            self.read()

    def read(self):
        """Reads the CHGCAR file into a numpy array."""
        with open(self.filepath, 'r') as f:
            lines = f.readlines()

        # Parse Header (Standard POSCAR format usually first ~10 lines)
        self.header = lines[:10]

        # Extract atoms count
        # VASP 5+ often includes element symbols on line 6, counts on line 7
        # We try to parse line 6 first; if it fails, we try line 7
        atom_line_idx = 5
        try:
            self.atoms_per_type = [int(float(x)) for x in lines[atom_line_idx+1].split()]
            atom_line_idx = 5
        except ValueError:
            self.atoms_per_type = [int(float(x)) for x in lines[atom_line_idx+2].split()]
            atom_line_idx = 6

        # Calculate where data begins based on atom counts
        total_atoms = sum(self.atoms_per_type)
        # Header lines + (optional symbol line) + 'Direct'/'Cartesian' + atomic positions + empty line
        data_start_line = atom_line_idx + 1 + total_atoms + 3

        # Read Grid Dimensions (NGX, NGY, NGZ)
        dim_line = lines[data_start_line].strip()
        if not dim_line:
            data_start_line += 1
            dim_line = lines[data_start_line].strip()

        self.grid_dims = [int(float(x)) for x in dim_line.split()]
        # FIX: Ensure index 0 is used. Previously it was missing
        ng_total = self.grid_dims[0] * self.grid_dims[1] * self.grid_dims[2]

        # Store header up to the grid dimensions line
        self.header = lines[:data_start_line+1]

        # Read Data
        # Flatten the rest of the lines into a single string for parsing
        raw_data_str = "".join(lines[data_start_line+1:])

        # Filter augmentation occupancies if present.
        # CHGCAR contains a second block for PAW augmentation.[5]
        if "augmentation" in raw_data_str:
            # FIX: Select  to get the string, not the list
            raw_data_str = raw_data_str.split("augmentation")

        try:
            raw_data_str = raw_data_str[0]  # Take the part before augmentation
        except TypeError:
            pass  # Already a string

        self.data = np.fromstring(raw_data_str, sep=' ')

        # Verify integrity
        if self.data.size!= ng_total:
            warnings.warn(f"Grid size mismatch: Header {ng_total} vs Data {self.data.size}")

    def write(self, output_filename):
        """
        Writes the CHGCAR file ensuring 5E18.11 format.
        Crucial for VASP to accept the file as input (ICHARG=1).
        """
        if self.data is None:
            raise ValueError("No data to write.")

        with open(output_filename, 'w') as f:
            # Write preserved header
            f.writelines(self.header)
            if not self.header[-1].endswith('\n'):
                f.write('\n')

            # Format data: 5 values per line, Scientific notation
            # VASP Order: Column-major (Fortran order)
            # We assume self.data is already flat.

            count = 0
            line_buffer = []

            for val in self.data:
                # 5E18.11 format
                line_buffer.append(f"{val:18.11E}")
                count += 1
                if count % 5 == 0:
                    f.write("".join(line_buffer) + "\n")
                    line_buffer = []

            # Write remaining
            if line_buffer:
                f.write("".join(line_buffer) + "\n")
