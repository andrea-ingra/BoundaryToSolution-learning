# This program generates a list (of length >= num_samples needed) of coefficient set for the varying Boundary condition dataset.

import argparse
import numpy as np
import collections



def idx(n : int, k: int, max_wavenumber: int = 3) -> int:
    """
    Helper function for indexing mapping (n,k) --> into the 1D coefficient array
    """
    return 1 + 3 * ((n - 1) * max_wavenumber + (k - 1))



def generate_coefficients(len_list: int = 3000, seed: int = 42):

    """
    Generates a structured set of coefficients for the boundary condition with varying complexity.
    
    The total number of coefficients is fixed at 28 (for max_wavenumber=3).
    The dataset is generated with the following approximate distribution:
    - 10% constant boundary conditions (alpha_0 only)
    - 20% with max_wavenumber = 1
    - 30% with max_wavenumber = 2
    - 40% with max_wavenumber = 3

    Args:
        len_list (int): The total number of samples to generate.
        seed: The random seed for reproducibility.

    Returns:
        np.ndarray: A 2D numpy array of shape (len_list, 28).
    """

    np.random.seed(seed)

    # Entire dataset will have vectors sized for a max wavenumber of 3.
    max_wavenumber = 3
    num_coeffs = 1 + 3 * max_wavenumber**2 
    
    # Define proportions for each complexity level
    proportions = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}

    # Create shuffled list of max_wavenumbers for each sample to generate
    counts = {level: int(p * len_list) for level, p in proportions.items()}

    # Adjust for any rounding errors, to ensure we get exactly len_list samples
    while sum(counts.values()) < len_list:
        counts[ max_wavenumber ] += 1
    
    wavenumbers_to_gen = [ ]
    for level, num_samples in counts.items():
        wavenumbers_to_gen.extend([level] * num_samples)
    np.random.shuffle(wavenumbers_to_gen)

    # ---- Generation of coefficients ----
    coeffs = np.zeros((len_list, num_coeffs))
    print(f"Generating {len_list} samples with different complexity.")

    for i in range(len_list):
        current_max_wavenumber = wavenumbers_to_gen[ i ]

        # Case 1: Constant boundary condition (no-slip)
        if current_max_wavenumber == 0:
            coeffs[ i, 0 ] = np.random.uniform(-10, 10)
            continue
        
        # Case 2: Spacially varying boundary condition (N > 0)
        coeffs[ i, 0 ] = np.random.uniform( -0.01, 0.01) # small alpha_0
        
        # Populate coefficients up to termined wavenumber
        for n in range(1, current_max_wavenumber + 1):
            for k in range(1, current_max_wavenumber + 1):
                bound = 0.001 / (n**2 + k**2)
                coeffs_nk = np.random.uniform(-bound, bound, 3)
                start_idx = idx(n, k)
                if start_idx + 3 <= num_coeffs:
                    coeffs[ i, start_idx : start_idx + 3 ] = coeffs_nk

    print("Coefficient generation complete.") 
    return coeffs
    
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description = "Generate a structured list of coefficients for the Euler simulation.")
    parser.add_argument("output_file", type = str, default = "DATA_GEN/initial_list.npy", help = "PATH to save the output .npy file.")
    parser.add_argument("--samples", type = int, default = 3000, help = "Number of samples to generate.")
    parser.add_argument("--seed", type = int, default = 42, help = "Random seed for reproducibility.")

    args = parser.parse_args()

    coeffs_data = generate_coefficients(args.samples, args.seed)

    np.save(args.output_file, coeffs_data)
    print(f"Coefficients successfully saved to <{args.output_file}>.")
            
    
    

