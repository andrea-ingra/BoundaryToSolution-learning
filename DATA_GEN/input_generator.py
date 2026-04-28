# Script used to generate the input for the model. It takes the initial conditions from the samples.
import os
import re
import argparse
import numpy as np
from tqdm import tqdm



def create_BC_in_dat(source_dir, dest_dir):
    """
    Extracts the initial streamfunction (t=0) from full simulation files.

    Args:
        source_dir (str): Path to the directory containing the full 'sample_i.npz' files.
        dest_dir (str): Path to the destination directory where the initial
                          streamfunction files will be saved.
    """
    os.makedirs(dest_dir, exist_ok = True)
    print(f"Destination directory '{dest_dir}' created or already exists.")

    # Build list of all sample_i.npz files
    try:
        file_list = sorted([ file for file in os.listdir(source_dir) if file.startswith("sample_") and file.endswith(".npz") ], key=lambda f: int(re.search(r"sample_(\d+)", f).group(1)))
    except (TypeError, AttributeError):
        print("Could not parse sample numbers from filenames. Please ensure they follow the 'sample_i.npz' format.")
        return
    
    if not file_list:
        print(f"No sample files found in '{source_dir}'.")
        return
    
    print(f"Found {len(file_list)} samples. Processing...")

    for file_name in tqdm(file_list, desc = "Processing samples"):
        source_path = os.path.join(source_dir, file_name)
        dest_path = os.path.join(dest_dir, file_name)

        try:
            with np.load(source_path) as data:
                # Load the full streamfunction time series, of shape [ T, nx*nx ]
                streamfunction_ts = data[ "streamfunction" ]

                # Get shape and get nx
                T, nx_squared = streamfunction_ts.shape
                nx = int(nx_squared ** 0.5)
                if nx*nx != nx_squared:
                    print(f"Warning: nx*nx does not match nx_squared for {file_name}. Skipping.")
                    continue

                # Get the first time step (t=0) and reshape it to (nx, nx)
                initial_psi = streamfunction_ts[0, :].reshape(nx, nx)

                # Save the reshaped initial streamfunction to the new location
                np.savez_compressed(dest_path, streamfunction_t0 = initial_psi)

        except Exception as exc:
            print(f"Error processing {file_name}: {exc}")

    print("Initial streamfunction dataset created successfully.")
    return nx



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "Create a dataset of initial streamfunctions from full simulation data.")
    parser.add_argument("--source_dir", type = str, help = "Directory with the full 'sample_i.npz' simulation files.", default = "DATA_GEN/dataset")
    parser.add_argument("--dest_dir", type = str, help = "Directory to save the new 'sample_i.npz' files with only the initial streamfunction.", default = "DATA_GEN/BC_psi_dataset")
    parser.add_argument("--init_vort", type = str, help = "Filename for the initial vorticity data", default = "DATA_GEN/initial_vorticity.npy")
    args = parser.parse_args()

    nx = create_BC_in_dat(args.source_dir, args.dest_dir)

    # Initial vorticity file creation
    data = np.load(os.path.join(args.source_dir, "sample_0.npz"))
    initial_vort = data['vorticity'][0].reshape(nx, nx)
    np.save(args.init_vort, initial_vort)



