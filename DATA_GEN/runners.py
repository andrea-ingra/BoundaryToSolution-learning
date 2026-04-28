import os
import shutil
import time
from datetime import datetime
import multiprocessing as mp
import xml.etree.ElementTree as ET
import numpy as np
from firedrake import RectangleMesh
from utility import Workspace
from euler import EulerSolver, EulerParams



def _run_single_sample(args):
    """
    Worker function for sample creation.
    """
    start_time = time.time()
    initial_idx, coeffs_row, workspace_path, nx, L, dt, T = args
    print(f"[Processing row {initial_idx} from initial coefficients list] --> Starting...")
    
    dump_freq = int(1. / dt)
    runner = SimulationRunner(workspace_path, L, nx, T, dt)
    params = EulerParams(T, dt, RectangleMesh(nx, nx, L, L), coeffs_row, is_for_dataset = 1)
    solver = EulerSolver(params)

    raw_output_name = runner.workspace.output_name(f"sample_{initial_idx}", sub_dir = "raw_dataset")

    success = solver.solve(dump_freq, output_name = raw_output_name, mode = 'gen_dataset')
    elapsed_time = time.time() - start_time

    if success:
        print(f"[Processing row {initial_idx} from initial coefficients list] --> SUCCESS ({elapsed_time:.2f}s).")
        return (initial_idx) # Return the index on success
    else: # If the solver returns NaN, then the files and directories (.pvd, .vtu) are deleted
        print(f"WARNING: numerical solver failed for coefficients from row {initial_idx}.")

        # Cleanup of partial files
        pvd_file = f"{raw_output_name}.pvd"
        vtu_dir = raw_output_name
        try:
            if os.path.exists(pvd_file): os.remove(pvd_file)
            if os.path.exists(vtu_dir): shutil.rmtree(vtu_dir)
        except OSError as err:
            print(f"Error during cleanup for failed sample {initial_idx}: {err}")
        return None



def _run_single_OOD_sample(args):
    """
    Worker function for OOD sample creation.
    Generates a single OOD sample based on the provided configuration.
    """
    start_time = time.time()
    sample_name, workspace_path, nx, T, dt, L, bc_type, damping_rate, forcing_expr = args
    print(f"[OOD Generation: {sample_name}] --> Starting...")

    # Create dedicated workspace for this sample inside OOD_dataset directory
    ood_workspace = Workspace(os.path.join(workspace_path, "OOD_dataset", sample_name))

    dump_freq = int(1. / dt)
    # Instantiate params with OOD specifics
    params = EulerParams(
        T, dt, RectangleMesh(nx, nx, L, L),
        bc_type = bc_type,
        damping_rate = damping_rate,
        forcing_expr = forcing_expr
    )
    solver = EulerSolver(params)

    # Define output name within the directory
    output_name = ood_workspace.output_name(f"sample_0")

    success = solver.solve(dump_freq, output_name = output_name, mode = 'gen_dataset')
    elapsed_time = time.time() - start_time

    if success:
        print(f"[OOD Generation: {sample_name}] --> SUCCESS ({elapsed_time:.2f}s).")
        return sample_name 
    
    else:
        print(f"WARNING: [OOD Generation: {sample_name}] --> FAILED.")
        return None



class SimulationRunner:  
    """
    Orchestrates the simulation run for different modes.
    """
    def __init__(self, workspace_path: str, L: float = 1.0, nx: int = 128, T: int = 40, dt: float = 0.01):
        self.workspace = Workspace(workspace_path)
        self.L = L
        self.nx = nx
        self.T = T
        self.dt = dt

        
    def _get_solver(self):
        """ Initialises and returns the Euler solver """
        return EulerSolver( EulerParams(self.T, self.dt, RectangleMesh(self.nx, self.nx, self.L, self.L)) )

    
    def run_animation(self):
        """ Runs the simulation to generate a .pvd file that can then be visualised on ParaView. """  
        dump_freq = 1. / self.dt

        print(f"Running 'Euler' in 'animation' mode.")
        print(f"Parameters: nx = {self.nx}, L = {self.L}, T = {self.T}, dt = {self.dt}, dump_freq = {dump_freq}.")
        
        solver = self._get_solver()
        output_name = self.workspace.output_name("fluid_animation")
        solver.solve(dump_freq, output_name, mode = 'animation')

        print(f"Animation data saved to {output_name}.pvd")


    def run_OOD_dataset(self):
        """
        Generates a fixed set of 6 out-of-distribution (OOD) samples, using multiprocessing. Each sample is saved in its own subdirectory.
        """
        print("--- Starting Out-of-Distribution (OOD) dataset generation ---")

        # Create OOD directory
        ood_dir = self.workspace.output_name("", sub_dir = "OOD_dataset")
        print(f"OOD data will be saved in subdirectories of {ood_dir}")

        # Define the specific tasks
        tasks = [
            # 1. 3-walls: 3 no-penetration walls, 1 with inflow/outflow
            ("3-walls", self.workspace.base_directory, self.nx, self.T, self.dt, self.L, '3-walls', 0.02, None),
            # 2. 2-walls: 2 no-penetration walls, 2 with inflow/outflow
            ("2-walls", self.workspace.base_directory, self.nx, self.T, self.dt, self.L, '2-walls', 0.02, None),
            # 3. no_forcing-no_damping: no external forcing or damping, useful to evaluate the sensitivity of the ML model to these data-embedded quantities
            ("no_forcing-no_damping", self.workspace.base_directory, self.nx, self.T, self.dt, self.L, 'default', 0.0, "No Forcing")
        ]

        # Use multiprocessing to run the tasks in parallel 
        # Leaving two cores available for user
        num_workers = min(max(mp.cpu_count() - 2, 1), len(tasks))
        print(f"Using {num_workers} parallel processes for OOD generation.")
        pool = mp.Pool(processes = num_workers)    

        results = [pool.apply_async(_run_single_OOD_sample, args=(task,)) for task in tasks]
        pool.close()
        pool.join()

        successful_runs = [res.get() for res in results if res.get() is not None]    
        print("--- OOD Generation Finished ---")
        if len(successful_runs) == len(tasks):
            print(f"Successfully generated all {len(tasks)} samples!")
        else:
            print(f"Successfully generated {len(successful_runs)}/{len(tasks)} samples: {successful_runs}")


    def generate_raw_dataset(self, initial_coeffs_path: str, start_from_row: int = 0, num_to_gen: int = 1200):
        """
        Runs simulations from a candidate pool of coefficients, creating raw output files.
        This process can be started and stopped.
        Output files are saved using the row index from the coefficient file (not reindexed).
        """
        print("--- Starting dataset generation ---")

        try:
            coefficients = np.load(initial_coeffs_path)
        except FileNotFoundError:
            print(f"ERROR: Input coefficients file not found at '{initial_coeffs_path}'")
            return

        end_row = min(start_from_row + num_to_gen, len(coefficients))
        print(f"Attempting to generate from row {start_from_row} to {end_row - 1} of the coefficients file.")

        # Leaving two cores available for user
        num_workers = min(max(mp.cpu_count() - 2, 1), num_to_gen)
        print(f"Using {num_workers} parallel processes.")
        pool = mp.Pool(processes = num_workers)

        results = [ ] 
        for i in range(start_from_row, end_row):
            task_args = (i, coefficients[ i ], self.workspace.base_directory, self.nx, self.L, self.dt, self.T)
            result = pool.apply_async(_run_single_sample, args = (task_args,))
            results.append(result)

        pool.close()
        
        successful_runs = [ ]
        total_tasks = len(results)
        print(f"Submitted {total_tasks} tasks to the multiprocessing pool...\n")

        
        # Wait and collect results with print updates
        while results:
            pending = [ ]
            for r in results:
                if r.ready():
                    try:
                        result = r.get()
                        if result is not None:
                            successful_runs.append(result)
                    except Exception as err:
                        print(f"Error during task execution: {err}")
                else:
                    pending.append(r)
            results = pending
            if results:
                time.sleep(3)

        pool.join()

        print("--- Raw generation finished ---")
        print(f"Successfully generated {len(successful_runs)} new raw samples.")


    def finalize_dataset(self, initial_coeffs_path: str, final_coeffs_path: str, cleanup = True):
        """
        Finalizes dataset by reindexing raw samples into a clean dataset directory.
        Extends existing dataset if one already exists.
        Logs each batch of added samples in 'finalization_log.txt'.
        """
        print("--- Starting dataset cleanup ---")
        raw_output_dir = self.workspace.output_name("", sub_dir = "raw_dataset")
        final_output_dir = self.workspace.output_name("", sub_dir = "dataset")
        log_path = os.path.join(os.path.dirname(final_coeffs_path), "finalization_log.txt")

        os.makedirs(final_output_dir, exist_ok = True)

        try:
            initial_coeffs = np.load(initial_coeffs_path)
        except FileNotFoundError:
            print(f"ERROR: Input coefficients file not found at '{initial_coeffs_path}'")
            return

        existing_final_coeffs = [ ]
        if os.path.exists(final_coeffs_path):
            existing_final_coeffs = list(np.load(final_coeffs_path))

        # Determine the next available final index
        existing_indices = [ int(f.split("_")[1].split(".")[ 0 ]) for f in os.listdir(final_output_dir)
                            if f.startswith("sample_") and f.endswith(".npz") ]
        start_final_idx = max(existing_indices, default = - 1) + 1
        
        # --- Scan raw directory ---
        successful_runs = [ ]
        for fname in os.listdir(raw_output_dir):
            if fname.startswith("sample_") and fname.endswith(".npz"):
                try:
                    initial_idx = int(fname.replace("sample_", "").replace(".npz", ""))
                    successful_runs.append({
                        "initial_idx": initial_idx,
                        "coeffs": initial_coeffs[initial_idx]
                    })
                except Exception as err:
                    print(f"Warning: Couldn't parse filename '{fname}': {err}")

        if not successful_runs:
            print("No raw samples found to finalize.")
            return

        successful_runs.sort(key = lambda x: x[ "initial_idx" ])

        # --- Finalize files ---
        final_coeffs_list = [ ]
        first_idx = start_final_idx

        for i, run in enumerate(successful_runs):
            new_idx = start_final_idx + i
            initial_idx = run[ "initial_idx" ]
            final_coeffs_list.append(run[ "coeffs" ])

            # Paths
            raw_npz = os.path.join(raw_output_dir, f"sample_{initial_idx}.npz")
            final_npz = os.path.join(final_output_dir, f"sample_{new_idx}.npz")

            raw_pvd = os.path.join(raw_output_dir, f"sample_{initial_idx}.pvd")
            final_pvd = os.path.join(final_output_dir, f"sample_{new_idx}.pvd")

            raw_vtu_dir = os.path.join(raw_output_dir, f"sample_{initial_idx}")
            final_vtu_dir = os.path.join(final_output_dir, f"sample_{new_idx}")

            if os.path.exists(raw_npz): shutil.move(raw_npz, final_npz)

            if os.path.exists(raw_pvd):
                shutil.move(raw_pvd, final_pvd)
                tree = ET.parse(final_pvd)
                root = tree.getroot()
                for ds in root.iter("DataSet"):
                    ds.set("file", ds.get("file").replace(f"sample_{initial_idx}", f"sample_{new_idx}", 1))
                tree.write(final_pvd)

            if os.path.exists(raw_vtu_dir):
                shutil.move(raw_vtu_dir, final_vtu_dir)
                for fname in os.listdir(final_vtu_dir):
                    if fname.startswith(f"sample_{initial_idx}") and fname.endswith(".vtu"):
                        old = os.path.join(final_vtu_dir, fname)
                        new = os.path.join(final_vtu_dir, fname.replace(f"sample_{initial_idx}", f"sample_{new_idx}", 1))
                        os.rename(old, new)

        # --- Save updated coefficient file ---
        total_coeffs = existing_final_coeffs + final_coeffs_list
        np.save(final_coeffs_path, np.array(total_coeffs))

        # --- Write log ---
        last_idx = start_final_idx + len(successful_runs) - 1
        log_line = f"[ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ] Finalized samples sample_{first_idx} to sample_{last_idx} from initial rows {successful_runs[ 0 ][ 'initial_idx' ]} to {successful_runs[ -1 ][ 'initial_idx' ]}\n"
        with open(log_path, "a") as f:
            f.write(log_line)

        print(f"\n--- Dataset Finalization Finished ---")
        print(f"Finalized {len(successful_runs)} samples.")
        print(f"Final coefficients saved to '{final_coeffs_path}'.")
        print(f"Final data files saved in '{final_output_dir}'.")
        print(f"Log updated: {log_path}")

        if cleanup:
            try:
                shutil.rmtree(raw_output_dir)
                print(f"Removed raw data directory: '{raw_output_dir}'")
            except Exception as err:
                print(f"Error removing raw directory: {err}")
        
        
            

         

