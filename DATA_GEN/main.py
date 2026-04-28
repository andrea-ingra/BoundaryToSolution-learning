import argparse
import yaml
import json
from runners import SimulationRunner



def main(config):
    """
    Initializes and runs the simulation based on the config.
    """
    runner = SimulationRunner(
        workspace_path = config[ 'workspace' ],
        nx = config[ 'simulation_params' ][ 'nx' ],
        T = config[ 'simulation_params' ][ 'T' ],
        dt = config[ 'simulation_params' ][ 'dt' ]
    )

    mode = config[ 'mode' ]
    print(f"--- Running in '{mode}' mode ---")

    if mode == 'animation':
        runner.run_animation()
    elif mode == 'gen_dataset':
        params = config[ 'dataset_params' ]
        runner.generate_raw_dataset(
            initial_coeffs_path = params[ 'input_coeffs_path' ],
            start_from_row = params[ 'start_from_row' ],
            num_to_gen = params[ 'num_to_gen' ]
        )
    elif mode == 'fin_dataset':
        params = config[ 'dataset_params' ]
        runner.finalize_dataset(
            initial_coeffs_path = params[ 'input_coeffs_path' ],
            final_coeffs_path = params[ 'final_coeffs_path' ],
            cleanup = params.get('cleanup_raw', True) 
        )
    elif mode == 'OOD_dataset':
        runner.run_OOD_dataset()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "Run Euler simulation. CLI args overwrite YAML settings, which overwrite the default values.",
        formatter_class = argparse.ArgumentDefaultsHelpFormatter
    )

    # --- Arguments ---
    parser.add_argument('mode', type = str, choices = [ 'animation', 'gen_dataset', 'fin_dataset', 'OOD_dataset' ], help = "Operation to perform.")
    parser.add_argument('--workspace', type = str, help = 'Path to the workspace directory.')
    parser.add_argument('--config', type = str, default = None, help = 'Path to an optional configuration YAML file.')
    parser.add_argument('--nx', type = int, help = 'Grid resolution.')
    parser.add_argument('--T', type = float, help = 'Total simulation time.')
    parser.add_argument('--dt', type = float, help = 'Simulation time step.')

    # --- Dataset-specific arguments ---
    parser.add_argument('--input_coeffs_path', type = str, help = 'Path to the input coefficients .npy file.')
    parser.add_argument('--final_coeffs_path', type = str, help = 'Path to save the final coefficients .npy file.')
    parser.add_argument('--start_from_row', type = int, help = 'Row index to start generation from.')
    parser.add_argument('--num_to_gen', type = int, help = "Number of samples to attempt to generate.")
    parser.add_argument('--no-cleanup', action = 'store_true', help = "Prevent deletion of raw_dataset on finalize.")

    args = parser.parse_args()

    # --- Config loading priority: Default -> YAML -> CLI ---

    # 1. Default
    config = {
        'workspace': './DATA_GEN',
        'simulation_params': {'nx': 64, 'T': 100, 'dt': 0.0005},
        'dataset_params':{
            'input_coeffs_path': 'DATA_GEN/initial_list.npy',
            'final_coeffs_path': 'DATA_GEN/coefficient_list.npy',
            'start_from_row': 0,
            'num_to_gen': 20,
            'cleanup_raw': True
        }
    }

    # 2. Update from YAML
    if args.config:
        try:
            with open(args.config, 'r') as f:
                yaml_config = yaml.safe_load(f)
                for key, value in yaml_config.items():
                    if key in config and isinstance(config[ key ], dict):
                        config[ key ].update(value)
                    else:
                        config[ key ] = value
        except (FileNotFoundError, yaml.YAMLError) as err:
            print(f"Warning: Could not load or parse config file '{args.config}'.\n{err}")

    # 3. Overwrite with command line
    config[ 'mode' ] = args.mode
    if args.workspace: config[ 'workspace' ] = args.workspace
    if args.nx: config[ 'simulation_params' ][ 'nx' ] = args.nx
    if args.T: config[ 'simulation_params' ][ 'T' ] = args.T
    if args.dt: config ['simulation_params' ][ 'dt' ] = args.dt
    if args.input_coeffs_path: config[ 'dataset_params' ][ 'input_coeffs_path' ] = args.input_coeffs_path
    if args.final_coeffs_path: config[ 'dataset_params' ][ 'final_coeffs_path' ] = args.final_coeffs_path
    if args.start_from_row is not None: config[ 'dataset_params' ][ 'start_from_row' ] = args.start_from_row
    if args.num_to_gen is not None: config[ 'dataset_params' ][ 'num_to_gen' ] = args.num_to_gen
    if args.no_cleanup: config[ 'dataset_params' ][ 'cleanup_raw' ] = False

    if config[ 'mode' ] != "OOD_dataset":
        print("--- Running with final configuration: ---")
        print(json.dumps(config, indent = 2))
    print("-----------------------------------------")

    main(config)
