# Learning the boundary-to-solution mapping of nonlinear flow PDEs.
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.15-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-ee4c2c.svg)
![Firedrake](https://img.shields.io/badge/Firedrake-2026.4.0-orange.svg)
![WandB](https://img.shields.io/badge/Weights_&_Biases-FFCC33?logo=WeightsAndBiases&logoColor=black)

> This repository is the official implementation of *Learning the boundary-to-solution mapping of
nonlinear flow PDEs*, a dissertation submitted for the degree of Master of Science in Financial Mathematics at UCL.
> Andrea Ingrassia, with the suprevision of Prof. Hao Ni (UCL) and Dr. Wei Pan (ECMWF).

The scripts in the repository are designed for training and evaluating a machine learning surrogate for the forward *boundary-to-solution* operator, mapping between Boundary Conditions (BCs) on a 2D domain, to interior solutions. Specifically, the dataset generation focuses on the two-dimensional incompressible, inviscid fluid flow fields (vorticity, velocity, streamfunction).

The repository includes:
* A configurable data generation pipeline using the [Firedrake](https://www.firedrakeproject.org/) finite element library to simulate fluid dynamics. The scripts are an adaptation of Wei Pan's scripts for [Numerically Modelling Stochastic Lie Transport in Fluid Dynamics](https://arxiv.org/abs/1801.09729), tailored to meet the specific requirements of our work.
 scripts for dataset generation (via Firedrake simulations), and for training and evaluation of the proposed machine learning models.
 * PyTorch implementations for training and evaluating the machine learning surrogate used to approximate the operator.

## Repo structure
``` 

├── DATA_GEN
│   ├── categorised _rows.txt 
│   ├── coefficient_generator.py    # Generates Fourier coefficients for boundary conditions
│   ├── config.yaml                 # Configuration file used for simulations
│   ├── euler.py                    # Defines the Euler equations solver using Firedrake
│   ├── input_generator.py          # Creates model inputs from finalized dataset
│   ├── main.py                     # Main script to run simulations and data generation
│   ├── runners.py                  # Orchestrates different simulation modes (animation, dataset, etc.)
│   └── utility.py                  # Helper functions for workspace management
├── LICENSE
├── README.md
├── requirements.txt                
├── src
│   ├── data
│   │   ├── __init__.py
│   │   └── torch_dataset.py        # PyTorch Dataset class for loading data to the model
│   ├── models
│   │   ├── __init__.py
│   │   └── fno_3d.py               # 3D Fourier Neural Operator model implementation
│   ├── utils
│   │   ├── __init__.py
│   │   ├── dataspec.py             # DataSpec object, central container for physical and dimensional properties of dataset
│   │   ├── grids.py                # Creates spatio-temporal coordinate grids that are fed into the neural network 
│   │   └── train_utils.py          # Helper functions for the training loop
│   ├── __init__.py
│   ├── eval_fwd.py                 # Script to evaluate the forward model on in-distribution test sets
│   ├── eval_fwd_OOD.py             # Script to evaluate the forward model on out-of-distribution test sets
│   ├── train_fwd.py                # Script to train the forward model (FNO)
│   └── train_fwd_sweep.py          # Hyperparameter‑sweep training script for the forward model
└── sweep_fwd.yaml                  # Configuration file used for Hyperparameter‑sweep

```

---

## Requirements
For a seamless experience, we recommend setting up a virtual environment.
The code has been tested with Python 3.15 and PyTorch 2.7.1 (CUDA 12.8).
 For Windows users, we recommend installing PyTorch with the following command:

```
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```
Alternatively, refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) for other OS/CUDA combinations.

To install Firedrake, refer to the [official Firedrake installation guide](https://www.firedrakeproject.org/install.html).

To install the remaining dependencies:
```
pip install -r requirements.txt
```

The library ```wandb``` needs to be activated. Follow [W&B Quickstart](https://docs.wandb.ai/quickstart/).

To visualise the simulations with ```.pvd```extension, [ParaView](https://www.paraview.org/) is required.

---

## Data Generation
The data generation process is managed by DATA_GEN/main.py and is divided into several steps. This workflow allows for robust, stoppable, and restartable generation of large datasets.

#### Step 1: Generation of boundary condition coefficients for the in-distribution (ID) dataset
The boundary conditions for the simulations are defined by Fourier series. These series are uniquely determined by the choice of coefficients. First, generate a pool of random coefficient sets that will be used to define these unique boundary conditions. To reproduce the results of the paper, run the script with default values, from the project root.
```
python DATA_GEN/coefficient_generator.py
```
This program will create a file named ```initial_list.npy```, containing 3000 sets of coefficients.

#### Step 2: Run simulations to generate the raw (ID) dataset
Run the Euler solver for each set of coefficients to generate the raw simulation data. This step is computationally intensive, and uses multiprocessing to accelerate the process. THe dataset can be generated in batches. 
In the case the numerical solver fails (due to violation of stability conditions), the sapmle will be skipped. However the filename will still reflect the corresponding index from the ```initial_list.npy``` file.
The ```gen_dataset```mode reads coefficients from an initial input file, and saves the raw output into a folder. Using the arguments from ```config.yaml``` results in parsing the coefficients from the file created in Step 1 and saving the simulation in ```DATA_GEN/raw_dataset```.
```
python DATA_GEN/main.py gen_dataset --config DATA_GEN/config.yaml
```

#### Step 3: Finalise ID dataset
After generating the raw data, the ```fin_dataset``` mode processes successful runs, reordering them in case some failed, and saving a new coefficient file ```coefficient_list.npy```.
```
python DATA_GEN/main.py fin_dataset --config DATA_GEN/config.yaml
```

#### Step 4: Generate OOD datasets
To generate the out-of-distribution datasets (one sample per class), run the following line
```
python DATA_GEN/main.py OOD_dataset --workspace ./DATA_GEN
```
Each sample will be saved in a folder, specifying what class of OOD test it is part of.

#### Step 5: Generate model-ready input files
The machine learning model requires the input data to be in separate files compared to the trajectory of the soluton, in order to prevent data leakage.
The ```input_generator.py``` script prepares the data. It extracts the vorticity field and streamfunction fields at time $t = 0$. The vorticity field is extracted once per dataset (it is fixed), while the streamfunction is saved for every sample.

**For the ID dataset**:
```
python DATA_GEN/input_generator.py
```

**For the OOD datasets** the program has to be run individually for each class, specificating the name of the class. We provide one example:
```
python DATA_GEN/input_generator.py --source_dir DATA_GEN/OOD_dataset/3-walls --dest_dir DATA_GEN/OOD_BC_psi_dataset/3-walls --init_vort DATA_GEN/OOD_BC_psi_dataset/3-walls/initial_vorticity.npy
```

---

## Model training

With the dataset generated and prepared, you can train the machine learning model. 
An account on [W&B](https://wandb.ai/site/) is required.
The main script for training the forward model is ```src/train_fwd.py```.
It has to be run from the project root. To train it with the same parameters used in the work, use default values, i.e. run
```
python -m src.train_fwd
```
The trained model will be saved in folder ```experiments```, while the loss plot in ```diagnostics```. The training also saves the string representation of the module hierarchy and a tabular layer-by-layer summary, with shapes and parameter counts for the model.

#### Hyperparameter tuning

To perform hyperparameter tuning, refer to [W&B sweeps](https://docs.wandb.ai/guides/sweeps/). Below we report here the two necessary commands to run a sweep with the configuration specified in the work.
```
wandb sweep sweep_fwd.yaml 
```
This will produce an output, which will show the sweep id to use (```<sweep-ID>```), replace this in 
```
python -m wandb agent  <sweep-ID>
```
to start the agent.

**IMPORTANT**: Replace ```python``` at line $30$ of the configuration file ```sweep_fwd.yaml``` with the path to your Python executable.

---

## Model evaluation
The evaluation scripts will output error metrics for the test sets in the ```diagnostics``` folder previously created. Error metrics include the $L^1$ and $L^2$ error norm, channel-wise and combined, as well as the channel-wise coefficient of determination $R^2$. 
In the same directory, the models will also save a subfolder for each sample, containing the predictions, targets, and absolute errors of both vorticity and streamfunction at each timestep.

#### In-distribution test set
To evaluate the model on the ID test set, run the ```eval_fwd.py``` script. If you used the commands described so far, run
```
python -m src.eval_fwd
```

#### Out-of-distribution test sets
To evaluate the model on the OOD test sets, the script ```eval_fwd_OOD.py``` has to be run separately for each class. The default values run it for the ```3-walls``` class. The arguments have to be specified for other classes.
For example, to evaluate on ```2-walls``` class run
```
python -m src.eval_fwd_OOD --subfolder_dir 2_walls --initial_vort_path DATA_GEN/OOD_BC_psi_dataset/2_walls/initial_vorticity.npy
```
 
---

*Please refer to the scripts and their respective argument parsers (which can be called by running the scripts followed by* ```--help```*) for more details on configurable parameters.*


## List of figures
* **Figure 3.1**: Handmade representation of the model's architecture. 
* **Figure 4.1**: Sample **3** of the in-distribution dataset. The fluid simulations at different timesteps are downloaded using ```ParaView```.
* **Figure 4.2**: Sample **8** of the in-distribution dataset. The fluid simulations at different timesteps are downloaded using ```ParaView```.
* **Figure 4.3**: Sample **1** of the in-distribution dataset. The fluid simulations at different timesteps are downloaded using ```ParaView```.
* **Figure 4.4**: Sample **0** of the in-distribution dataset. The fluid simulations at different timesteps are downloaded using ```ParaView```.
* **Figure 4.5**: Sample **40** of the in-distribution dataset. The fluid simulations at different timesteps are saved by the evaluation script automatically. For this, the model has to be trained with the command ```--normalization global```.
* **Figure 4.6**: Sample **40** of the in-distribution dataset. The fluid simulations at different timesteps are saved by the evaluation script automatically. Default parameters.
* **Figure 4.7**: Sample **666** of the in-distribution dataset. The fluid simulations at different timesteps are saved by the evaluation script automatically. Default parameters.
* **Figure 4.8**: Sample **104** of the in-distribution dataset. The fluid simulations at different timesteps are saved by the evaluation script automatically. Default parameters.
* **Figure 4.9**: **3-walls** OOD sample. Found in subfolder with the same name, in the ```diagnostics``` folder, when running ```eval_fwd_OOD.py``` for the specific OOD class.
* **Figure 4.10**: **2-walls** OOD sample. Found in subfolder with the same name, in the ```diagnostics``` folder, when running ```eval_fwd_OOD.py``` for the specific OOD class.
* **Figure 4.11**: **no_forcing-no_damping** OOD sample. Found in subfolder with the same name, in the ```diagnostics``` folder, when running ```eval_fwd_OOD.py``` for the specific OOD class.
* **Figure B.3**: Training and validation loss plot. Saved from [W&B](https://wandb.ai/site/) UI after training.
* **Figure B.4**: Best validation loss versus runtime. Saved from [W&B](https://wandb.ai/site/) UI, sweep section.
* **Figure B.5**: Best validation loss versus timestamp. Saved from [W&B](https://wandb.ai/site/) UI, sweep section.
* **Figure B.6**: Hyperparameter landscape via parallel coordinates. Saved from [W&B](https://wandb.ai/site/) UI, sweep section.