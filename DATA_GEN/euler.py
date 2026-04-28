# Script adapted from Wei Pan's code for https://arxiv.org/abs/1801.09729

import math
import numpy as np
from firedrake import *
from firedrake.output import VTKFile
import time



class EulerFemParams(object):
    """ 
    Firedrake finite element parameters. 
    """
    def __init__(self, dt, msh):
        self.Vdg = FunctionSpace(msh, "DG", 1)
        self.Vcg = FunctionSpace(msh, "CG", 1)
        self.Vu = VectorFunctionSpace(msh, "DG", 1)
        self.x = SpatialCoordinate(msh)
        self.dt = dt
        self.facet_normal = FacetNormal(msh)



class EulerModelParams(object):
    """ 
    2D Euler model parameters. 
    """
    def __init__(self, fem_params, t, coefficients = None, is_for_dataset = 0, bc_type = 'default', damping_rate = 0.02): 
        x = SpatialCoordinate(fem_params.Vcg.mesh())

        if is_for_dataset: # Read the coefficients for the BC from file
            # Unpack coefficients and build the boundary expression
            alpha_0 = coefficients[ 0 ]
            boundary_expr = alpha_0

            max_wavenumber = int(((len(coefficients) - 1) / 3)**0.5) # Recover the max_wavenumber used for the coefficients

            def idx(n: int, k: int) -> int:
                return 1 + 3 * ((n - 1) * max_wavenumber + (k - 1))

            for n in range(1, max_wavenumber + 1):
                for k in range(1, max_wavenumber + 1):
                    alpha_nk, beta_nk, gamma_nk = coefficients[ idx(n, k) : idx(n, k) + 3 ]
                    boundary_expr += (
                        alpha_nk * cos(2 * n * math.pi * x[ 0 ]) * cos(2 * k * math.pi * x[ 1 ]) + 
                        beta_nk * cos(2 * n * math.pi * x[ 0 ]) * sin(2 * k * math.pi * x[ 1 ]) +
                        gamma_nk * sin(2 * n * math.pi * x[ 0 ]) * cos(2 * k * math.pi * x[ 1 ])
                    ) # sin()sin() always 0 on boundary of unit square
        
            boundary_cond = Function(fem_params.Vcg)
            boundary_cond.interpolate(boundary_expr)

            self.bcs = DirichletBC(fem_params.Vcg, boundary_cond, 'on_boundary') 

        elif bc_type == "3-walls":
            # 0 on top (4), right (2) and bottom (3) walls.
            boundary_cond_left = Function(fem_params.Vcg)
            # boundary_cond_left.interpolate(0.1 * cos(2 * math.pi * x[ 1 ]))
            boundary_cond_left.interpolate(0.001 * sin(2 * pi * x[ 1 ]))

            self.bcs = [
                DirichletBC(fem_params.Vcg, 0.0, (4, 2, 3)),
                DirichletBC(fem_params.Vcg, boundary_cond_left, 1)
            ]

        elif bc_type == "2-walls":
            # 0 on top (4) and right (2)
            boundary_cond_left = Function(fem_params.Vcg)
            # boundary_cond_left.interpolate(0.1 * cos(2 * math.pi * x[ 1 ]))
            boundary_cond_left.interpolate(0.001 *sin(2 * pi * x[ 1 ]))
            boundary_cond_bottom = Function(fem_params.Vcg)
            #boundary_cond_bottom.interpolate(0.1 * cos(2 * math.pi * x[ 0 ]))
            boundary_cond_bottom.interpolate(0.001 *sin(2 * pi * x[ 0 ]))

            self.bcs = [
                DirichletBC(fem_params.Vcg, 0.0, (2, 4)),
                DirichletBC(fem_params.Vcg, boundary_cond_left, 1),
                DirichletBC(fem_params.Vcg, boundary_cond_bottom, 3)
            ]

        else: # 'default' case for animation and standard OOD runs
            self.bcs = DirichletBC(fem_params.Vcg, 0.0, 'on_boundary') 
                            
        self.time_length = t
        self.r = Constant(damping_rate)   # r in (forcing(x) - r * q(t, x)); forcing(x) is set below
        


class EulerParams(object):
    """ 
    Wrapper class for EulerModelParams and EulerFemParams.
    """
    def __init__(self, t, dt, msh, coefficients = None, is_for_dataset = 0, bc_type = 'default', damping_rate = 0.02, forcing_expr = None):
        self.euler_fem_params = EulerFemParams(dt, msh)
        self.euler_model_params = EulerModelParams(self.euler_fem_params, t, coefficients, is_for_dataset, bc_type, damping_rate)
        self.initial_cond = Function(self.euler_fem_params.Vdg)
        self.forcing_expr = forcing_expr

        x = SpatialCoordinate(self.euler_fem_params.Vdg.mesh())

        # INITIAL CONDITION: q(0, x)
        self.initial_cond.interpolate(sin(8.0 * math.pi * x[ 0 ]) * sin(8.0 * math.pi * x[ 1 ]) +
                                      0.4 * cos(6.0 * math.pi * x[ 0 ]) * cos(6.0 * math.pi * x[ 1 ])+
                                      0.3 * cos(10.0 * math.pi * x[ 0 ]) * cos(4.0 * math.pi * x[ 1 ]) +
                                      0.02 * sin(2.0 * math.pi * x[ 1 ]) + 0.02 * sin(2.0 * math.pi * x[ 0 ]))


   
class EulerSolver(object):
    """
    Solves the 2D Euler equations and handles data output for visualization and ML datasets.
    """
    def __init__(self, euler_params):
        self.gradperp = lambda _u : as_vector((-_u.dx(1), _u.dx(0)))

        self.fem_params = euler_params.euler_fem_params
        self.model_params = euler_params.euler_model_params

        self.time_length = self.model_params.time_length
        self.initial_cond = euler_params.initial_cond  # sets q(0, x)

        self.Vdg = self.fem_params.Vdg
        self.Vcg = self.fem_params.Vcg
        self.Vu = self.fem_params.Vu

        self.q1 = Function(self.Vdg)
        self.psi0 = Function(self.Vcg) 
        self.Dt = self.fem_params.dt

        # --- Setup Variational Problems ---
        self.psi_solver, self.q_solver = self._setup_solvers(self.fem_params, self.model_params, euler_params.forcing_expr)

    
    def _setup_solvers(self, fem_params, model_params, forcing_expr = None):
        """
        Initialises and returns variational problem solvers.
        """
        dt = Constant(self.Dt)

        # --- Elliptic equation problem for the streamfunction ---
        psi, phi = TrialFunction(self.Vcg), TestFunction(self.Vcg)

        Apsi = (inner(grad(psi), grad(phi))) * dx
        Lpsi = -self.q1 * phi * dx

        psi_problem = LinearVariationalProblem(Apsi, Lpsi, self.psi0, model_params.bcs)
        psi_solver = LinearVariationalSolver(psi_problem, solver_parameters = {
            'ksp_type': 'preonly',
            'pc_type': 'lu',
            'pc_sub_type': 'ilu'
        })

        # --- Advection equation problem for vorticity ---
        q, p = TrialFunction(self.Vdg), TestFunction(self.Vdg)

        # For upwinding, we'll need a representation of the normal to a facet,
        # and a way of selecting the upwind side::
        un = 0.5 * (dot(self.gradperp(self.psi0), fem_params.facet_normal) +
                    abs(dot(self.gradperp(self.psi0), fem_params.facet_normal)))
        
        forcing = Function(self.Vdg)
        x = SpatialCoordinate(fem_params.Vdg.mesh())
        if forcing_expr == None:
            forcing.interpolate(0.01 * sin(7.0 * math.pi * x[ 0 ]))      # FORCING term
        else:
            forcing.interpolate(Constant(0.0))

        a_mass = p * q * dx
        a_int = (dot(grad(p), -self.gradperp(self.psi0) * q) - p * (forcing - q * model_params.r)) * dx
        a_flux = (dot(jump(p), un('+') * q('+') - un('-') * q('-'))) * dS # DG related term, this does not exist in the CG version
        arhs = a_mass - dt * (a_int + a_flux)

        self.dq1 = Function(self.Vdg)

        q_problem = LinearVariationalProblem(a_mass, action(arhs, self.q1), self.dq1) 
        q_solver = LinearVariationalSolver(q_problem, solver_parameters = {
            'ksp_type': 'preonly',
            'pc_type': 'bjacobi',
            'sub_pc_type': 'ilu'
        })

        return psi_solver, q_solver
    

    def _setup_dataset_storage(self):
        """
        Prepares grids and data structures for storing ML dataset samples.
        """
        mesh_coords = self.Vdg.mesh().coordinates.dat.data_ro
        xs = np.unique(mesh_coords[ :, 0 ])
        ys = np.unique(mesh_coords[ :, 1 ])

        # Define a single grid of points at cell centers for sampling both fields
        x_cent = (xs[ : -1 ] + xs[ 1 :] ) / 2
        y_cent = (ys[: -1 ] + ys[ 1 : ]) / 2
        X_grid, Y_grid = np.meshgrid(x_cent, y_cent)
        
        storage = {
            "grid_points": np.column_stack([ X_grid.ravel(), Y_grid.ravel() ]),
            "vorticity_data": [ ],
            "streamfunction_data": [ ]
        }
        return storage
    

    def _sample_and_store_ml_data(self, q_func, psi_func, storage):
        """
        Samples the functions on the predefined grid and stores the data.
        """
        grid_points = storage[ "grid_points" ]

        # Sample vorticity (q) --> 1D array
        vort_values = np.array([ q_func.at(p) for p in grid_points ])
        storage[ "vorticity_data" ].append(vort_values)

        # Sample streamfunction (psi)
        psi_values = np.array([ psi_func.at(p) for p in grid_points ])
        storage[ "streamfunction_data" ].append(psi_values)



    def solve(self, dump_freq, output_name, mode = 'animation', monitor = None):    
        """
        Main solver loop.
        """
        q0 = Function(self.Vdg)
        q0.assign(self.initial_cond)

        self.q1.assign(q0)
        self.psi_solver.solve()

        pvd_file, v = None, None
        ml_storage = None

        simulation_failed = False
        t, t_dump = 0., 0

        # --- Mode animation or dataset ---
        if mode in ('animation', 'gen_dataset'):         
            q0.rename("Vorticity")
            self.psi0.rename("Streamfunction")
            v = Function(self.Vu, name = "Velocity")
            v.project(self.gradperp(self.psi0))
            
            pvd_file = VTKFile(output_name + ".pvd")
            pvd_file.write(q0, self.psi0, v, time = 0.0)
        
        # --- Mode dataset ---
        if mode == 'gen_dataset':
            ml_storage = self._setup_dataset_storage()
            self._sample_and_store_ml_data(q0, self.psi0, ml_storage)
        
        if mode == 'animation':
            start_time = time.time()

        # --- Time stepping loop ---
        while t < (self.time_length - self.Dt / 2):

            # Compute the streamfunction for the known value of q0
            self.q1.assign(q0)
            self.psi_solver.solve()
            self.q_solver.solve()

            # Find intermediate solution q^(1)
            self.q1.assign(self.dq1)
            self.psi_solver.solve()
            self.q_solver.solve()
            
            # Find intermediate solution q^(2)
            self.q1.assign(0.75 * q0 + 0.25 * self.dq1)
            self.psi_solver.solve()
            self.q_solver.solve()

            # Find new solution q^(n+1)
            q0.assign(q0 / 3.0 + 2.0 * self.dq1 / 3.0)

            # --- NaN check ---
            if np.isnan(q0.dat.data_ro).any():
                print(f"[ERROR] NaNs detected during simulation of {output_name}. Aborting.")
                simulation_failed = True
                break

            t += self.Dt
            t_dump += 1
            if t_dump == dump_freq:
                t_dump -= dump_freq
                _t = round(t, 4)

                if pvd_file:
                    v.project(self.gradperp(self.psi0))
                    pvd_file.write(q0, self.psi0, v, time = _t)

                if ml_storage is not None:
                    self._sample_and_store_ml_data(q0, self.psi0, ml_storage)

                if  mode == 'animation' and _t % 20 == 0:
                    print('t = ', _t)
            
        if mode == 'animation':
            print("----%s seconds------" % (time.time() - start_time))

        # --- Finalisation ---
        if not simulation_failed:
            if mode == 'gen_dataset':
                np.savez_compressed(
                    f"{output_name}.npz",
                    vorticity = np.array(ml_storage[ "vorticity_data" ]),
                    streamfunction = np.array(ml_storage[ "streamfunction_data" ])
                )

        # Return True on success, False on failure
        return not simulation_failed

