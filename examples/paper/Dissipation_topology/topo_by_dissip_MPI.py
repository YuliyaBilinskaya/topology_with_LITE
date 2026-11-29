import os

from parser_topo_by_dissip import parse_args, build_run_configs
from marker_functions import calc_marker_state, calc_opdm_from_rho
from mpi4py import MPI


def configure_threads(num_threads: int):
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_threads)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)


args = parse_args()
configure_threads(args.threads)

import numpy as np
import local_information as li


def run_simulation(cfg, rank=0):
    script_dir = os.path.dirname(os.path.abspath(__file__))

    J_values = [cfg.J for _ in range(cfg.L)]
    h_values = [cfg.h for _ in range(cfg.L)]
    hamiltonian_couplings = [["xx", J_values], ['z', h_values]]

    list_dis = [cfg.dissipation for _ in range(cfg.L)]
    jump_couplings = [["tbd", list_dis]]

    setup_lindbladian = li.operators.Lindbladian(
        cfg.max_l, hamiltonian_couplings, jump_couplings
    )

    def build_initial_state(cfg):
        if cfg.initial_state == "triv_mixed":
            prob_up = 1.0 - cfg.epsilon
            rho_site = np.array([[prob_up, 0.0], [0.0, 1.0 - prob_up]], dtype=np.complex128)
            mixed_block = np.kron(rho_site, rho_site)
            bulk = [mixed_block for _ in range(cfg.L // 2)]

        elif cfg.initial_state == "Neel_mixed":
            rho_up = np.array([[1.0 - cfg.epsilon, 0.0], [0.0, cfg.epsilon]], dtype=np.complex128)
            rho_down = np.array([[cfg.epsilon, 0.0], [0.0, 1.0 - cfg.epsilon]], dtype=np.complex128)
            mixed_block_A = np.kron(rho_up, rho_down)
            mixed_block_B = np.kron(rho_down, rho_up)
            bulk = [mixed_block_A if i % 2 == 0 else mixed_block_B for i in range(cfg.L // 2)]

        else:
            raise ValueError(f"Unknown initial_state: {cfg.initial_state}")


        return li.State.build_finite(bulk, 1)

    initial_state = build_initial_state(cfg)

    checkpoint_folder = os.path.join(
        script_dir,
        cfg.output_root,
        (
            f"xx_diss={cfg.dissipation}_J={cfg.J}_h={cfg.h}_L={cfg.L}"
            f"_lmin={cfg.min_l}_lmax={cfg.max_l}"
            f"_init={cfg.initial_state}"
            f"_dt={cfg.step_size}"
        ),
    )

    def local_marker(rho_dict):
        marker_dict = li.LatticeDict()
        for key, many_body_rho in rho_dict.items():
            L_loc = int(np.log2(len(many_body_rho)))
            marker = np.real_if_close(
                calc_marker_state(many_body_rho, L_loc, flatten=False)
            )
            marker_dict[key] = np.asarray(marker, dtype=float)
        return marker_dict

    def on_site_density(rho_dict):
        density_dict = li.LatticeDict()
        for key, many_body_rho in rho_dict.items():
            opdm = calc_opdm_from_rho(many_body_rho)
            L_loc = opdm.shape[0] // 2
            occupations = np.real_if_close(np.diag(opdm[:L_loc, :L_loc]))
            density_dict[key] = np.asarray(occupations, dtype=float)
        return density_dict

    data_config = li.DataConfig(
        info_lattice=True,
        density_matrix=True,
        density_matrix_fix_l=1,
        observables=[local_marker],
    )

    data = li.DataContainer(config=data_config)

    config = li.config.TimeEvolutionConfig(
        save_checkpoint=True,
        checkpoint_folder=checkpoint_folder,
        min_l=cfg.min_l,
        max_l=cfg.max_l,
        shift=cfg.shift,
        measure_stride=args.measure_stride,
        runge_kutta_config=li.config.RungeKuttaConfig(
            step_size=cfg.step_size,
            adaptive_step=not args.fixed_step,
            petz_smoothing_delta=cfg.petz_smoothing_delta,
        ),
        minimization_config=li.config.MinimizationConfig(
            minimization_threshold=cfg.minimization_threshold,
        ),
    )

    system = li.OpenSystem(
        initial_state,
        setup_lindbladian,
        config=config,
        data=data,
    )

    system.measure()

    for i in range(cfg.steps):
        system.evolve(max_evolution_time=cfg.evolve_time, final_time=True)
        if rank == 0:
            print(f"finished cycle {i + 1} of {cfg.steps}")
        system.solver.step_size = cfg.step_size


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    configs = build_run_configs(args)

    for cfg in configs:
        if rank == 0:
            print(
                f"Running config: L={cfg.L}, dissipation={cfg.dissipation}, "
                f"J={cfg.J}, min_l={cfg.min_l}, max_l={cfg.max_l}, "
                f"initial_state={cfg.initial_state}"
            )
        run_simulation(cfg, rank=rank)
        comm.Barrier()


if __name__ == "__main__":
    main()