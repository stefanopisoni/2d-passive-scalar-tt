#!/usr/bin/env bash
#SBATCH --job-name=pscalar_gonogo
#SBATCH --account=tii
#SBATCH --partition=sim
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=5-00:00:00
#SBATCH --output=/nfs/users/stefano.pisoni/pscalar_runs/slurm-%x-%A_%a.out
#SBATCH --error=/nfs/users/stefano.pisoni/pscalar_runs/slurm-%x-%A_%a.err

# Three go/no-go tests, by static compression or dense runs only.
#
#   sbatch --array=1-6 submit_gonogo.slurm ts           # time step: SSPRK3 and CN
#   sbatch --array=1-4 submit_gonogo.slurm rr_spin      # Kraichnan at 1024^2, 2048^2
#   sbatch --array=1-8 submit_gonogo.slurm rr_prod      # stationary snapshots, 256^2-2048^2
#   sbatch --array=1-8 --cpus-per-task=4 --mem=32G submit_gonogo.slurm rr_comp
#   sbatch --array=1-4 --cpus-per-task=4 --mem=48G submit_gonogo.slurm vc
#   sbatch --array=1-4 submit_gonogo.slurm smoke        # minutes, before the above
#   sbatch --array=1-6 --mem=48G submit_gonogo.slurm cost  # substep wall time, 1024^2-4096^2
#   sbatch --array=7 --time=30 submit_gonogo.slurm cost    # its smoke test at 256^2
#   sbatch --time=30 --mem=8G submit_gonogo.slurm plot  # figures_gonogo/, any time
#
# ts       timestep_test.py: Kraichnan 256^2 and 512^2 (xi = 2, 4/3) from the
#          stationary fields, T = 10; decaying cellular flow 256^2 and 512^2, T = 8.
# rr_spin  rank_resolution.py upsample of the stationary 512^2 field, then
#          run_kraichnan.py --dense, T = 10, saving the spun-up field.
# rr_prod  run_kraichnan.py --dense from the stationary field, T = 6, 4 snapshots.
# rr_comp  rank_resolution.py compress of those snapshots.
# vc       velocity_compression.py: DNS psi, u, omega at 512^2 and 1024^2 with the
#          DNS scalar; the scalar alone at 2048^2 and 4096^2 (the 4096^2 velocity
#          is on the data drive and not yet on the cluster).

set -euo pipefail

readonly FAMILY=$1
readonly REPO=/nfs/users/stefano.pisoni/2d-passive-scalar-tt
readonly ENVDIR=/nfs/users/stefano.pisoni/.venvs/pscalar
readonly RUN_ROOT=/nfs/users/stefano.pisoni/pscalar_runs
readonly SPIN="${RUN_ROOT}/results/kraichnan/spin"
readonly DNS="${RUN_ROOT}/dns"
readonly SMOKE="${RUN_ROOT}/smoke_gonogo"

THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=${THREADS} OPENBLAS_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS}
export NUMEXPR_NUM_THREADS=${THREADS} PSCALAR_THREADS=${THREADS}
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${RUN_ROOT}/matplotlib-cache"
export NUMBA_CACHE_DIR="${RUN_ROOT}/numba-cache"
mkdir -p "${MPLCONFIGDIR}" "${NUMBA_CACHE_DIR}" "${SPIN}"

readonly XI43=1.3333333333333333
PY="${ENVDIR}/bin/python"
cd "${REPO}/time_evolution"
TASK=${SLURM_ARRAY_TASK_ID:-1}

printf 'job=%s_%s host=%s commit=%s family=%s threads=%s started=%s\n' \
    "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}" "${TASK}" "$(hostname)" \
    "$(git -C "${REPO}" rev-parse --short HEAD)" "${FAMILY}" "${THREADS}" \
    "$(date --iso-8601=seconds)"

xi_of() { [[ "$1" == 2 ]] && echo 2 || echo "${XI43}"; }
run() { srun --ntasks=1 --cpus-per-task="${THREADS}" "${PY}" "$@"; }

case "${FAMILY}" in
ts)
    export PSCALAR_RESULTS="${RUN_ROOT}/results"
    CASES=( "kraichnan 8 2" "kraichnan 8 43" "kraichnan 9 2" "kraichnan 9 43"
            "cellular 8 -" "cellular 9 -" )
    read -r FLOW L XT <<< "${CASES[$((TASK - 1))]}"
    if [[ "${FLOW}" == kraichnan ]]; then
        run timestep_test.py kraichnan --L "${L}" --xi "$(xi_of "${XT}")" --T 10 \
            --init "${SPIN}/spin_L${L}_xi${XT}.npy" --label "TSK${L}_xi${XT}"
    else
        # sample every 0.5 so CN can reach C ~ 20 (a step never spans two samples)
        run timestep_test.py cellular --L "${L}" --T 8 --dt-sample 0.5 --label "TSC${L}"
    fi
    ;;
rr_spin)
    export PSCALAR_RESULTS="${RUN_ROOT}/results/kraichnan"
    CASES=( "10 2" "10 43" "11 2" "11 43" )
    read -r L XT <<< "${CASES[$((TASK - 1))]}"
    run rank_resolution.py upsample --src "${SPIN}/spin_L9_xi${XT}.npy" --L "${L}" \
        --out "${SPIN}/up_L${L}_xi${XT}.npy"
    run run_kraichnan.py --L "${L}" --xi "$(xi_of "${XT}")" --dense --T 10 --seed 11 \
        --init "${SPIN}/up_L${L}_xi${XT}.npy" --save-final "${SPIN}/spin_L${L}_xi${XT}.npy" \
        --samples 10 --snaps 2 --spec-every 0 --label "RRS${L}_xi${XT}"
    ;;
rr_prod)
    export PSCALAR_RESULTS="${RUN_ROOT}/results/kraichnan"
    CASES=( "8 2" "8 43" "9 2" "9 43" "10 2" "10 43" "11 2" "11 43" )
    read -r L XT <<< "${CASES[$((TASK - 1))]}"
    run run_kraichnan.py --L "${L}" --xi "$(xi_of "${XT}")" --dense --T 6 --seed 12 \
        --init "${SPIN}/spin_L${L}_xi${XT}.npy" --samples 6 --snaps 4 --spec-every 0 \
        --label "RR${L}_xi${XT}_prod"
    ;;
rr_comp)
    export PSCALAR_RESULTS="${RUN_ROOT}/results"
    CASES=( "8 2" "8 43" "9 2" "9 43" "10 2" "10 43" "11 2" "11 43" )
    read -r L XT <<< "${CASES[$((TASK - 1))]}"
    run rank_resolution.py compress \
        --run "${RUN_ROOT}/results/kraichnan/decay_RR${L}_xi${XT}_prod.npz" \
        --L "${L}" --xi "$(xi_of "${XT}")" --label "RR${L}_xi${XT}"
    ;;
vc)
    export PSCALAR_RESULTS="${RUN_ROOT}/results"
    CASES=( "9 psi" "10 psi" "11 -" "12 -" )
    read -r L PSI <<< "${CASES[$((TASK - 1))]}"
    ARGS=(--L "${L}" --theta "${DNS}/theta.00059" --label "VC${L}")
    [[ "${PSI}" == psi ]] && ARGS+=(--psi "${RUN_ROOT}/results/psi_dns_L${L}.npy")
    run velocity_compression.py "${ARGS[@]}"
    ;;
cost)
    export PSCALAR_RESULTS="${RUN_ROOT}/results"
    CASES=( "10 0" "10 10" "11 0" "11 10" "12 0" "12 10" "8 0" )
    read -r L N <<< "${CASES[$((TASK - 1))]}"
    SRC="${SPIN}/spin_L$(( L < 11 ? L : 11 ))_xi43.npy"
    CHIS=()
    [[ "${L}" == 8 ]] && CHIS=(--chis 16 32 --stop 60)    # smoke test
    run step_cost.py --L "${L}" --N "${N}" --init "${SRC}" ${CHIS[@]+"${CHIS[@]}"} --label "L${L}_N${N}"
    ;;
plot)
    export PSCALAR_RESULTS="${RUN_ROOT}/results" PSCALAR_FIGS="${RUN_ROOT}/figures_gonogo"
    run plot_gonogo.py
    ;;
smoke)
    export PSCALAR_RESULTS="${SMOKE}"
    mkdir -p "${SMOKE}"
    case "${TASK}" in
    1)  run timestep_test.py kraichnan --L 8 --xi 2 --T 0.25 --samples 4 \
            --init "${SPIN}/spin_L8_xi2.npy" --label smokeK8_xi2
        run timestep_test.py kraichnan --L 9 --xi "${XI43}" --T 0.03 --samples 2 \
            --init "${SPIN}/spin_L9_xi43.npy" --label smokeK9_xi43 ;;
    2)  run timestep_test.py cellular --L 8 --T 0.5 --samples 2 --label smokeC8 ;;
    3)  run rank_resolution.py upsample --src "${SPIN}/spin_L9_xi2.npy" --L 10 \
            --out "${SMOKE}/up_L10_xi2.npy"
        run run_kraichnan.py --L 10 --xi 2 --dense --T 0.0625 --seed 11 \
            --init "${SMOKE}/up_L10_xi2.npy" --samples 2 --snaps 2 --spec-every 0 \
            --label smokeRR10
        run run_kraichnan.py --L 8 --xi 2 --dense --T 0.25 --seed 12 \
            --init "${SPIN}/spin_L8_xi2.npy" --samples 2 --snaps 2 --spec-every 0 \
            --label smokeRR8
        run rank_resolution.py compress --run "${SMOKE}/decay_smokeRR8.npz" \
            --L 8 --xi 2 --snaps 1 --label smokeRR8 ;;
    4)  run velocity_compression.py --L 9 --psi "${RUN_ROOT}/results/psi_dns_L9.npy" \
            --theta "${DNS}/theta.00059" --rho-max 0.03 --label smokeVC9 ;;
    esac
    ;;
*)
    echo "unknown family ${FAMILY}" >&2; exit 2 ;;
esac

printf 'finished=%s\n' "$(date --iso-8601=seconds)"
