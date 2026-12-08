#!/bin/bash
# Vision RL training (train.py --task vision) on every GPU of one node, with the debug UI.
#
#   cd $SCRATCH/icarus_vision_runs && sbatch $WORK/icarus/icarus/mjwarp/train_vision.slurm
#   RESUME_FROM_DIR=<run dir> sbatch ...   # continue from that run's newest model_*.pt
#   sbatch -p amd-rtx ...                  # 8 GPUs per node (Texas Robotics queue)
#
# Needs: the mjwarp venv + $SCRATCH/icarus_ml_env (distress_tests/tools/env.sh), the people library
# ($SCRATCH/icarus_humans/people, from distress_tests/tools/build_people.py), and innate-os's
# mars_sim_driver (copied to $WORK/icarus_deps/innate-os; the repo's innate-os is the robot's).
# The debug UI's address and token are written to <runs>/debug_ui_address and debug_ui_token.
#SBATCH -J icarus_vision
#SBATCH -p rtx-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00
#SBATCH -o icarus_vision.%j.out
#SBATCH -e icarus_vision.%j.out

set -eo pipefail
REPO=/work2/10577/tanay24/stampede3/icarus/icarus
DEPS=/work2/10577/tanay24/stampede3/icarus_deps
RUNS=${RUNS:-$SCRATCH/icarus_vision_runs}
source "$REPO/../distress_tests/tools/env.sh"
export PYTHONPATH="$PYTHONPATH:$REPO/mjwarp:$DEPS/innate-os/ros2_ws/src/mars_bot/mars_sim_driver"
export ICARUS_REAL_CAPTURES="$REPO/../distress_tests/data"
mkdir -p "$RUNS"

NGPU=$(nvidia-smi -L | wc -l)
echo "node $(hostname) gpus $NGPU job $SLURM_JOB_ID"

python "$REPO/mjwarp/debug_ui/server.py" --root "$RUNS" --port 8890 > "$RUNS/debug_ui.$SLURM_JOB_ID.log" 2>&1 &
UI_PID=$!
trap 'kill $UI_PID 2>/dev/null || true' EXIT

RESUME_ARG=()
if [[ -n "${RESUME_FROM_DIR:-}" ]]; then
    CKPT=$(python -c "import sys,pathlib; c=sorted(pathlib.Path(sys.argv[1]).glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1])); print(c[-1] if c else '')" "$RESUME_FROM_DIR")
    if [[ -n "$CKPT" ]]; then
        echo "resuming from $CKPT"
        RESUME_ARG=(--resume "$CKPT")
    fi
fi

cd "$REPO/mjwarp"
torchrun --standalone --nproc_per_node="$NGPU" train.py --task vision \
    --num-envs "${ENVS:-512}" --max-iterations "${ITERS:-4000}" --log-dir "$RUNS" "${RESUME_ARG[@]}"
