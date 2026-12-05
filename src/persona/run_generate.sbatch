#!/bin/bash
# 페르소나 대답 생성을 GPU 노드에서 돌린다.
# 실행(저장소 폴더에서): sbatch src/persona/run_generate.sbatch
# 다른 모델:            sbatch src/persona/run_generate.sbatch --model Qwen/Qwen2.5-7B-Instruct
#SBATCH --job-name=persona-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/persona/logs/%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
/opt/conda/envs/cot_llm313/bin/python -m src.persona.generate "$@"
