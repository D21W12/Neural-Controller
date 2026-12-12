#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --mem=24GB
#SBATCH --time=3:0:0

user_dir=/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman
src_dir="$user_dir"/Neural-Controller
python_file="$src_dir"/ernie/run_agent.py
download_dir="$user_dir"/hf_cache

UV_INSTALL_DIR="$user_dir"/uv
uv_bin="$UV_INSTALL_DIR"/uv

output=/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/Neural-Controller/data/dra_controller_eval.csv

controller_checkpoint_path=/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/Neural-Controller/data/checkpoint/controller-bestestest.pt
optimizer_checkpoint_path=/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/Neural-Controller/data/checkpoint/optimizer-bestestest.pt

# Note that I've changed the options for the index_dir in the source code of the evalution py file, so that
# we can pass our own index file.
index_dir=/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/Neural-Controller/data/index/bge/
corpus_path=/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/Neural-Controller/data/corpus/partial.json

# Change the huggingface cache location (because my home directory is as full :( ).
export HF_HOME="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/huggingface"
export HF_HUB_CACHE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/huggingface/hub"
export HF_DATASETS_CACHE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/huggingface/datasets"
export UV_CACHE_DIR="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/uv"


if [ ! -d "$UV_INSTALL_DIR" ]; then
  echo "Installing uv..."
  mkdir "$UV_INSTALL_DIR"
  wget -qO- https://astral.sh/uv/install.sh | sh
fi

source $HOME/.local/bin/env

echo "Setting up venv via uv..."
cd "$src_dir"
#uv sync

echo "Downloading vllm..."
#uv pip install vllm --torch-backend=auto

echo "Running scripts..."
uv run python -m ernie.evaluation \
  --checkpoint_controller "$controller_checkpoint_path" \
  --output "$output" \
  --subset_size 100 \
  --index_path "$index_dir" \
  --corpus_path "$corpus_path" \
  --model "Qwen/Qwen2.5-7B-Instruct-AWQ" \
  --device_controller "cuda:0" \
  --max_steps 100 \
  --tensor_parallel_size 2 \
  --download_dir "$download_dir"
