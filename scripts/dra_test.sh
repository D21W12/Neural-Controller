#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --mem=28GB
#SBATCH --time=5:0:0

user_dir=/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman
src_dir="$user_dir"/Neural-Controller
python_file="$src_dir"/run_agent.py

UV_INSTALL_DIR="$user_dir"/uv
uv_bin="$uv_dir"/uv

# Note that I've changed the options for the index_dir in the source code of the evalution py file, so that
# we can pass our own index file.
index_dir=/vol/csedu-nobackup/course/I00041_informationretrieval/users/daanwichmann/phase1/indices
corpus_path=/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl

# Change the huggingface cache location (because my home directory is as full :( ).
export HF_HOME="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/huggingface"
export HF_HUB_CACHE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/huggingface/hub"
export HF_DATASETS_CACHE="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/huggingface/datasets"
export UV_CACHE_DIR="/vol/csedu-nobackup/course/I00041_informationretrieval/users/ellakemperman/.cache/uv"


if [ ! -d "$uv_dir" ]; then
  echo "Installing uv..."
  mkdir $uv_dir
  wget -qO- https://astral.sh/uv/install.sh | sh
fi

echo "Setting up venv via uv..."
cd "$src_dir"
uv sync

echo "Downloading vllm..."
uv pip install vllm --torch-backend=auto

echo "Running scripts..."
python "$python_file" \
  "Which magazine was started first Arthur's Magazine or First for Women?" \
  --index_path "$index_dir" \
  --corpus_path "$corpus_path" \
  --model "Qwen Whatever" \
  --device "cuda:0" \
  --max_steps 100 \
  --tensor_parallel_size 2 \
