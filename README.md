# STP: Efficient and Stable Reinforcement Learning for Diffusion Language Models

This repository contains the official implementation of the paper [Efficient and Stable Reinforcement Learning for Diffusion Language Models](https://arxiv.org/abs/2602.08905).

STP stands for **Spatio-Temporal Pruning**. It improves reinforcement learning for diffusion language models by reducing redundancy in both the exploration space and the late-stage refinement process. In short, STP aims to make RL training for dLLMs **more efficient** and **more stable**.

## Highlights

- **Spatial pruning** constrains exploration with static priors.
- **Temporal pruning** skips redundant late-stage refinement steps.
- The method reduces the variance of log-likelihood estimation and improves policy update stability.
- The codebase includes STP, SPG, and Diffu-GRPO trainer implementations for comparison and ablation.

## Repository Layout

- `stp/`: core training code, trainer implementations, reward functions, and data utilities.
- `eval/`: generation and accuracy evaluation scripts.
- `dataset/`: benchmark data and converted semi-offline datasets.
- `scripts/`: runnable experiment scripts for STP, D1-style baselines, and mixed variants.
- `logs/` and `save_dir/`: default locations for logs, checkpoints, and run outputs.

## Environment Setup

Create the environment from the provided Conda file:

```bash
conda env create -f env.yml
conda activate stp
```

The training scripts expect a Hugging Face model checkpoint, such as `LLaDA-8B-Instruct` or another compatible local checkpoint. Update the `MODEL_PATH` field in the launch script you want to use.

## Data

The main tasks supported by the training scripts are:

- `math`
- `gsm8k`
- `countdown`

The repository also provides additional datasets and splits for Sudoku experiments.

For semi-offline training, the scripts use converted generation files such as:

- `dataset/llada_math_generations_7500_converted.jsonl`
- `dataset/llada_gsm8k_generations_7473_converted.jsonl`
- `dataset/llada_countdown_generation_converted.jsonl`

If you want to use your own data, follow the input format expected by the loaders in `stp/data_utils.py` and `stp/maskd_data_utils.py`.

## Training

The main training entrypoint is `stp/diffu_grpo_train.py`. It reads configuration through `TrlParser` and supports three trainer modes:

- `diffu_grpo`
- `spg`
- `stp`

For the main STP runs, start from the shell scripts under `scripts/stp/` and edit the model path before launching. Example:

```bash
bash scripts/stp/clean_run_math_num_t3_with_stp_gama0.05_tcutoff0.05.sh
```

Equivalent scripts are provided for `gsm8k` and `countdown`.

Useful environment variables supported by the launch scripts:

- `GPU_IDS`: restrict training to a subset of GPUs.
- `NUM_ITER`: override the number of training iterations.
- `PER_DEVICE_TRAIN_BATCH_SIZE`: override per-device batch size.
- `GRADIENT_ACCUMULATION_STEPS`: override gradient accumulation.
- `RESUME_DIR`: resume from an existing output directory.
- `DRY_RUN=1`: print the final command without executing it.

Outputs are written to `save_dir/run_results/<run_name>_<timestamp>/` and logs are stored under `logs/`.

## Evaluation

The evaluation workflow is:

1. Run generation with `eval/eval.py` using `torchrun` or the provided SLURM scripts.
2. Save the generated outputs to an evaluation directory.
3. Parse the saved generations with `eval/parse_and_get_acc.py` to compute accuracy.

The evaluation scripts in `eval/` follow the same pattern used in the paper: generate completions, then compute task-specific accuracy from the saved generations.

## Reproducibility Notes

- The default configuration uses 4-bit loading, LoRA fine-tuning, and bf16 training.
- `scripts/train_elbo.yaml` contains the default hyperparameter settings used by the training pipeline.
- The code automatically saves checkpoints during training and can resume from the latest checkpoint in the output directory.

## Citation

If you use STP in your work, please cite the paper:

```bibtex
@article{liu2026stp,
	title={Efficient and Stable Reinforcement Learning for Diffusion Language Models},
	author={Liu, Jiawei and Wang, Xiting and Zhong, Yuanyuan and Lian, Defu and Yang, Yu},
	journal={arXiv preprint arXiv:2602.08905},
	year={2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
