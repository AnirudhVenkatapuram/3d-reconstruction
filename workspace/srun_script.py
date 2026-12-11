srun --account=ml_at_uva -p gpu --gres=gpu:1 --cpus-per-task=8 --mem=128G -t 8:00:00 --job-name=wriva_interactive --pty bash
