"""Bounded real Qwen4B BF16/ZeRO3 training; outputs only under --output."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--control', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    source = Path('/home/linruikang/data/datasets/COSINE/motion/train.json')
    samples = json.loads(source.read_text())[:4]
    (output / 'annotation.json').write_text(json.dumps(samples, ensure_ascii=False, indent=2))
    env = os.environ.copy()
    assert env.get('CUDA_VISIBLE_DEVICES') == 'GPU-c38ae2c3-6115-9afa-9b94-07f171bce3fe,GPU-bb9e15d4-4e28-4f77-bc5f-07c1956f724a'
    env.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '2',
                'PYTHONDONTWRITEBYTECODE': '1'})
    options = {
        'model_name_or_path': '/home/linruikang/data/checkpoints/Qwen3-VL-4B-Instruct',
        'annotation_path': str(output / 'annotation.json'),
        'media_root': '/home/linruikang/data/datasets/COSINE',
        'output_dir': str(output / 'adapter'), 'run_name': 'smoke/qwen4b/probe',
        'deepspeed': str(REPO / 'qwen-vl-finetune/scripts/zero3.json'),
        'max_steps': 2, 'per_device_train_batch_size': 1,
        'gradient_accumulation_steps': 2, 'learning_rate': .0005,
        'bf16': 'true', 'gradient_checkpointing': 'true',
        'dataloader_num_workers': 0, 'report_to': 'none',
        'save_strategy': 'no', 'logging_steps': 1, 'disable_tqdm': 'true',
        'lora_enable': 'true', 'lora_r': 4, 'lora_alpha': 8, 'lora_dropout': .05,
        'lora_random_ab': 'true', 'lora_init_seed': 42, 'seed': 42, 'data_seed': 74,
        'model_max_length': 8192, 'min_pixels': 3136, 'max_pixels': 50176,
        'gradient_record': str(not args.control).lower(),
        'gradient_record_dir': str(output / 'record'),
        'gradient_heatmap_root': str(output / 'heatmaps')}
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
               str(REPO / 'qwen-vl-finetune/qwenvl/train/train_qwen.py')]
    for key, value in options.items(): command.extend(['--' + key, str(value)])
    (output / 'command.json').write_text(json.dumps({'argv': command, 'options': options,
        'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES']}, indent=2))
    start = time.monotonic()
    with (output / 'train.log').open('w') as handle:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=600)
        except subprocess.TimeoutExpired:
            # torchrun handles worker termination on SIGTERM.
            process.terminate(); process.wait(timeout=30)
            raise
    report = {'exit_code': code, 'duration_seconds': time.monotonic() - start,
              'pid': process.pid, 'options': options}
    if code == 0:
        sys.path.insert(0, str(REPO / 'qwen-vl-finetune'))
        from qwenvl.train.gradient_io import sha256
        report['source_annotation_sha256'] = sha256(source)
        if not args.control:
            from qwenvl.train.gradient_record import validate_record
            _, manifest, stages, _ = validate_record(output / 'record')
            assert manifest['world_size'] == 2 and manifest['final_global_step'] == 2
            assert len(stages['before']) == len(stages['after']) == 288
            assert all(e['status'] == 'present' for e in stages['before'].values())
            report.update({'gradient_matrices_per_stage': 288, 'state_restored_both_ranks': True})
    (output / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    sys.exit(code)


if __name__ == '__main__':
    main()
