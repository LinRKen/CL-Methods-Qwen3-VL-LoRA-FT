"""Real Trainer/ZeRO-3 probe, with independent full-batch gradient oracle."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'qwen-vl-finetune'))
import torch
from torch import nn
import torch.distributed as dist
from safetensors.torch import load_file
from transformers import Trainer, default_data_collator, set_seed
from qwenvl.train.argument import TrainingArguments
from qwenvl.train.gradient_batch import METADATA, rng_state, restore_rng
from qwenvl.train.gradient_init import lora_parameters, randomize_lora_ab
from qwenvl.train.gradient_io import write_json
from qwenvl.train.gradient_record import validate_record, validate_parameter_snapshots
from qwenvl.train.gradient_state import digest_state
from qwenvl.train.gradient_trainer import GradientRecordingTrainer


class ToyModel(nn.Module):
    def __init__(self, dropout=0., extra=False):
        super().__init__()
        self.layer = nn.Module()
        self.layer.lora_A = nn.Linear(3, 2, bias=False)
        self.layer.lora_B = nn.Linear(2, 3, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('calls', torch.zeros((), dtype=torch.long))
        if extra:
            self.unused = nn.Module()
            self.unused.lora_A = nn.Linear(3, 2, bias=False)
            self.zero = nn.Module()
            self.zero.lora_B = nn.Linear(3, 3, bias=False)
        # Fixed DS buckets below, no model config is required.

    def forward(self, x, labels):
        self.calls.add_(1)
        prediction = self.layer.lora_B(self.layer.lora_A(self.dropout(x)))
        if hasattr(self, 'zero'):
            prediction = prediction + self.zero.lora_B(x) * 0
        return {'loss': (prediction - labels).square().mean(), 'logits': prediction}


class ToyData(torch.utils.data.Dataset):
    def __init__(self, size, metadata=True):
        self.size, self.metadata = size, metadata

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        result = {'x': torch.tensor([index / 7 + .1, -.4, .8]),
                  'labels': torch.tensor([.3, index / 11, -.2])}
        if self.metadata:
            result[METADATA] = [{'index': index, 'id': 'toy-%d' % index}]
        return result


def full_state(model):
    output = {}
    for name, p in model.named_parameters():
        if hasattr(p, 'ds_id'):
            from deepspeed.utils import safe_get_full_fp32_param
            output[name] = safe_get_full_fp32_param(p).detach().cpu().clone()
        else:
            output[name] = p.detach().float().cpu().clone()
    return output


def reference_gradients(state, batches, dropout, extra):
    model = ToyModel(dropout, extra)
    model.load_state_dict(state, strict=False)
    model.train()
    for batch in batches:
        restore_rng(batch['rng'])
        inputs = batch['inputs']
        loss = model(**inputs)['loss'] / batch['accumulation_steps']
        loss.backward()
    return {name: p.grad.clone() if p.grad is not None else None
            for name, p in lora_parameters(model)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--deepspeed')
    parser.add_argument('--size', type=int, default=6)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--accumulation', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.)
    parser.add_argument('--extra', action='store_true')
    parser.add_argument('--control', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    training = TrainingArguments(
        output_dir=str(output / 'trainer'), use_cpu=not torch.cuda.is_available(),
        max_steps=args.steps, per_device_train_batch_size=1,
        gradient_accumulation_steps=args.accumulation, learning_rate=.03,
        max_grad_norm=.01, save_strategy='no', logging_strategy='no',
        report_to=[], disable_tqdm=True, seed=42, data_seed=74,
        ddp_find_unused_parameters=args.extra,
        deepspeed=args.deepspeed, gradient_record_dir=str(output / 'record'),
        gradient_heatmap_root=str(output / 'heatmaps'), lora_parameter_record=True,
        run_name='smoke/toy/probe')
    set_seed(16)
    model = ToyModel(args.dropout, args.extra)
    randomize_lora_ab(model, 42)
    initial = full_state(model)
    trainer = GradientRecordingTrainer(
        model=model, args=training, train_dataset=ToyData(args.size),
        data_collator=default_data_collator)
    result = trainer.train()
    final = full_state(model)
    pre_probe_rng = rng_state()
    record = trainer.finish_gradient_recording()
    assert digest_state(pre_probe_rng) == digest_state(rng_state())
    assert digest_state(final) == digest_state(full_state(model))
    # CPU reference oracle outside collectives, save on every rank.
    batches = trainer.gradient_cache.microbatches
    before = reference_gradients(initial, batches, args.dropout, args.extra)
    after = reference_gradients(final, batches, args.dropout, args.extra)
    rank = training.process_index
    torch.save({'before': before, 'after': after, 'initial': initial, 'final': final},
               output / ('oracle-rank-%d.pt' % rank))
    if dist.is_initialized():
        dist.barrier()
    report = {'world_size': training.world_size, 'steps': trainer.state.global_step,
              'microbatches_per_rank': len(batches), 'dropout': args.dropout,
              'max_grad_norm': .01, 'state_restored': True, 'checks': []}
    if trainer.is_world_process_zero():
        _, manifest, stage_maps, paths = validate_record(record)
        _, snapshot_manifest, parameter_maps, parameter_paths = validate_parameter_snapshots(record, manifest)
        assert snapshot_manifest['stages']['step1']['global_step'] == 1
        assert snapshot_manifest['stages']['final']['global_step'] == args.steps
        final_parameters = load_file(str(parameter_paths['final']))
        for name in parameter_maps['final']:
            torch.testing.assert_close(final_parameters[parameter_maps['final'][name]['tensor_key']], final[name], rtol=0, atol=0)
        oracles = [torch.load(output / ('oracle-rank-%d.pt' % r), weights_only=False)
                   for r in range(training.world_size)]
        for stage in ('before', 'after'):
            actual = load_file(str(paths[stage]))
            for name, entry in stage_maps[stage].items():
                gradients = [oracle[stage][name] for oracle in oracles]
                if gradients[0] is None:
                    assert all(value is None for value in gradients)
                    assert entry['status'] == 'missing' and name not in actual
                else:
                    expected = torch.stack(gradients).mean(0)
                    torch.testing.assert_close(actual[name], expected, rtol=1e-4, atol=2e-6)
                    assert list(actual[name].shape) == list(expected.shape)
                report['checks'].append(stage + ':' + name)
        assert manifest['stages']['before']['global_step'] == 0
        report['parameter_snapshots_complete'] = True
        report['final_snapshot_matches_trained_model'] = True
        assert manifest['final_global_step'] == args.steps
        assert any(not torch.equal(initial[k], final[k]) for k in initial)
        report['record'] = record
        report['valid_record'] = True
    if args.control:
        # A one-step ordinary Trainer is an independent oracle for the saved step1 matrices.
        first_args = copy.deepcopy(training)
        first_args.output_dir = str(output / 'control-step1')
        first_args.max_steps = 1
        set_seed(16)
        first_model = ToyModel(args.dropout, args.extra)
        randomize_lora_ab(first_model, 42)
        first_trainer = Trainer(model=first_model, args=first_args,
            train_dataset=ToyData(args.size, metadata=False), data_collator=default_data_collator)
        first_trainer.train()
        if trainer.is_world_process_zero():
            first_snapshot = load_file(str(parameter_paths['step1']))
            for name, parameter in lora_parameters(first_model):
                entry = parameter_maps['step1'][name]
                torch.testing.assert_close(first_snapshot[entry['tensor_key']], parameter.detach().float().cpu(), rtol=0, atol=0)
        # A second full-length ordinary Trainer must produce identical updates without recording.
        control_args = copy.deepcopy(training)
        control_args.output_dir = str(output / 'control')
        set_seed(16)
        control = ToyModel(args.dropout, args.extra)
        randomize_lora_ab(control, 42)
        control_trainer = Trainer(model=control, args=control_args,
            train_dataset=ToyData(args.size, metadata=False), data_collator=default_data_collator)
        control_trainer.train()
        control_final = full_state(control)
        for name in final:
            torch.testing.assert_close(final[name], control_final[name], rtol=0, atol=0)
        report['control_weights_exact'] = True
        report['step1_snapshot_matches_one_step_oracle'] = True
    if trainer.is_world_process_zero():
        write_json(output / 'verification.json', report)
        print(json.dumps(report), flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
