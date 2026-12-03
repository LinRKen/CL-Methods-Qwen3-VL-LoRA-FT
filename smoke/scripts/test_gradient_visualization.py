"""CPU checks for initialization, lossless cache, manifests and rendering."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'qwen-vl-finetune'))
sys.path.insert(0, str(REPO / 'scripts/experiments'))
import numpy as np
import torch
from safetensors.torch import save_file
from qwenvl.train.gradient_batch import (EffectiveBatchCache, IdentityCollator,
    METADATA, cpu_copy, restore_rng, rng_state)
from qwenvl.train.gradient_init import isolated_initialization, randomize_lora_ab
from qwenvl.train.gradient_io import sha256, write_json, record_directory
from qwenvl.train.gradient_record import validate_record
from qwenvl.train.gradient_state import digest_state, ModelReplayState
from gradient_toy_worker import ToyModel
from qwenvl.data.data_processor import LazySupervisedDataset


def synthetic_record(root):
    for stage in ('before', 'after', 'batch'):
        (root / stage).mkdir(parents=True)
    torch.save({'fixture': True}, root / 'batch/rank-00000.pt')
    (root / 'resolved_config.yaml').write_text('fixture: true\n')
    write_json(root / 'after/state-rank-00000.json',
        {'rank': 0, 'before': {'step': 1}, 'after': {'step': 1},
         'unchanged': True, 'rng_restored': True})
    manifest = {'schema': 'lora-gradient-v1', 'status': 'complete', 'world_size': 1,
        'resolved_config_sha256': sha256(root / 'resolved_config.yaml'),
        'batch': [{'rank': 0, 'file': 'batch/rank-00000.pt',
                   'sha256': sha256(root / 'batch/rank-00000.pt')}],
        'state_reports': [{'file': 'after/state-rank-00000.json',
            'sha256': sha256(root / 'after/state-rank-00000.json')}],
        'configuration': {'training': {'run_name': 'fixture/run/job'}}, 'stages': {}}
    for index, stage in enumerate(('before', 'after')):
        values = {'layer.lora_A.weight': torch.tensor([[-1., 0., 2.], [3., -4., 0.]]) * (index + 1),
                  'zero.lora_B.weight': torch.zeros(3, 2)}
        save_file(values, root / stage / 'gradients.safetensors')
        entries = [{'name': name, 'shape': list(t.shape), 'observed_ranks': 1,
                    'status': 'zero' if not torch.count_nonzero(t) else 'present'}
                   for name, t in values.items()]
        entries.append({'name': 'unused.lora_A.weight', 'shape': [2, 3],
                        'observed_ranks': 0, 'status': 'missing'})
        entry = {'file': stage + '/gradients.safetensors',
                 'sha256': sha256(root / stage / 'gradients.safetensors'),
                 'parameters': entries, 'global_step': index}
        write_json(root / stage / 'manifest.json', entry)
        manifest['stages'][stage] = entry
    write_json(root / 'manifest.json', manifest)
    return manifest


class GradientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_random_initialization_reproducible_and_nonzero(self):
        a, b, c = ToyModel(), ToyModel(), ToyModel()
        randomize_lora_ab(a, 42); randomize_lora_ab(b, 42); randomize_lora_ab(c, 43)
        for p, q, r in zip(a.parameters(), b.parameters(), c.parameters()):
            self.assertTrue(torch.equal(p, q)); self.assertFalse(torch.equal(p, r))
            self.assertTrue(torch.count_nonzero(p))
            self.assertLessEqual(p.abs().max().item(), p.shape[1] ** -.5)
        self.assertGreater((a.layer.lora_B.weight @ a.layer.lora_A.weight).norm().item(), 0)

    def test_initialization_preserves_rng(self):
        model = ToyModel()
        initial = digest_state(rng_state())
        with isolated_initialization(13):
            random.random(); np.random.rand(); torch.rand(4)
            randomize_lora_ab(model, 17)
        self.assertEqual(initial, digest_state(rng_state()))

    def test_existing_peft_adapter_is_preserved_on_load(self):
        from peft import LoraConfig, get_peft_model, PeftModel
        model = get_peft_model(nn_model(), LoraConfig(r=2, lora_alpha=4, target_modules=['projection']))
        randomize_lora_ab(model, 12)
        original = {n: p.detach().clone() for n, p in model.named_parameters() if 'lora_' in n}
        model.save_pretrained(self.root / 'adapter')
        loaded = PeftModel.from_pretrained(nn_model(), self.root / 'adapter', is_trainable=True)
        for name, parameter in loaded.named_parameters():
            if name in original:
                self.assertTrue(torch.equal(parameter, original[name]))

    def test_lossless_cache_and_sealed_window(self):
        cache = EffectiveBatchCache()
        x = {'x': torch.tensor([[1., -2.]]), 'nested': [torch.tensor([3])]}
        for i in range(2):
            cache.capture(x, torch.tensor(4), [{'index': i}], 2)
        x['x'].zero_(); cache.seal()
        self.assertEqual(cache.microbatches[0]['inputs']['x'][0, 0].item(), 1)
        cache.capture(x, None, [], 2)
        self.assertEqual(len(cache.microbatches), 2)
        cache.save(self.root / 'rank.pt', 0, 1)
        saved = torch.load(self.root / 'rank.pt', weights_only=False)
        self.assertEqual(saved['microbatches'][1]['samples'], [{'index': 1}])
        self.assertEqual(digest_state(saved['microbatches']), digest_state(cache.microbatches))

    def test_incomplete_cache_rejected(self):
        cache = EffectiveBatchCache()
        with self.assertRaises(ValueError): cache.seal()
        cache.capture({}, None, [], 2)
        with self.assertRaises(ValueError): cache.seal()
        with self.assertRaises(ValueError): cache.save(self.root / 'x', 0, 1)

    def test_rng_roundtrip(self):
        initial = rng_state()
        first = (random.random(), np.random.rand(), torch.rand(5))
        restore_rng(initial)
        second = (random.random(), np.random.rand(), torch.rand(5))
        self.assertEqual(first[:2], second[:2]); self.assertTrue(torch.equal(first[2], second[2]))

    def test_identity_collator_preserves_actual_sources(self):
        def collate(samples): return {'x': torch.stack([x['x'] for x in samples])}
        wrapper = IdentityCollator(collate)
        result = wrapper([{'x': torch.ones(2), METADATA: [{'id': 'fallback'}]},
                          {'x': torch.zeros(2), METADATA: [{'id': 'packed-a'}, {'id': 'packed-b'}]}])
        self.assertEqual([x['id'] for x in result[METADATA]], ['fallback', 'packed-a', 'packed-b'])
        self.assertEqual(result['x'].shape, (2, 2))
        with self.assertRaises(ValueError): wrapper([{'x': torch.ones(2)}])

    def test_record_identity_falls_back_to_cosine_meta_id(self):
        dataset = object.__new__(LazySupervisedDataset)
        dataset.gradient_record = True
        dataset.processor = type('Processor', (), {'tokenizer': type('Tokenizer', (), {
            'pad_token_id': 0, 'decode': lambda self, values, **kwargs: 'text'
        })()})()
        dataset.merge_size = 2
        dataset.get_rope_index = lambda *args, **kwargs: (torch.zeros((1, 3, 1), dtype=torch.long), None)
        source = {'_meta': {'id': 'COSINE-42'}, 'image': 'frame.png', 'conversations': []}
        data = {'input_ids': [torch.tensor([1])], 'labels': [torch.tensor([-100])] }
        processor = sys.modules['qwenvl.data.data_processor']
        original = processor.preprocess_qwen_visual
        processor.preprocess_qwen_visual = lambda sources, unused: data
        try:
            result = dataset._get_item([source])
        finally:
            processor.preprocess_qwen_visual = original
        self.assertEqual(result[METADATA][0]['id'], 'COSINE-42')
        self.assertEqual(result[METADATA][0]['image'], 'frame.png')

    def test_buffer_and_cache_restore(self):
        model = ToyModel()
        model.rope_deltas = torch.tensor([2])
        snapshot = ModelReplayState(model)
        model.calls.add_(3); model.rope_deltas.add_(9); model.eval()
        model.register_buffer('temporary', torch.ones(2))
        model.attention_scaling = 3.
        snapshot.restore()
        self.assertEqual(model.calls.item(), 0); self.assertEqual(model.rope_deltas.item(), 2)
        self.assertTrue(model.training); self.assertFalse(hasattr(model, 'temporary'))
        self.assertFalse(hasattr(model, 'attention_scaling'))

    def test_record_validation_and_statuses(self):
        synthetic_record(self.root)
        _, _, stages, _ = validate_record(self.root)
        self.assertEqual({x['status'] for x in stages['before'].values()}, {'present', 'zero', 'missing'})

    def test_record_rejects_tensor_tampering(self):
        synthetic_record(self.root)
        with (self.root / 'before/gradients.safetensors').open('ab') as handle: handle.write(b'x')
        with self.assertRaises(ValueError): validate_record(self.root)

    def test_record_rejects_incomplete_rank_and_state(self):
        manifest = synthetic_record(self.root)
        manifest['world_size'] = 2; write_json(self.root / 'manifest.json', manifest)
        with self.assertRaises(ValueError): validate_record(self.root)
        manifest['world_size'] = 1
        path = self.root / 'after/state-rank-00000.json'
        write_json(path, {'rank': 0, 'unchanged': False, 'rng_restored': True})
        manifest['state_reports'][0]['sha256'] = sha256(path)
        write_json(self.root / 'manifest.json', manifest)
        with self.assertRaises(ValueError): validate_record(self.root)

    def test_record_rejects_path_escape(self):
        manifest = synthetic_record(self.root)
        manifest['batch'][0]['file'] = '../escaped.pt'
        write_json(self.root / 'manifest.json', manifest)
        with self.assertRaises(ValueError): validate_record(self.root)

    def test_visualization_config_and_cli_binding(self):
        from lib.config import load_config, validate_config, VIZ_OPTIONAL_FIELDS, ConfigError
        from lib.tune_executor import build_tune_command, gradient_record_path
        snapshot = load_config(REPO / 'scripts/experiments/configs/gradient_visualization.yaml')
        config = snapshot['config']
        self.assertTrue(config['tune']['params']['gradient_record'])
        self.assertTrue(config['tune']['params']['lora_parameter_record'])
        self.assertEqual(config['tune']['params']['data_seed'], 42)
        legacy = copy.deepcopy(config)
        for key in VIZ_OPTIONAL_FIELDS: legacy['tune']['params'].pop(key, None)
        validate_config(legacy)
        for key, value in [('lora_init_seed', -1), ('gradient_record', 'true')]:
            broken = copy.deepcopy(config); broken['tune']['params'][key] = value
            with self.assertRaises(ConfigError): validate_config(broken)
        invalid_parameter_snapshot = copy.deepcopy(config)
        invalid_parameter_snapshot['tune']['params']['gradient_record'] = False
        with self.assertRaises(ConfigError): validate_config(invalid_parameter_snapshot)
        job = {'experiment_id': 'experiment', 'run_id': 'run', 'job_id': 'tune-motion', 'task': 'motion'}
        path = gradient_record_path(job, config)
        self.assertEqual(path.parts[-3:], ('experiment', 'run', 'tune-motion'))
        # Concrete input manifests only, no model or GPU loading.
        inputs = {key: {'path': value, 'kind': 'annotation' if key.startswith('annotation') else key.replace('-','_')} for key, value in {
            'base-model': '/base', 'processor': '/processor',
            'annotation-motion-train': '/annotation'}.items()}
        command = build_tune_command(job, config, inputs, self.root, 2, master_port=29876)
        self.assertEqual(command[command.index('--gradient_record_dir') + 1], str(path))
        self.assertEqual(command[command.index('--lora_init_seed') + 1], '42')
        self.assertEqual(command[command.index('--lora_parameter_record') + 1], 'true')


def nn_model():
    return torch.nn.Sequential(__import__('collections').OrderedDict([('projection', torch.nn.Linear(3, 3))]))


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GradientTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if os.environ.get('GRADIENT_TEST_REPORT'):
        write_json(os.environ['GRADIENT_TEST_REPORT'], {'tests': result.testsRun,
            'passed': result.testsRun - len(result.failures) - len(result.errors),
            'failures': [str(t) + '\n' + e for t, e in result.failures + result.errors]})
    sys.exit(not result.wasSuccessful())
