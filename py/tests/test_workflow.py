import tempfile
import unittest
from types import SimpleNamespace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

import workflow as p
from experiments import research
from execution import DAY, MIN, Execution


class WorkflowTest(unittest.TestCase):
    """Подготовка данных и обучение."""
    def test_research_uses_the_same_four_price_cycles_on_both_timeframes(self):
        """Единые циклы цены на двух масштабах."""
        with patch.object(p.ds, 'load_symbols', return_value=['BTC']), \
                patch.object(p.ds, 'fold_norm_stats', return_value={}):
            for enabled in (True, False):
                inputs = p.dataset_inputs({'tr_end': 1}, '99_hypenet', enabled)
                for key in ('columns', 'ctx_columns'):
                    cycles = [c for c in inputs[key] if '_order_round_' in c]
                    expected = [f'{i}_order_round_{part}' for i in range(1, 5) for part in ('sin', 'cos')]
                    self.assertEqual(cycles, expected if enabled else expected[4:])

    def test_custom_build_manifest_is_recognized_by_research(self):
        """Чтение пользовательских правил отбора."""
        with tempfile.TemporaryDirectory() as folder:
            title = Path(folder) / 'data_v2'
            source = title.with_suffix('.txt')
            source.touch()
            options = dict(min_move=.12, sampler='grid', min_gap_min=90)

            def build(temp_title, *args, **kwargs):
                """Подменяет сборку данных."""
                self.assertEqual(kwargs['hype'], options)
                self.assertEqual(kwargs['move'], 12)
                path = Path(temp_title).with_suffix('.h5')
                p.ds.save_schema_version(path)
                return path

            with patch.object(p, 'TITLE', title), patch.object(p.u, 'read_symbols', return_value=[]), \
                    patch.object(p.u, 'sym_path', return_value=source), patch.object(p.u, 'build_dataset', side_effect=build):
                path = p.prepare_dataset(hype=options, grid_min=60)
                self.assertEqual(p.require_dataset(), path)
                self.assertEqual(p.require_dataset(options, 60), path)
                with self.assertRaisesRegex(ValueError, 'отличаются условия'):
                    p.require_dataset({}, 30)

    def test_research_dataset_option_is_local_to_one_command(self):
        """Изоляция снимка между командами."""
        initial = p.TITLE
        path = Path('custom.h5').resolve()
        with patch.object(research, 'study', side_effect=lambda *a, **kw: self.assertEqual(p.TITLE, path)):
            research.main(['--model', '13_logreg', '--dataset', str(path)])
        self.assertEqual(p.TITLE, initial)

    def test_existing_cache_becomes_stale_after_txt_change(self):
        """Устаревание кеша после изменения TXT."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'BTCUSDT.txt'
            source.write_text('old', encoding='utf8')
            title = root / 'data_v2'
            with patch.object(p, 'TITLE', title), patch.object(p.u, 'read_symbols', return_value=[]), \
                    patch.object(p.u, 'sym_path', return_value=source):
                path = title.with_suffix('.h5')
                p.ds.save_schema_version(path)
                with h5py.File(path, 'r+') as cache:
                    cache.attrs[p.DATASET_MANIFEST] = p.source_manifest(['BTC'])
                    cache.attrs['schema_version'] = p.ds.SCHEMA_VERSION - 1
                with self.assertRaisesRegex(ValueError, 'требуется пересобрать снимок'):
                    p.require_dataset()
                p.ds.save_schema_version(path)
                self.assertEqual(p.require_dataset(), path)
                source.write_text('new version', encoding='utf8')
                with self.assertRaisesRegex(ValueError, '--rebuild'):
                    p.require_dataset()

                def build(temp_title, *args, **kwargs):
                    """Создаёт тестовый снимок."""
                    built = Path(temp_title).with_suffix('.h5')
                    p.ds.save_schema_version(built)
                    source.write_text('changed again during build', encoding='utf8')
                    return built

                previous = p.dataset_id(path)
                with patch.object(p.u, 'build_dataset', side_effect=build):
                    with self.assertRaisesRegex(RuntimeError, 'TXT изменились'):
                        p.prepare_dataset(rebuild=True)
                self.assertEqual(p.dataset_id(path), previous)

    def test_registered_configurations_have_consistent_inputs_and_outputs(self):
        """Согласованность размерностей всех моделей."""
        self.assertEqual(p.GRID.keys(), p.m.ZOO.keys())
        self.assertEqual(research.GRID.keys(), p.GRID.keys())
        dims = dict(tab=15, fast=8, slow=6, static=3, horizons=4)
        rng = np.random.default_rng(42)
        labels = np.column_stack((np.arange(12) % 3, np.ones(12, int),
                                  np.arange(12) % 2, np.arange(12) % 3))
        x = rng.standard_normal((12, 15))
        for name, grid in p.GRID.items():
            spec = p.m.ZOO[name]
            for config in grid:
                with self.subTest(model=name, config=config):
                    if spec['loss'] == 'tree':
                        # Проверяем отображение вероятностей при отсутствующем классе и постоянной метке одного горизонта.
                        model = p.m.build_model(name, dims, **{**config, 'n_estimators': 2, 'max_iter': 2})
                        prob = model.fit(x, labels, np.linspace(.7, 1.3, len(x))).predict(x)
                        self.assertEqual(prob.shape, (12, 4, 3))
                        np.testing.assert_allclose(prob.sum(-1), 1.)
                        np.testing.assert_array_equal(prob[:, 1, 1], 1.)
                        np.testing.assert_array_equal(prob[:, 2, 2], 0.)
                    else:
                        model = p.m.build_model(name, dims, **config).eval()
                        mode, context = p.input_kind(name)
                        xfast = (torch.zeros(2, dims['tab'] - dims['static']) if mode == 'tab'
                                 else torch.zeros(2, 288, dims['fast']))
                        xslow = torch.zeros(2, 168, 6) if context else None
                        with torch.no_grad():
                            out = model(xfast, xslow, torch.zeros(2, 3))
                        shape = {'reg': (2, 4), 'cls': (2, 4, 3), 'multi': (2, 4, 8)}[model.task]
                        self.assertEqual(tuple(out.shape), shape)
                        self.assertTrue(torch.isfinite(out).all())

    def test_selection_distinguishes_abstention_from_active_learning(self):
        """Отличие отказа от активной торговли."""
        no_trade = dict(econ=[dict(trades=0, pnl=0., days=1)])
        active = dict(econ=[dict(trades=1, pnl=-.01, days=1)])
        self.assertGreater(p.t.selection_key(active), p.t.selection_key(no_trade))
        np.testing.assert_allclose(p.t.touch_probability(np.array([.2, 0.]), np.array([.1, 0.])),
                                   [2/3, .5])

    def test_research_reserves_a_later_validation_and_test(self):
        """Резерв более поздних окон."""
        splits = p.ds.make_splits(0, 300 * DAY)
        used, reserved = research.research_windows(splits)
        self.assertEqual([row['fold'] for row in used], [0, 1, 2])
        self.assertEqual(reserved['fold'], 4)
        splits[-1]['va_beg'] = splits[2]['te_end']
        with self.assertRaisesRegex(ValueError, 'после всех окон подбора'):
            research.research_windows(splits)

    def test_confirmation_keeps_research_config_and_refuses_a_different_snapshot(self):
        """Сверка настроек и снимка перед проверкой."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            data = path / 'test.h5'
            splits = p.ds.make_splits(0, 300 * DAY)
            p.ds.save_schema_version(data)
            p.ds.save_splits(data, splits)
            with h5py.File(data, 'r+') as cache:
                cache.attrs[p.DATASET_MANIFEST] = 'fixture-id'
            rows, holdout = research.research_windows(splits)
            settings = dict(model='02_logit', grid=[dict(lr=.001)], dataset_schema=p.ds.SCHEMA_VERSION,
                            **p.evaluation_inputs(data), seed=p.SEED, threshold=p.SIGNAL_THRESHOLD,
                            horizons=p.HORIZONS, top_n=p.TOP_N, epochs=3, price_cycles=False,
                            required_price_cycles=p.u.REQUIRED_PRICE_CYCLES,
                            splits=[research.fold_record(row) for row in rows],
                            reserved_fold=research.fold_record(holdout))
            settings_path = path / 'settings.json'
            p.save_report(settings_path, settings)
            rank = dict(trial=1, config=dict(lr=.001), median_usd=1.5, warnings=[])
            summary = dict(model='02_logit', folds=research.FOLDS, horizons=p.HORIZONS, ranking=[rank],
                           settings_id=sha256(settings_path.read_bytes()).hexdigest())
            p.save_report(path / 'summary.json', summary)
            confirmation = research.confirmation_spec(path, data)
            self.assertEqual(confirmation['config'], dict(lr=.001))
            self.assertEqual(confirmation['epochs'], 3)
            self.assertFalse(confirmation['price_cycles'])
            self.assertEqual(confirmation['fold'], 4)

            p.save_report(path / 'summary.json', dict(summary, ranking=[dict(rank, warnings=['среднее ≤ 0'])]))
            with self.assertRaisesRegex(ValueError, 'Нет настройки'):
                research.confirmation_spec(path, data)
            self.assertTrue(research.confirmation_spec(path, data, diagnostic=True)['diagnostic'])
            p.save_report(path / 'summary.json', summary)

            funding = path / 'test.funding_fold_4.json'
            funding.write_text('{}', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'фандингу'):
                research.confirmation_spec(path, data)
            funding.unlink()

            p.save_report(settings_path, dict(settings, price_cycles=True))
            with self.assertRaisesRegex(ValueError, 'разным прогонам'):
                research.confirmation_spec(path, data)
            p.save_report(settings_path, settings)

            changed = dict(rank, config=dict(lr=.03))
            p.save_report(path / 'summary.json', dict(summary, ranking=[changed]))
            with self.assertRaisesRegex(ValueError, 'Настройка победителя'):
                research.confirmation_spec(path, data)

            p.save_report(path / 'settings.json', dict(settings, dataset_id='other'))
            with self.assertRaisesRegex(ValueError, 'другому снимку'):
                research.confirmation_spec(path, data)

    def test_predictions_reach_the_economic_evaluator(self):
        """Передача прогнозов симулятору."""
        ids = np.arange(2)
        signals = np.array([[.4], [-.3]])
        returns = np.array([[.01], [-.02]])
        execution = Execution(np.array([MIN, 2*MIN]), np.array(['A', 'B']), returns, -returns,
                              np.ones((2, 1), int), np.zeros((2, 1), bool), 0, DAY,
                              np.ones(2, bool), np.zeros((2, 1)))
        metrics = p.t.score_predictions(signals, (signals + 1)/2, returns, np.array([[2], [0]]),
                                        execution, ids, [1], 2, 0.)
        self.assertEqual(metrics['econ'][0]['trades'], 2)
        self.assertEqual(metrics['auc'], [1.])
        self.assertGreater(metrics['daily_pnl'], 0.)

    def test_tree_loss_and_direction_masks_follow_event_ids(self):
        returns = np.array([[.03], [-.02], [.0], [.01], [-.01]])
        ex = Execution(np.arange(5) * MIN, np.array(list('ABCDE')), returns, -returns,
                       np.ones((5, 1), int), np.array([[False], [True], [False], [False], [False]]),
                       0, DAY, np.array([False, True, True, True, True]), np.zeros_like(returns))
        ids = np.array([3, 4, 2, 0, 1])
        prob = np.array([[[.1, .2, .7]], [[.8, .1, .1]], [[.1, .3, .6]],
                         [[.8, .1, .1]], [[.1, .1, .8]]])
        classes = np.array([[2], [0], [1], [2], [1]])
        result = p.t.evaluate_tree(SimpleNamespace(predict=lambda x: prob),
                                   SimpleNamespace(execution=ex), [1], 10,
                                   (None, returns[ids], classes, None, ids))
        self.assertAlmostEqual(result['loss'], -np.log([.7, .8, .3, .1, .1]).mean())
        self.assertEqual(result['ic_events'], [3])
        self.assertEqual(result['dir_events'], [2])
        self.assertEqual(result['dir_acc'], [1.])
        self.assertEqual(result['auc_events'], [2])
        self.assertEqual(result['auc'], [1.])
        self.assertEqual(result['econ'][0]['no_fill'], 1)
        self.assertEqual(result['econ'][0]['ties'], 1)
        with self.assertRaisesRegex(ValueError, 'вероятности трёх классов'):
            p.t.evaluate_tree(SimpleNamespace(predict=lambda x: prob * .5), SimpleNamespace(execution=ex),
                              [1], 10, (None, returns[ids], classes, None, ids))


if __name__ == '__main__':
    unittest.main()
