"""End-to-end CPU smoke test of SelEx + ProtoTail (selex-prototail-v1).

Runs the REAL contrastive_training.main() (SelEx losses, per-epoch SS-K-means
hierarchy, K-means test eval, final SS-K-means report) on tiny SelEx ViTs and
synthetic long-tailed data with non-dense uq_idxs, for every Kaggle config.

    python tests/smoke_train_cpu.py            (SMOKE_ONLY=Full to run one config)
"""
import json
import os
import shutil
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'methods', 'contrastive_training'))

import torch  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
import contrastive_training as C  # noqa: E402
from _tiny import install_fakes  # noqa: E402

COMMON = ['--dataset_name', 'fake', '--batch_size', '16', '--num_workers', '0', '--epochs', '6', '--lr', '0.05',
          '--seed', '1', '--exact_log_dir', 'True', '--final_kmeans_seeds', '0,1', '--k_means_init', '2']
PSEUDO = ['--enable_pseudo_labeling', 'True', '--pseudo_mode', '1', '--enable_novel_pseudo', 'True',
          '--novel_min_size', '2', '--novel_jaccard_th', '0.0', '--novel_agree_th', '0.0', '--est_kmeans_n_init', '2']
PARTS = ['--use_parts', 'True', '--est_kmeans_n_init', '2']
CONFIGS = {
    'Base': ([], 'v1'),
    'Base_unbalanced_dinov2': (['--unbalanced', 'True'], 'v2'),
    'Prototype': (PARTS + ['--ablate_adaptive_capacity', 'True'], 'v1'),
    'Prototype_Tailaware': (PARTS, 'v1'),
    'Full_wo_Tail': (PARTS + ['--ablate_adaptive_capacity', 'True'] + PSEUDO, 'v1'),
    'Full': (PARTS + PSEUDO, 'v2'),
    'Full_detach_mode2': (PARTS + PSEUDO + ['--aux_detach_global', 'True', '--aux_detach_patches', 'True',
                                            '--pseudo_mode', '2', '--confidence_threshold', '0.0'], 'v1'),
    'Pseudo': (PSEUDO, 'v1'),
    'XCE': (['--xce_weight', '0.5'], 'v1'),
}
EXPECT = {
    'Base': ['[selex-prototail-v1] commit=', '[DATA] fake', '[FINAL — REPORT] du: ss_km_cls', '[ORACLE-BEST]'],
    'Prototype': ['parts ON', 'tail-aware=OFF', 'novel-id alignment', 'in their own class cluster: 100.0%',
                  'ss_km_concat', '| aux '],
    'Prototype_Tailaware': ['[TAIL-AWARE] after ep-1', 'corr(gate_sum, M_target)', '| cap '],
    'Full_wo_Tail': ['[PSEUDO LABELING] Iteration 1', '[NOVEL-PSEUDO] Iteration 1', '[D1 known door]'],
    'Full': ['[PSEUDO LABELING] Iteration 2', 'novel-id alignment cos=0.'],
    'Full_detach_mode2': ['detach_global=True', '[MODE 2]'],
    'Pseudo': ['[PSEUDO LABELING] Enabled'],
    'XCE': ['| xce '],
}


class Tee:
    def __init__(self, path):
        self.f = open(path, 'w', encoding='utf-8')
        self.out = sys.stdout

    def write(self, s):
        self.f.write(s)
        if os.environ.get('SMOKE_VERBOSE'):
            self.out.write(s)

    def flush(self):
        self.f.flush()


def main():
    only = os.environ.get('SMOKE_ONLY')
    root = tempfile.mkdtemp(prefix='selex_smoke_')
    problems = []
    real_stdout = sys.stdout
    for name, (extra, bb) in CONFIGS.items():
        if only and name != only:
            continue
        install_fakes(C, backbone=bb)
        os.environ['SELEX_DINO_V1'] = '1' if bb == 'v1' else '0'
        C.dino_v1 = bb == 'v1'
        run_dir = os.path.join(root, name)
        os.makedirs(run_dir)
        cwd = os.getcwd()
        os.chdir(run_dir)
        log_path = os.path.join(run_dir, 'stdout.txt')
        sys.stdout = Tee(log_path)
        t0 = time.time()
        try:
            C.main(COMMON + ['--exp_root', run_dir, '--exp_name', name] + extra)
        except Exception as e:  # noqa: BLE001
            import traceback
            sys.stdout.flush()
            sys.stdout = real_stdout
            traceback.print_exc()
            problems.append(f'{name}: CRASH {e!r}')
            os.chdir(cwd)
            continue
        finally:
            sys.stdout.flush()
            sys.stdout = real_stdout
            os.chdir(cwd)
        log = open(log_path, encoding='utf-8').read()
        fm = os.path.join(run_dir, 'metric_learn_gcd', 'log', name, 'final_metrics.json')
        if not os.path.isfile(fm):
            problems.append(f'{name}: final_metrics.json missing')
        else:
            j = json.load(open(fm))
            need = {'ss_km_cls'} | ({'ss_km_concat'} if '--use_parts' in extra else set())
            if not need <= set(j['splits']['du']):
                problems.append(f'{name}: du heads {set(j["splits"]["du"])}')
        for needle in EXPECT.get(name, []):
            if needle not in log:
                problems.append(f'{name}: log lacks {needle!r}')
        if 'nan' in log.split('[FINAL — REPORT]')[-1].lower():
            problems.append(f'{name}: NaN in final report')
        print(f'[SMOKE] {name:24s} ok in {time.time() - t0:5.1f}s', flush=True)
    if os.environ.get('SMOKE_KEEP'):
        print('[SMOKE] kept', root)
    else:
        shutil.rmtree(root, ignore_errors=True)
    if problems:
        print('\nPROBLEMS:')
        for p in problems:
            print(' -', p)
        sys.exit(1)
    print('\nALL SMOKE CONFIGS PASSED')


if __name__ == '__main__':
    main()
