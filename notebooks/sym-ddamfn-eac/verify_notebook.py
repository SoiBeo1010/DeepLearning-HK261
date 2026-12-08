import ast
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'
sys.stdout.reconfigure(encoding='utf-8')

import nbformat
import numpy as np
import torch
from PIL import Image


NOTEBOOK_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = NOTEBOOK_DIR.parents[1]
os.chdir(WORKSPACE_ROOT)
NB_PATH = NOTEBOOK_DIR / 'fer2013-sym-ddamfn-eac-kaggle.ipynb'

# Ghi nhận SHA-256 của mọi notebook khác để bảo đảm không đụng vào notebook gốc.
protected_notebooks = {
    p: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in NOTEBOOK_DIR.parent.rglob('*.ipynb')
    if p != NB_PATH
}

nb = nbformat.read(NB_PATH, as_version=4)
nbformat.validate(nb)

ns = {'__name__': '__sym_ddamfn_eac_verify__'}
load_tags = {
    'imports',
    'configuration',
    'data_functions',
    'model_definitions',
    'optimization',
    'training_functions',
    'report_functions',
}

for idx, cell in enumerate(nb.cells):
    if cell.cell_type != 'code':
        continue
    tree = ast.parse(cell.source)
    compile(tree, f'cell_{idx}', 'exec')
    assert not cell.outputs and cell.execution_count is None, f'Cell {idx} should be clean (no saved outputs).'
    tags = set(cell.metadata.get('tags', []))
    if tags & load_tags:
        exec(compile(tree, f'cell_{idx}', 'exec'), ns)
    if 'final_evaluation' in tags:
        defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=defs, type_ignores=[]), f'defs_{idx}', 'exec'), ns)

# 1. Kiểm tra preset & validate_config (v3)
cfg_default = copy.deepcopy(ns['CFG'])
assert cfg_default['experiment'] == 'effb0_sym_ddamfn_eac'
assert cfg_default['use_bsd'] is True and cfg_default['use_eac'] is True
assert cfg_default['deduplicate_train'] is True
assert cfg_default['ddan_diversity_margin'] == 0.05
assert cfg_default['ddan_residual_alpha'] == 0.50
assert cfg_default['att_loss_weight'] == 0.02
assert cfg_default['eac_weight'] == 0.15
assert cfg_default['backbone_lr'] == 3e-4 and cfg_default['head_lr'] == 1.2e-3
assert cfg_default['weight_decay'] == 3.0e-2 and cfg_default['label_smoothing'] == 0.05
assert cfg_default['mix_probability'] == 0.30 and cfg_default['cutmix_share'] == 0.0
assert cfg_default['train_seeds'] == [42, 43, 44]
assert cfg_default['official_fer2013_split'] is False
assert cfg_default['ten_crop_scale'] == 1.125

for name, preset in ns['EXPERIMENT_PRESETS'].items():
    merged = {**cfg_default, **preset}
    ns['validate_config'](merged)
print('[OK] All 8 presets pass validate_config:', list(ns['EXPERIMENT_PRESETS'].keys()))

for bad_override in [
    {'backbone': 'unknown_net'},
    {'image_size': 64},
    {'ddan_heads': 1},
    {'ddan_diversity_margin': 1.0},
    {'ddan_residual_alpha': 0.0},
    {'cutmix_share': 1.5},
    {'train_seeds': []},
    {'selection_metric': 'roc_auc'},
    {'warmup_epochs': cfg_default['epochs']},
    {'eac_weight': -0.1},
    {'ten_crop_scale': 0.9},
]:
    try:
        ns['validate_config']({**cfg_default, **bad_override})
    except ValueError:
        pass
    else:
        raise AssertionError(f'Invalid config accepted: {bad_override}')

# 2. Kiểm tra kiến trúc: tất cả preset (EffB0 & MFN), Exact CAM identity, BSD zero-init & flip equivariance, LLRD
for preset_name in (
    'effb0_ddamfn_base',
    'effb0_sym_ddamfn_eac',
    'mfn_ddamfn_base',
    'mfn_sym_ddamfn_eac',
):
    c = {**cfg_default, **ns['EXPERIMENT_PRESETS'][preset_name], 'pretrained': False}
    m = ns['build_model'](c, pretrained=False).eval()
    h = c['image_size']
    x = torch.randn(2, 3, h, h)
    with torch.inference_mode():
        out = m(x, return_diagnostics=True)
    assert out['logits'].shape == (2, 7)
    assert out['cam'].shape[:2] == (2, 7)
    assert torch.isfinite(out['logits']).all() and torch.isfinite(out['cam']).all()
    assert 0.0 <= float(out['att_loss'].item()) <= 1.0001
    assert out['head_maps'].shape[:2] == (2, c['ddan_heads'])
    # v3 Bounded CoordAtt: mọi giá trị bản đồ chú ý nằm chặt trong (0, 1), không phóng đại biên 10x
    assert float(out['head_maps'].min().item()) > 0.0 and float(out['head_maps'].max().item()) < 1.0

    # Exact CAM identity: mean_{h,w}(CAM) + classifier.bias == logits
    cam_pooled = out['cam'].mean(dim=(2, 3)) + m.classifier.bias
    torch.testing.assert_close(cam_pooled, out['logits'], atol=1e-4, rtol=1e-4)

    # BSD zero-init identity & diagnostics
    if c['use_bsd']:
        assert out['bsd_mid_maps'] is not None and out['bsd_deep_maps'] is not None
        f_probe = torch.randn(2, m.backbone.mid_channels, 14, 14)
        with torch.inference_mode():
            # Bước 0: gamma_sym == gamma_asym == 0 -> output == input
            torch.testing.assert_close(m.bsd_mid(f_probe), f_probe, atol=1e-6, rtol=1e-6)
            # Kiểm tra tính đối xứng/bất đối xứng khi lật ngang
            _, sym_a, asym_a = m.bsd_mid(f_probe, return_maps=True)
            _, sym_b, asym_b = m.bsd_mid(torch.flip(f_probe, dims=[3]), return_maps=True)
            torch.testing.assert_close(sym_a, torch.flip(sym_b, dims=[2]), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(asym_a, torch.flip(asym_b, dims=[2]), atol=1e-5, rtol=1e-5)
    else:
        assert out['bsd_mid_maps'] is None and out['bsd_deep_maps'] is None

    # Kiểm tra LLRD: khớp 100% tham số, không trùng, không sót
    groups = m.stage_param_groups(c['backbone_lr'], c['head_lr'], c['llrd'], c['weight_decay'])
    group_param_ids = [id(p) for g in groups for p in g['params']]
    all_param_ids = [id(p) for p in m.parameters() if p.requires_grad]
    assert len(group_param_ids) == len(set(group_param_ids)) == len(all_param_ids), f'LLRD mismatch for {preset_name}'
    total_params = sum(p.numel() for p in m.parameters())
    print(
        f'[OK] Model {preset_name}: params={total_params:,}, '
        f'logits={tuple(out["logits"].shape)}, cam={tuple(out["cam"].shape)}'
    )

# 3. Kiểm tra Loss EAC 2-nhánh (gồm backward vào BSD, DDAN, classifier), MixUp, EMA, Temperature Scaling, ECE
counts = [3596, 392, 3687, 6493, 4469, 4347, 2854]
criterion = ns['SymDDAMFNEACLoss'](counts, label_smoothing=0.05, logit_adj_tau=0.0, att_loss_weight=0.08)
m_grad = ns['build_model']({**cfg_default, **ns['EXPERIMENT_PRESETS']['mfn_sym_ddamfn_eac'], 'pretrained': False})
m_grad.train()
x_b = torch.randn(4, 3, 112, 112)
y_b = torch.tensor([0, 1, 2, 3])
x_flip = torch.flip(x_b, dims=[3])
out_o = m_grad(x_b)
out_f = m_grad(x_flip)
tot, cls_l, att_l, eac_l = criterion(out_o, y_b, y_b, 1.0, out_flip=out_f, eac_weight=0.15)
tot.backward()
assert m_grad.bsd_mid.gamma_sym.grad is not None and m_grad.bsd_mid.gamma_asym.grad is not None
assert m_grad.bsd_deep.gamma_sym.grad is not None and m_grad.bsd_deep.gamma_asym.grad is not None
assert m_grad.ddan.head_logits.grad is not None
assert all(h.conv_h.weight.grad is not None and h.conv_w.weight.grad is not None for h in m_grad.ddan.heads)
assert all(p.grad is not None for p in m_grad.classifier.parameters())
assert torch.isfinite(tot) and float(cls_l) > 0 and float(att_l) >= 0 and float(eac_l) >= 0

ema = ns['ModelEMA'](m_grad, decay=0.99)
ema.update(m_grad)
assert ema.updates == 1

# Kiểm tra MixUp & CutMix đồng bộ (v2)
for share in (0.0, 1.0):
    mix_cfg = {**cfg_default, 'mix_probability': 1.0, 'cutmix_share': share}
    xm, ya, yb, lam = ns['apply_synchronized_mix'](x_b, y_b, mix_cfg)
    assert xm.shape == x_b.shape and 0.0 <= lam <= 1.0

with torch.inference_mode():
    t_opt = ns['fit_temperature'](torch.randn(50, 7) * 2.0, torch.randint(0, 7, (50,)))
assert 0.05 <= t_opt <= 10.0
m_cal = ns['compute_metrics_from_logits'](torch.randn(50, 7), torch.randint(0, 7, (50,)))
assert set(m_cal) == {'nll', 'ece', 'accuracy', 'macro_f1', 'balanced_accuracy', 'composite'}
print('[OK] EAC 2-view loss, Sync MixUp/CutMix, BSD/DDAN gradients, EMA, Temperature Scaling, ECE verified.')

# 4. Kiểm tra Deduplication (MD5 + conflict + dHash split), Gray cache & End-to-End Smoke Run (cả MFN và EffB0)
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    data_root = tmp_path / 'fer2013'
    out_root = tmp_path / 'outputs'
    cache_dir = tmp_path / 'cache'
    rng = np.random.default_rng(123)

    base_img = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
    conflict_img = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
    for split, per_class in (('train', 12), ('test', 3)):
        for cname in ns['CLASS_NAMES']:
            cdir = data_root / split / cname
            cdir.mkdir(parents=True, exist_ok=True)
            for k in range(per_class):
                arr = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
                Image.fromarray(arr, mode='L').save(cdir / f'{cname}_{k:02d}.png')

    Image.fromarray(base_img, mode='L').save(data_root / 'train' / 'angry' / 'dup_a.png')
    Image.fromarray(base_img, mode='L').save(data_root / 'train' / 'angry' / 'dup_b.png')
    Image.fromarray(conflict_img, mode='L').save(data_root / 'train' / 'angry' / 'conflict_a.png')
    Image.fromarray(conflict_img, mode='L').save(data_root / 'train' / 'sad' / 'conflict_b.png')
    Image.fromarray(base_img, mode='L').save(data_root / 'test' / 'angry' / 'leak_test.png')
    near_img = base_img.copy()
    near_img[0, 0] = near_img[0, 0] + 1 if near_img[0, 0] < 255 else 254
    Image.fromarray(near_img, mode='L').save(data_root / 'test' / 'angry' / 'near_leak_test.png')

    for smoke_preset in ('mfn_sym_ddamfn_eac', 'effb0_sym_ddamfn_eac'):
        smoke_cfg = copy.deepcopy(cfg_default)
        smoke_cfg.update(ns['EXPERIMENT_PRESETS'][smoke_preset])
        smoke_cfg.update(
            experiment=smoke_preset,
            run_name=f'smoke_{smoke_preset}',
            data_dir=str(data_root),
            output_root=str(out_root),
            cache_dir=str(cache_dir),
            train_seeds=[42],
            image_size=112,
            pretrained=False,
            device='cpu',
            use_amp=False,
            num_workers=0,
            cache_workers=2,
            batch_size=8,
            epochs=2,
            warmup_epochs=1,
            eac_warmup_epochs=1,
            early_stop_patience=5,
            validation_fraction=0.25,
            clean_train_every=1,
            clean_train_max_samples=14,
            deduplicate_train=True,
        )
        ns['validate_config'](smoke_cfg)

        loaders, manifest, summary, cache = ns['build_data'](smoke_cfg, data_root, torch.device('cpu'))
        dedup = summary['deduplication']
        assert dedup['removed_same_label_exact_duplicates'] == 1, dedup
        assert dedup['removed_conflicting_label_exact_duplicates'] == 2, dedup

        if smoke_preset == 'mfn_sym_ddamfn_eac':
            ns['GRAY_CACHE_REGISTRY'].clear()
            _, manifest2, _, _ = ns['build_data'](smoke_cfg, data_root, torch.device('cpu'))
            assert ns['manifest_fingerprint'](manifest) == ns['manifest_fingerprint'](manifest2)
            print('[OK] Deduplication (MD5 + conflict + dHash StratifiedGroupKFold) & Gray disk cache verified.')

        if smoke_preset == 'effb0_sym_ddamfn_eac':
            # Kiểm tra Multi-Seed (2 seeds) + Ensemble logits + Ensemble final test evaluation
            smoke_cfg['train_seeds'] = [42, 43]
            run_dir = out_root / f'smoke_{smoke_preset}_ens'
            run_dir.mkdir(parents=True, exist_ok=True)
            res = ns['run_multi_seed_training'](smoke_cfg, data_root, run_dir, torch.device('cpu'))
            assert len(res['checkpoints']) == 2
            assert (run_dir / 'multi_seed_per_run.csv').is_file()
            assert (run_dir / 'multi_seed_summary.csv').is_file()
            assert (run_dir / 'val_logits_single.pt').is_file()
            assert (run_dir / 'val_logits_tta.pt').is_file()
            ns['visualize_bsd_and_eac'](res['best_model'], loaders['val'], torch.device('cpu'), run_dir, max_samples=3)
            assert (run_dir / 'ddan_eac_attention_maps.png').is_file()
            assert (run_dir / 'bsd_symmetry_maps.png').is_file()
            test_metrics = ns['evaluate_final_test'](
                run_dir, data_root, torch.device('cpu'), posthoc_tau=0.2, use_tta=False, checkpoints=res['checkpoints'],
            )
            assert 'accuracy' in test_metrics and 'macro_f1' in test_metrics and 'ece' in test_metrics
            breakdown = ns['pd'].read_csv(run_dir / 'test_ens2_breakdown.csv')
            assert set(breakdown['model']) == {'seed_42', 'seed_43', 'ensemble_2'}, breakdown
            ens_rows = breakdown[breakdown['model'] == 'ensemble_2'].set_index('subset')['n_images'].to_dict()
            assert ens_rows == {'all': 23, 'no_exact_duplicates': 22, 'no_near_duplicates': 21}, ens_rows
            print(f'[OK] Full Multi-Seed (2 seeds) + Ensemble smoke run ({smoke_preset}) + BSD/EAC plots + Test eval verified.')
        else:
            run_dir = out_root / f'smoke_{smoke_preset}'
            run_dir.mkdir(parents=True, exist_ok=True)
            res = ns['run_multi_seed_training'](smoke_cfg, data_root, run_dir, torch.device('cpu'))
            assert len(res['history_df']) == 2
            assert (run_dir / 'best_checkpoint.pth').is_file()
            assert (run_dir / 'history.csv').is_file()
            assert (res['history_df']['train_eac_loss'] >= 0).all()

            reloaded, loaded_payload = ns['load_trained_model'](run_dir / 'best_checkpoint.pth', torch.device('cpu'))
            assert loaded_payload['epoch'] == res['best_payload']['epoch']

            ns['visualize_bsd_and_eac'](reloaded, loaders['val'], torch.device('cpu'), run_dir, max_samples=3)
            assert (run_dir / 'ddan_eac_attention_maps.png').is_file()
            assert (run_dir / 'bsd_symmetry_maps.png').is_file()

            test_metrics = ns['evaluate_final_test'](run_dir, data_root, torch.device('cpu'), posthoc_tau=0.2, use_tta=False)
            assert 'accuracy' in test_metrics and 'macro_f1' in test_metrics and 'ece' in test_metrics
            breakdown = ns['pd'].read_csv(run_dir / 'test_breakdown.csv')
            assert set(breakdown['model']) == {'single'}, breakdown
            print(f'[OK] Full end-to-end smoke run ({smoke_preset}) + BSD/EAC plots + Test eval verified.')

    # 4b. Kiểm tra OFFICIAL_FER2013_SPLIT (Train=all train/, Val=PublicTest_*, Test=PrivateTest_*) + 10-Crop TTA
    tc_tf = ns['build_ten_crop_transform']({**cfg_default, 'image_size': 112, 'ten_crop_scale': 1.125})
    assert isinstance(tc_tf.transforms[-1], ns['TenCropToTensor'])
    assert tc_tf(Image.fromarray(base_img, mode='L')).shape == (10, 3, 112, 112)

    off_root = tmp_path / 'fer2013_official'
    for cname in ns['CLASS_NAMES']:
        (off_root / 'train' / cname).mkdir(parents=True, exist_ok=True)
        (off_root / 'test' / cname).mkdir(parents=True, exist_ok=True)
        for k in range(4):
            arr = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
            Image.fromarray(arr, mode='L').save(off_root / 'train' / cname / f'Training_{k:02d}.png')
        for k in range(2):
            arr = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
            Image.fromarray(arr, mode='L').save(off_root / 'test' / cname / f'PublicTest_{k:02d}.png')
        for k in range(2):
            arr = rng.integers(0, 256, size=(48, 48), dtype=np.uint8)
            Image.fromarray(arr, mode='L').save(off_root / 'test' / cname / f'PrivateTest_{k:02d}.png')

    Image.fromarray(base_img, mode='L').save(off_root / 'train' / 'angry' / 'Training_dup1.png')
    Image.fromarray(base_img, mode='L').save(off_root / 'train' / 'angry' / 'Training_dup2.png')
    Image.fromarray(base_img, mode='L').save(off_root / 'test' / 'angry' / 'PrivateTest_leak.png')
    Image.fromarray(near_img, mode='L').save(off_root / 'test' / 'angry' / 'PrivateTest_near.png')

    off_cfg = copy.deepcopy(cfg_default)
    off_cfg.update(ns['EXPERIMENT_PRESETS']['effb0_ddamfn_eac'])
    off_cfg.update(
        experiment='effb0_ddamfn_eac',
        run_name='smoke_official_fer2013',
        data_dir=str(off_root),
        output_root=str(out_root),
        cache_dir=str(cache_dir),
        official_fer2013_split=True,
        deduplicate_train=False,
        train_seeds=[42, 43],
        image_size=112,
        pretrained=False,
        device='cpu',
        use_amp=False,
        num_workers=0,
        cache_workers=2,
        batch_size=8,
        epochs=2,
        warmup_epochs=1,
        eac_warmup_epochs=1,
        early_stop_patience=5,
        clean_train_every=1,
        clean_train_max_samples=14,
    )
    ns['validate_config'](off_cfg)
    _, off_manifest, off_summary, _ = ns['build_data'](off_cfg, off_root, torch.device('cpu'))
    assert off_summary['train_size'] == 30, off_summary
    assert off_summary['val_size'] == 14, off_summary
    assert all('PublicTest_' in p for p in off_manifest.loc[off_manifest['split'] == 'val', 'path'])
    assert not any('PrivateTest_' in p for p in off_manifest['path'])

    off_run_dir = out_root / 'smoke_official_ens'
    off_run_dir.mkdir(parents=True, exist_ok=True)
    off_res = ns['run_multi_seed_training'](off_cfg, off_root, off_run_dir, torch.device('cpu'))
    off_test = ns['evaluate_final_test'](
        off_run_dir, off_root, torch.device('cpu'),
        posthoc_tau=0.0, use_tta=False, use_ten_crop=True, checkpoints=off_res['checkpoints'],
    )
    assert 'accuracy' in off_test and 'ten_crop' in off_test
    assert 'accuracy' in off_test['ten_crop'] and 'macro_f1' in off_test['ten_crop']
    for csv_name in ('privatetest_ens2_breakdown.csv', 'privatetest_ens2_10crop_breakdown.csv'):
        bd = ns['pd'].read_csv(off_run_dir / csv_name)
        assert set(bd['model']) == {'seed_42', 'seed_43', 'ensemble_2'}, bd
        rows = bd[bd['model'] == 'ensemble_2'].set_index('subset')['n_images'].to_dict()
        assert rows == {'all': 16, 'no_exact_duplicates': 15, 'no_near_duplicates': 14}, (csv_name, rows)
    print('[OK] Official FER2013 Split (Train/PublicTest/PrivateTest) + 10-Crop TTA verified.')

# 5. Bảo đảm không notebook gốc nào bị thay đổi
for p, digest in protected_notebooks.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, f'Protected notebook modified: {p}'
print('[OK] All existing notebooks remain 100% untouched.')
print('ALL CHECKS PASSED SUCCESSFULLY.')
