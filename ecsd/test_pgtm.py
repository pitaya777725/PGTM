import sys
sys.path.insert(0, '/home/gwj_sdc/zyh/z_guided/ecsd')
from pgtm_v2 import *
import torch, argparse
t = torch.randn(2, 5, 10)
gaps = compute_token_gap(t.argmax(-1), t, t, metric='abs_kl')
w = map_weights(gaps, tau=1.0, mode='exp_saturate')
print('Gaps:', gaps.shape)
print('Weights:', w.shape)
p = argparse.ArgumentParser()
add_pgtm_v2_args(p)
a = p.parse_args([])
print('PGTM v2 args OK:', a.pgtm_gap_metric)
print('ALL TESTS PASSED!')
