import sys
path = '/home/gwj_sdc/zyh/z_guided/train_opsd.py'
with open(path) as f:
    lines = f.readlines()

# 1. Add PGTM v2 args after the blank line after PGTM section
for i, line in enumerate(lines):
    if 'pgtm_mode' in line:
        # Find the next blank line that separates this arg group
        for j in range(i+1, min(i+8, len(lines))):
            if lines[j].strip() == '' and not lines[j+1].strip().startswith('#'):
                continue
            if lines[j].strip() == '' and lines[j+1].strip().startswith('#'):
                insert_at = j
                new_args = [
                    '\n    # PGTM v2 (Enhanced options)\n',
                    '    p.add_argument( --pgtm_v2, action=store_true, help=Enable enhanced PGTM v2)\n',
                    '    p.add_argument(--pgtm_gap_metric, type=str, default=abs_kl, choices=[abs_kl,kl_div,js_div,maxprob_shift], help=Gap metric)\n',
                    '    p.add_argument(--pgtm_weight_mode, type=str, default=exp_saturate, choices=[linear,exp_saturate,sigmoid,topk,rank,norm], help=Weight function)\n',
                    '    p.add_argument(--pgtm_loss_type, type=str, default=pgtm, choices=[pgtm,jsd,combined], help=Loss type)\n',
                    '    p.add_argument(--pgtm_weight_jsd, type=float, default=0.0, help=JSD coeff for combined loss)\n',
                    '    p.add_argument(--use_antisigned, action=store_true, help=Use AntiSD signed baseline)\n',
                ]
                for new_line in reversed(new_args):
                    lines.insert(insert_at, new_line)
                print('[1/3] Added PGTM v2 args at line', insert_at+1)
                break
        break

# 2. Add PGTM v2 loss branch before use_pgtm
for i, line in enumerate(lines):
    if 'if getattr(args, \use_pgtm\, False):' in line:
        indent = '    '
        new_branch = [
            f'{indent}# PGTM v2 (Enhanced)\n',
            f'{indent}if getattr(args, \pgtm_v2\, False):\n',
            f'{indent}    loss, _, _ = pgtm_loss_v2(\n',
            f'{indent}        student_logits=s_logits,\n',
            f'{indent}        teacher_hint_logits=t_logits,\n',
            f'{indent}        teacher_blind_logits=b_logits,\n',
            f'{indent}        labels=comp_labels,\n',
            f'{indent}        gap_metric=getattr(args, \pgtm_gap_metric\, \abs_kl\),\n',
            f'{indent}        weight_mode=getattr(args, \pgtm_weight_mode\, \exp_saturate\),\n',
            f'{indent}        tau=getattr(args, \pgtm_tau\, 1.0),\n',
            f'{indent}        token_clip=args.jsd_token_clip,\n',
            f'{indent}        loss_type=getattr(args, \pgtm_loss_type\, \pgtm\),\n',
            f'{indent}        pgtm_weight=1.0,\n',
            f'{indent}        jsd_weight=getattr(args, \pgtm_weight_jsd\, 0.0),\n',
            f'{indent}    )\n',
            f'{indent}elif getattr(args, \use_antisigned\, False):\n',
            f'{indent}    loss = antisigned_loss(\n',
            f'{indent}        student_logits=s_logits,\n',
            f'{indent}        teacher_hint_logits=t_logits,\n',
            f'{indent}        teacher_blind_logits=b_logits,\n',
            f'{indent}        labels=comp_labels,\n',
            f'{indent}        token_clip=args.jsd_token_clip,\n',
            f'{indent}    )\n',
            f'{indent}elif getattr(args, \use_pgtm\, False):\n',
        ]
        for new_line in reversed(new_branch):
            lines.insert(i, new_line)
        print('[2/3] Updated loss branch at line', i+1)
        break

with open(path, 'w') as f:
    f.writelines(lines)

import py_compile
try:
    py_compile.compile(path, doraise=True)
    print('Syntax check: OK!')
except Exception as e:
    print(f'Syntax check: {e}')

print('Done!')
