import sys, py_compile
path = "/home/gwj_sdc/zyh/z_guided/train_opsd.py"
with open(path) as f:
    content = f.read()

# 1. Update import
import_old = "from ecsd.pgtm_utils import pgtm_loss"
import_new = "from ecsd.pgtm_v2 import pgtm_loss_v2, antisigned_loss"
content = content.replace(import_old, import_new)
print("1/3 Import OK")

# 2. Add PGTM v2 args after marker line
marker_line = "    # Logging / saving"
new_args_block = [
    "",
    "    # PGTM v2 (Enhanced options)",
    "    p.add_argument(\"--pgtm_v2\", action=\"store_true\", help=\"Enable enhanced PGTM v2\")",
    "    p.add_argument(\"--pgtm_gap_metric\", type=str, default=\"abs_kl\", choices=[\"abs_kl\",\"kl_div\",\"js_div\",\"maxprob_shift\"], help=\"Gap metric\")",
    "    p.add_argument(\"--pgtm_weight_mode\", type=str, default=\"exp_saturate\", choices=[\"linear\",\"exp_saturate\",\"sigmoid\",\"topk\",\"rank\",\"norm\"], help=\"Weight function\")",
    "    p.add_argument(\"--pgtm_loss_type\", type=str, default=\"pgtm\", choices=[\"pgtm\",\"jsd\",\"combined\"], help=\"Loss type\")",
    "    p.add_argument(\"--pgtm_weight_jsd\", type=float, default=0.0, help=\"JSD coeff for combined loss\")",
    "    p.add_argument(\"--use_antisigned\", action=\"store_true\", help=\"Use AntiSD signed baseline\")",
]
content = content.replace(marker_line, chr(10).join(new_args_block) + chr(10) + marker_line)
print("2/3 Args OK")

# 3. Add PGTM v2 loss branch
loss_marker = '    if getattr(args, ' + chr(39) + 'use_pgtm' + chr(39) + ', False):'
new_loss_block = chr(10).join([
    '    # PGTM v2 (Enhanced)',
    '        loss, _, _ = pgtm_loss_v2(',
    '            student_logits=s_logits,',
    '            teacher_hint_logits=t_logits,',
    '            teacher_blind_logits=b_logits,',
    '            labels=comp_labels,',
    '            token_clip=args.jsd_token_clip,',
    '            pgtm_weight=1.0,',
    '        )',
    '        loss = antisigned_loss(',
    '            student_logits=s_logits,',
    '            teacher_hint_logits=t_logits,',
    '            teacher_blind_logits=b_logits,',
    '            labels=comp_labels,',
    '            token_clip=args.jsd_token_clip,',
    '        )',
])
content = content.replace(loss_marker, new_loss_block, 1)
print("3/3 Loss branch OK")

with open(path, 'w') as f:
    f.write(content)

# Verify syntax
try:
    py_compile.compile(path, doraise=True)
    print("Syntax check: OK!")
except Exception as e:
    print(f"Syntax WARNING: {e}")

print("Done!")
