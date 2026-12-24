"""Adapt the engine's round job: make_job.py <engine job-finetune-round-lux.sh> <out>

One GPU per rank, Ti/Re/Os/H/He pseudopotentials, slower charge mixing for alloys, relaxations through
relax_round.py, and no failure exit when only some frames are left to resume.
"""

import sys
from pathlib import Path

EDITS = [
    ("pw_wrapper: ${REPO}/deployments/lux/launchers/_qe-step-lux.sh\n", "pw_wrapper: ${DFT_ROUNDS_DIR:?}/qe-step-rank-gpu.sh\n"),
    ("for el in W Ta Mo Cr Hf; do", "for el in W Ta Mo Cr Hf Ti Re Os; do"),
    ("  V: V.pbe-spnl-kjpaw_psl.1.0.0.UPF\n",
     "  V: V.pbe-spnl-kjpaw_psl.1.0.0.UPF\n  H: H.pbe-kjpaw_psl.1.0.0.UPF\n  He: He.pbe-kjpaw_psl.1.0.0.UPF\n"),
    ("mixing_beta: 0.3, electron_maxstep", "mixing_beta: 0.1, mixing_ndim: 12, electron_maxstep"),
    ('"${PY}" scripts/datasets/finetune_round0.py relax', '"${PY}" "${DFT_ROUNDS_DIR}/relax_round.py" relax'),
    ("pids=()\n", "pids=()\nlogs=()\n"),
    ("  pids+=($!)\n", '  pids+=($!)\n  logs+=("${log}")\n'),
    ('for p in "${pids[@]}"; do wait "${p}" || rc=1; done\n',
     'for i in "${!pids[@]}"; do\n'
     '  # exit 1 with a "done:" line = frames still unconverged; they resume in the next link\n'
     '  wait "${pids[$i]}" || grep -q "^\\[label\\] done:" "${logs[$i]}" || rc=1\n'
     "done\n"),
]
text = Path(sys.argv[1]).read_text()
for old, new in EDITS:
    if text.count(old) != 1:
        raise SystemExit(f"the engine job changed: {text.count(old)} matches for {old!r}")
    text = text.replace(old, new)
Path(sys.argv[2]).write_text(text)
