#!/usr/bin/env bash
# Rerun every table script from the committed run records and compare each output,
# byte for byte, with the table in results/. Needs no GPU; about one minute.
#   bash experiments/rerun_tables.sh        (from the repository root)
# Then check that the records and tables are the committed ones:
#   sha256sum -c SHA256SUMS --quiet
set -u
PY=${PYTHON:-python}
OUT=$(mktemp -d)
fail=0
check() {  # check <committed table> <script> <records folder>
    local want=$1 script=$2 records=$3 got
    got="$OUT/$(basename "$want")"
    if ! "$PY" "$script" "$records" > "$got" 2> "$got.err"; then
        echo "ERROR $want ($script failed; see $got.err)"; fail=1
    elif cmp -s "$got" "$want"; then
        echo "SAME  $want"
    else
        echo "DIFF  $want (diff $got $want)"; fail=1
    fi
}
check results/baseline_table.md         experiments/baseline_table.py   results
check results/w13/w13_table.md          experiments/w13_table.py        results
check results/w14/w14_table.md          experiments/w14_table.py        results
check results/w14b/w14b_table.md        experiments/w14b_table.py       results
check results/paper/paper_analysis.md   experiments/paper_analysis.py   results
check results/paper/efficiency_table.md experiments/efficiency_table.py results
check results/paper/review_analysis.md  experiments/review_analysis.py  results
check results/pc/pc_table.md            experiments/pc_table.py         results/pc
check results/xover/xover_table.md      experiments/xover_table.py      results/xover
# paper_analysis.py also rewrites Figure 1 in place. Its bytes match SHA256SUMS only with the
# locked matplotlib (requirements-lock.txt); restore it with: git checkout -- results/paper
exit $fail
