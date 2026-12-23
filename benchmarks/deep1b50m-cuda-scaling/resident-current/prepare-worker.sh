# Run inside the resident Figure 6 allocation before either implementation.
# Requires source_fbin, FER_CARDS and a fresh records/ directory.
py=/opt/conda/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=uuid,name --format=csv,noheader > records/cards.csv
test "$(wc -l < records/cards.csv)" = "$FER_CARDS"
test "$(grep -c 'RTX PRO 6000' records/cards.csv)" = "$FER_CARDS"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi topo -m > records/topology.txt
# Respect the host CPU allocation, excluding sibling threads. Record how
# many of the selected cores are local to each GPU before preparing data.
cores=$("$py" -IB cpu_binding.py "$FER_CARDS")
printf '%s\n' "$cores" > records/cpu-list.txt
taskset --cpu-list "$cores" "$py" -IB inputs.py prepare "$source_fbin" work records
