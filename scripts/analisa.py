import csv, sys, statistics as st
def carrega(n):
    try: rows = list(csv.DictReader(open(n + '.csv')))[1:]   # descarta o passo 1
    except FileNotFoundError: return None
    return {k: [float(r[k]) for r in rows] for k in ['total_ms','compute_ms','exposed_comm_ms','wait_ms']}
seq = int(sys.argv[1]) if len(sys.argv) > 1 else 14
for n in sys.argv[2:]:
    d = carrega(n)
    if not d: print(f'{n:18s} nao encontrado'); continue
    m = {k: st.mean(v) for k, v in d.items()}
    print(f"{n:18s} total {m['total_ms']:8.0f}  compute {m['compute_ms']:8.0f}  comm {m['exposed_comm_ms']:7.0f}  "
          f"wait {m['wait_ms']:6.1f}  std {st.pstdev(d['total_ms']):6.0f}  ms/seq {m['total_ms']/seq:7.1f}")
