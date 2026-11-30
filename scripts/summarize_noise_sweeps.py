"""Consolidated noise-variant table: hard-coded (harder + base) / LLM single-turn / LLM multi-turn."""
import glob, os, re, sys
VARIANTS = ["action_noise_5mm", "action_noise_10mm", "action_noise_20mm", "action_bias_10mm", "action_bias_20mm"]
def heur(prefix, task):
    out = {}
    for v in VARIANTS:
        ds = glob.glob(f"outputs/current/noise_variants/{prefix}_{v}/*/*/*{task}*_{v}/trial_*") + glob.glob(f"outputs/current/noise_variants/{prefix}_*+{v}/*/*/*{task}*+{v}/trial_*")
        if not ds: continue
        n = len(ds); ok = sum(d.endswith("taskcompleted_1") for d in ds)
        out[v] = (ok, n)
    return out
def llm(prefixes, task):
    out = {}
    for v in VARIANTS:
        for p in prefixes:  # later prefixes override (reruns)
            for s in glob.glob(f"outputs/current/noise_variants/{p}_{v}/*/*/*{task}*_{v}/summaries.txt"):
                if not glob.glob(os.path.join(os.path.dirname(s), "aaa_done_flag*")): continue
                txt = open(s).read()
                m = re.search(r"Task completed: *\n *([\d.]+)/([\d.]+)/(\d+)", txt)
                n = int(re.search(r"Total number of trials: (\d+)", txt).group(1))
                reg = re.search(r"Average regenerations: ([\d.]+)", txt)
                out[v] = (int(m.group(3)), n, float(reg.group(1)) if reg else None)
    return out
def pct(t):
    return f"{t[0]}/{t[1]}" if t else "-"
for task in ["cube_lifting", "cube_stack"]:
    print(f"\n## {task}")
    rows = [
        ("hard-coded, harder preset (n=30)", heur("heur_noise_20261130", task)),
        ("hard-coded, base task (n=30)", heur("heur_noisebase_20261130", task)),
        ("LLM sonnet single-turn (n=10)", llm(["claude_noise1t_20261130"], task)),
        ("LLM sonnet multi-turn (n=10)", llm(["claude_noisemt_20261130", "claude_noisemt2_20261130"], task)),
    ]
    print("| cell | " + " | ".join(v.replace("action_", "") for v in VARIANTS) + " |")
    print("|---|" + "---|" * len(VARIANTS))
    for name, d in rows:
        print(f"| {name} | " + " | ".join(pct(d.get(v)) for v in VARIANTS) + " |")
    mt = rows[3][1]
    print("multi-turn avg regenerations: " + ", ".join(f"{v.replace('action_','')}={mt[v][2]}" for v in VARIANTS if v in mt))
