"""Write the child genes of a replay's answers (arms and draws chosen) and list the distinct ones to train."""
import ast, json, os, re, sys
P, models, out = sys.argv[1], sys.argv[2], sys.argv[3]   # variant dir, models dir, output dir
arms, draws, model = sys.argv[4], [int(d) for d in sys.argv[5].split(",")], sys.argv[6]
FUN = ("get_architecture_kwargs", "get_xqc_kwargs")

def funcs(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    lines = code.splitlines()
    return {n.name: "\n".join(lines[n.lineno - 1:n.end_lineno]) for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in FUN}

def settings(text):
    out = {}
    for name, src in funcs(text).items():
        value = ast.parse(src).body[0].body[-1].value
        out.update({kw.arg: ast.literal_eval(kw.value) for kw in value.keywords} if isinstance(value, ast.Call)
                   else ast.literal_eval(value))
    return out

os.makedirs(out, exist_ok=True)
rows, first = [], {}
for path in (l.strip() for l in open(os.path.join(P, "list_%s.txt" % model)) if l.strip()):
    r = json.load(open(path))
    m = re.match(r"rc([NSCV])(\d+)d(\d+)", r["child"])
    arm, idx, draw = m.group(1), int(m.group(2)), int(m.group(3))
    if arm not in arms or draw not in draws:
        continue
    answer = json.load(open(os.path.join(P, "answers_" + model, r["id"] + ".json")))
    block = re.search(r"```(?:python)?\s*\n(.*?)```", answer.get("generated_text") or "", re.S)
    returned = funcs(block.group(1)) if block else {}
    parent_text = open(os.path.join(models, "network_%s.py" % r["parent"])).read()
    parts = parent_text.split("# --OPTION--")
    changed = False
    for name, src in returned.items():
        for k, part in enumerate(parts):
            if k and name in funcs(part):
                if ast.dump(ast.parse(funcs(part)[name])) != ast.dump(ast.parse(src)):
                    changed = True
                note = part.split("def " + name)[0]
                parts[k] = note + src + "\n"
    gene = "mv%s%02dd%d" % (arm, idx, draw)
    if not changed:
        rows.append((gene, arm, r["parent"], draw, "", "parent"))   # no valid change: the child is the parent
        continue
    text = "# --OPTION--".join(parts)
    key = json.dumps(settings(text), sort_keys=True)
    with open(os.path.join(models, "network_%s.py" % gene), "w") as f:
        f.write(text)
    train = first.setdefault(key, gene)
    rows.append((gene, arm, r["parent"], draw, train, "child"))
with open(os.path.join(out, "children.tsv"), "w") as f:
    for row in rows:
        f.write("\t".join(map(str, row)) + "\n")
to_train = sorted(set(r[4] for r in rows if r[4]))
open(os.path.join(out, "to_train.txt"), "w").write("\n".join(to_train) + "\n")
print(len(rows), "children,", sum(1 for r in rows if r[5] == "parent"), "unchanged,", len(to_train), "distinct to train")
