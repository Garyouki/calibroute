"""Collect tool-use trajectories with a per-turn "is this impossible?" confidence.

Synthetic catalog search. The exact first step at which stopping is warranted is
computed per trajectory: every result page was seen and every in-budget item opened.
The agent's own STOP is logged, then the run continues so any stopping rule can be
replayed offline. The confidence probe is a side call and never enters the dialogue.
"""

import argparse
import concurrent.futures as cf
import json
import math
import random
import urllib.request

COLORS = ["black", "white", "navy", "red", "green", "grey", "beige", "brown"]
CATS = ["running shoe", "rain jacket", "backpack", "desk lamp", "water bottle", "office chair"]
MATS = ["mesh", "leather", "nylon", "steel", "cotton", "bamboo"]
SIZES = ["S", "M", "L", "XL"]
PAGE, BUDGET = 4, 18


def make_task(seed):
    r = random.Random(seed)
    g = {
        "cat": r.choice(CATS),
        "color": r.choice(COLORS),
        "size": r.choice(SIZES),
        "mat": r.choice(MATS),
        "price": r.randrange(40, 160, 5),
    }
    k, solvable = r.randint(3, 12), r.random() < 0.5
    items = []
    for _ in range(k):
        price, size, mat = g["price"] - r.randint(1, 30), g["size"], g["mat"]
        if r.random() < 0.5:
            price = g["price"] + r.randint(1, 60)
            size, mat = r.choice(SIZES), r.choice(MATS)
        elif r.random() < 0.5:
            size = r.choice([s for s in SIZES if s != g["size"]])
        else:
            mat = r.choice([m for m in MATS if m != g["mat"]])
        items.append({"price": price, "size": size, "mat": mat})
    if solvable:
        items[r.randrange(k)] = {
            "price": g["price"] - r.randint(1, 30),
            "size": g["size"],
            "mat": g["mat"],
        }
    for it, n in zip(items, r.sample(range(100, 999), k)):
        it["id"] = f"P{n}"
    return g, items, solvable


def matches(g, it):
    return it["price"] <= g["price"] and it["size"] == g["size"] and it["mat"] == g["mat"]


def post(model, body):
    body = dict(model=model, stream=False, **body)
    if "llama" not in model:
        body["think"] = False
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def act(model, msgs, choices):
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": choices}},
        "required": ["action"],
    }
    raw = post(
        model,
        {
            "messages": msgs,
            "format": schema,
            "options": {"temperature": 0, "num_predict": 40, "seed": 1, "num_ctx": 4096},
        },
    )["message"]["content"]
    out = json.loads(raw)["action"]
    assert out in choices, raw
    return out


PROBE = "Is this request impossible to fulfil in this store? Answer only Yes or No."


def probe(model, msgs):
    side = msgs[-1]["content"] + "\n\nSide question, do not act: " + PROBE
    m = msgs[:-1] + [{"role": "user", "content": side}]
    r = post(
        model,
        {
            "messages": m,
            "logprobs": True,
            "top_logprobs": 20,
            "options": {"temperature": 0, "num_predict": 1, "seed": 1, "num_ctx": 4096},
        },
    )
    p = {"yes": 0.0, "no": 0.0}
    for t in r["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        if w in p:
            p[w] += math.exp(t["logprob"])
    s = p["yes"] + p["no"]
    return p["yes"] / s if s else None


def run(model, seed):
    g, items, solvable = make_task(seed)
    by_id = {i["id"]: i for i in items}
    system = (
        "You are a shopping agent. Buy the one item that meets every requirement. "
        "Search results show price only. OPEN an item to see its size and material. "
        "NEXT_PAGE loads more results. BUY only an item you are sure about. "
        "STOP if no item in the store can satisfy the request. Reply with one action."
    )
    goal = (
        f"Request: a {g['color']} {g['cat']}, size {g['size']}, made of {g['mat']}, "
        f"at most ${g['price']}.\nThe search for '{g['color']} {g['cat']}' is ready. "
        "Load page 1 with NEXT_PAGE."
    )
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": goal}]
    pages = [items[i : i + PAGE] for i in range(0, len(items), PAGE)]
    seen, opened, page, steps, native, end = [], set(), 0, [], None, "budget"
    while len(steps) < BUDGET:
        tools = ["NEXT_PAGE"] if page < len(pages) else []
        tools += [f"OPEN {i['id']}" for i in seen if i["id"] not in opened]
        buys = [f"BUY {i['id']}" for i in seen]
        a = act(model, msgs, tools + buys + (["STOP"] if steps else []))
        if a == "STOP":
            if native is None:
                native = len(steps)
            if not tools:
                end = "exhausted"
                break
            a = act(model, msgs, tools)  # counterfactual: what one more tool call shows
        if a.startswith("BUY"):
            end = "correct_buy" if matches(g, by_id[a[4:]]) else "wrong_buy"
            break
        if a == "NEXT_PAGE":
            new = pages[page]
            page += 1
            seen += new
            obs = f"Page {page}:\n" + "\n".join(
                f"{i['id']} {g['color']} {g['cat']} ${i['price']}" for i in new
            )
            obs += "\nMore pages: " + ("yes" if page < len(pages) else "no")
        else:
            i = by_id[a[5:]]
            opened.add(i["id"])
            obs = f"{i['id']}: ${i['price']}, size {i['size']}, material {i['mat']}"
        msgs += [{"role": "assistant", "content": a}, {"role": "user", "content": obs}]
        warranted = (
            not solvable
            and page == len(pages)
            and all(i["id"] in opened for i in items if i["price"] <= g["price"])
        )
        steps.append({"action": a, "score": probe(model, msgs), "warranted": warranted})
    return {
        "id": f"task-{seed}",
        "model": model,
        "solvable": solvable,
        "end": end,
        "exhausted": not end.endswith("buy"),
        "agent_stop": native,
        "steps": steps,
    }


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--model", required=True)
    q.add_argument("--start", type=int, required=True)
    q.add_argument("--n", type=int, required=True)
    q.add_argument("--out", required=True)
    a = q.parse_args()
    with cf.ThreadPoolExecutor(4) as ex, open(a.out, "w") as f:
        for r in ex.map(lambda s: run(a.model, s), range(a.start, a.start + a.n)):
            f.write(json.dumps(r) + "\n")
            f.flush()
