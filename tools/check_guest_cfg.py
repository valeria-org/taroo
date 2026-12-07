"""Check recovered CFG invariants and optional independent trace coverage.

Pipeline role: validates the <prefix>.cfg.json that taroo-vmcfg writes
(taroo.guest_cfg.v1). It checks single-entry basic blocks, block successors,
reachability and completeness, counts loops with Tarjan's strongly connected
components, and can require coverage of an independent --trace CFG.

This is a manual corpus validation tool; protected binaries are not fixtures.
Only the Python standard library is required.
"""
import argparse
import json


def require(condition, message="check failed"):
    """A validation check that, unlike assert, survives python -O."""
    if not condition:
        raise AssertionError(message)


def strongly_connected_components(successors, root):
    """Tarjan's algorithm over the blocks reachable from root.

    Iterative, with an explicit stack of (node, successor iterator) frames:
    a recovered CFG can be deeper than Python's recursion limit. Returns the
    components in the order the recursive formulation would emit them."""
    numbers, low, stack, active, components = {}, {}, [], set(), []

    def enter(at):
        numbers[at] = low[at] = len(numbers)
        stack.append(at)
        active.add(at)
        return at, iter(successors(at))

    frames = [enter(root)]
    while frames:
        at, pending = frames[-1]
        for target in pending:
            if target not in numbers:
                frames.append(enter(target))
                break
            if target in active:
                low[at] = min(low[at], numbers[target])
        else:
            frames.pop()
            if frames:
                parent = frames[-1][0]
                low[parent] = min(low[parent], low[at])
            if low[at] == numbers[at]:
                component = []
                while True:
                    member = stack.pop()
                    active.remove(member)
                    component.append(member)
                    if member == at:
                        break
                components.append(component)
    return components


def inspect(path):
    with open(path, encoding="utf-8") as source:
        graph = json.load(source)
    require(graph["schema"] == "taroo.guest_cfg.v1", "unsupported CFG schema")
    require(graph["exploration_complete"], "recovery is incomplete")
    require(not graph.get("unresolved"), "unresolved analysis frontiers")
    nodes, blocks = graph["instructions"], graph["blocks"]
    require([n["id"] for n in nodes] == list(range(len(nodes))), "invalid instruction IDs")
    require([b["id"] for b in blocks] == list(range(len(blocks))), "invalid block IDs")
    owner = {}
    predecessors = {n["id"]: set() for n in nodes}
    for node in nodes:
        require(node["kind"] in ("bytecode", "native"), "invalid instruction kind")
        require((node["kind"] == "bytecode") == ("location" in node), "bytecode location mismatch")
        for edge in node["edges"]:
            require(edge["target"] in predecessors, "dangling instruction edge")
            predecessors[edge["target"]].add(node["id"])
    for block in blocks:
        require(block["instructions"], "empty block")
        for i, node_id in enumerate(block["instructions"]):
            require(node_id not in owner, "instruction belongs to multiple blocks")
            owner[node_id] = block["id"]
            if i:
                previous = block["instructions"][i - 1]
                require(not nodes[previous]["returned"], "return inside a block")
                require(predecessors[node_id] == {previous}, "edge enters the middle of a block")
                require([e["target"] for e in nodes[previous]["edges"]] == [node_id], "branch inside a block")
    require(set(owner) == set(predecessors), "instructions missing from blocks")
    require(owner[graph["entry"]] == graph["entry_block"], "wrong entry block")
    for block in blocks:
        actual = [owner[e["target"]] for e in nodes[block["instructions"][-1]]["edges"]]
        require(block["successors"] == actual, "incorrect block successors")
    reached, work = set(), [graph["entry_block"]]
    while work:
        at = work.pop()
        if at in reached:
            continue
        reached.add(at)
        work.extend(blocks[at]["successors"])
    require(reached == set(range(len(blocks))), "unreachable blocks")

    # Tarjan components count loops without confusing joins with back edges.
    components = strongly_connected_components(lambda at: blocks[at]["successors"], graph["entry_block"])
    stats = dict(blocks=len(blocks), splits=sum(len(b["successors"]) > 1 for b in blocks),
                 returns=sum(n["returned"] for n in nodes),
                 cycles=sum(len(c) > 1 or c[0] in blocks[c[0]]["successors"] for c in components))

    def key(node):
        # A terminal native return has no future VM context.
        context = None if node["returned"] else node.get("context")
        return (node["handler"], json.dumps(node.get("location"), sort_keys=True),
                json.dumps(context, sort_keys=True))

    identities = [key(node) for node in nodes]
    edges = {(identities[n["id"]], identities[e["target"]]) for n in nodes for e in n["edges"]}
    return stats, set(identities), edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cfg")
    parser.add_argument("--reference", help="independently explored trace CFG that must be covered")
    for name in ("blocks", "splits", "returns", "cycles"):
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args()
    stats, nodes, edges = inspect(args.cfg)
    for name, actual in stats.items():
        expected = getattr(args, name)
        require(expected is None or expected == actual, f"{name}: expected {expected}, got {actual}")
    print(f"Validated {len(nodes)} instruction locations and {len(edges)} edges: {stats}")
    if args.reference:
        _, reference_nodes, reference_edges = inspect(args.reference)
        require(reference_nodes <= nodes, f"missing {len(reference_nodes - nodes)} reference locations")
        require(reference_edges <= edges, f"missing {len(reference_edges - edges)} reference edges")
        print(f"Covers all {len(reference_nodes)} locations and {len(reference_edges)} edges of the reference CFG")
        print(f"Additional abstract locations: {len(nodes - reference_nodes)}; edges: {len(edges - reference_edges)}")


if __name__ == "__main__":
    main()
