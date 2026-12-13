"""
Water Jug Problem - State Space Search (BFS & DFS)

Problem:
    Two jugs, A and B, have fixed capacities and no measuring marks.
    Starting with both empty, reach a state where either jug holds exactly
    the target amount of water.

State representation:
    A state is a tuple (a, b): the litres currently in jug A and jug B.
    Initial state: (0, 0)
    Goal state:    any (a, b) where a == target or b == target

Operators (legal moves):
    1. Fill A completely            (a, b) -> (capA, b)
    2. Fill B completely            (a, b) -> (a, capB)
    3. Empty A                      (a, b) -> (0, b)
    4. Empty B                      (a, b) -> (a, 0)
    5. Pour A -> B until B is full or A is empty
    6. Pour B -> A until A is full or B is empty
"""

from collections import deque
from math import gcd


def get_successors(state, cap_a, cap_b):
    """Return every (next_state, action_description) reachable in one move."""
    a, b = state
    successors = []

    # Fill operations
    successors.append(((cap_a, b), f"Fill Jug A ({cap_a}L)"))
    successors.append(((a, cap_b), f"Fill Jug B ({cap_b}L)"))

    # Empty operations
    successors.append(((0, b), "Empty Jug A"))
    successors.append(((a, 0), "Empty Jug B"))

    # Pour A -> B
    pour = min(a, cap_b - b)
    successors.append(((a - pour, b + pour), f"Pour {pour}L from A into B"))

    # Pour B -> A
    pour = min(b, cap_a - a)
    successors.append(((a + pour, b - pour), f"Pour {pour}L from B into A"))

    # Drop moves that don't change the state
    return [(s, act) for s, act in successors if s != state]


def is_goal(state, target):
    return target in state


def build_path(parent, goal):
    """Walk back through the parent map to rebuild the solution path."""
    path = []
    node = goal
    while node is not None:
        prev, action = parent[node]
        path.append((node, action))
        node = prev
    path.reverse()
    return path


def bfs(cap_a, cap_b, target):
    """Breadth-First Search: guarantees the shortest sequence of moves."""
    start = (0, 0)
    parent = {start: (None, "Start (both jugs empty)")}
    queue = deque([start])
    explored = 0

    while queue:
        state = queue.popleft()
        explored += 1
        if is_goal(state, target):
            return build_path(parent, state), explored

        for nxt, action in get_successors(state, cap_a, cap_b):
            if nxt not in parent:          # not visited yet
                parent[nxt] = (state, action)
                queue.append(nxt)

    return None, explored


def dfs(cap_a, cap_b, target):
    """Depth-First Search: finds a solution, not necessarily the shortest."""
    start = (0, 0)
    parent = {start: (None, "Start (both jugs empty)")}
    stack = [start]
    explored = 0

    while stack:
        state = stack.pop()
        explored += 1
        if is_goal(state, target):
            return build_path(parent, state), explored

        # Reverse so moves are tried in the natural order (Fill A first, ...)
        for nxt, action in reversed(get_successors(state, cap_a, cap_b)):
            if nxt not in parent:
                parent[nxt] = (state, action)
                stack.append(nxt)

    return None, explored


def is_solvable(cap_a, cap_b, target):
    """A target is reachable iff it fits in a jug and is a multiple of gcd."""
    return target <= max(cap_a, cap_b) and target % gcd(cap_a, cap_b) == 0


def print_solution(name, path, explored, cap_a, cap_b):
    print(f"\n{'=' * 60}")
    print(f" {name}")
    print(f"{'=' * 60}")
    if path is None:
        print(" No solution found.")
        print(f" States explored: {explored}")
        return

    print(f" {'Step':<6}{'Jug A':>7}{'Jug B':>7}   Action")
    print(f" {'-' * 56}")
    for i, ((a, b), action) in enumerate(path):
        print(f" {i:<6}{a:>5}/{cap_a:<2}{b:>4}/{cap_b:<2}  {action}")
    print(f" {'-' * 56}")
    print(f" Moves to goal:   {len(path) - 1}")
    print(f" States explored: {explored}")
    transitions = " -> ".join(str(s) for s, _ in path)
    print(f" State sequence:  {transitions}")


def read_int(prompt, default):
    raw = input(f"{prompt} [default {default}]: ").strip()
    if not raw:
        return default
    value = int(raw)
    if value < 0:
        raise ValueError("Value must be non-negative.")
    return value


def main():
    print("WATER JUG PROBLEM - State Space Search")
    try:
        cap_a = read_int("Capacity of Jug A", 4)
        cap_b = read_int("Capacity of Jug B", 3)
        target = read_int("Target amount", 2)
    except ValueError as e:
        print(f"Invalid input: {e}")
        return

    if cap_a == 0 or cap_b == 0:
        print("Jug capacities must be greater than zero.")
        return

    print(f"\nJug A = {cap_a}L, Jug B = {cap_b}L, Target = {target}L")
    if not is_solvable(cap_a, cap_b, target):
        print(f"Not solvable: target must be <= {max(cap_a, cap_b)} and a "
              f"multiple of gcd({cap_a}, {cap_b}) = {gcd(cap_a, cap_b)}.")

    path, explored = bfs(cap_a, cap_b, target)
    print_solution("BFS (Breadth-First Search) - shortest path",
                   path, explored, cap_a, cap_b)

    path, explored = dfs(cap_a, cap_b, target)
    print_solution("DFS (Depth-First Search)", path, explored, cap_a, cap_b)


if __name__ == "__main__":
    main()
