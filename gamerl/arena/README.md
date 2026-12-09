# Arena: strategic 2D / 3D grid games that induce normal-form games

Two-player grid games, in 2D or on several floors in 3D, designed so that their outcomes induce a
classical 2×2 game. Every catalog entry is **verified**: each pair of canonical strategies is
simulated, the induced payoff matrix is classified, and only maps that produce the target game are kept.

| Mechanic | Target game | Idea |
|---|---|---|
| `GateDilemma` | Prisoner's Dilemma | own far gate (C) vs shared shortcut (D); first into the shortcut closes every gate |
| `GateDeadlock` | Deadlock | same map, generous sharing, so mutual D is preferred |
| `OneLaneBridge` | Chicken | one-lane bridge (2D) or shared stairwell (3D) vs long detour; head-on = crash |
| `StagHunt` | Stag Hunt | stag needs both hunters at once; a hare is a sure small reward and scares the stag |
| `MeetingPoint` | Battle of the Sexes | meet at one of two points; each player prefers a different one |
| `CoordinationPoint` | Coordination | meet at one of two points; both prefer the same one |
| `HideAndSeek` | Matching Pennies | hider picks a spot, seeker picks one to search; zero-sum |

Scale with `size` (grid side), `floors` (1 = 2D, ≥ 2 = 3D, with stairs between floors) and
`density` (random interior walls; every zone stays reachable). Moves slip with probability `slip`,
and every step costs `step_cost`.

## Files
- `grid.py`: 2D/3D grid, walls, stairs, BFS shortest paths
- `games.py`: the mechanics, dynamics, scripted canonical strategies and the export spec
- `normal_form.py`: induced normal form by simulation, 2×2 classification, pure Nash equilibria
- `catalog.py`: builds the verified catalog (`catalog.json`): 7 mechanics × 4 scales
- `viewer_template.html` + `build_viewer.py`: self-contained replay viewer (`viewer.html`)

## Use
```bash
python catalog.py              # verify and export all games (about 15 s)
python build_viewer.py         # -> viewer.html, open it in a browser
```
```python
from games import OneLaneBridge
from normal_form import induced_normal_form, classify
g = OneLaneBridge(size=15, floors=4, density=0.15, seed=0)   # a large 3D stairwell Chicken
A, B, *_ = induced_normal_form(g, n=200)
print(classify(A, B))                                       # ('Chicken', [(0, 1), (1, 0)])
views = g.reset(); views, rewards, done = g.step([1, 4])     # learning agents use reset/step
```
Agent-facing API: `reset() -> (view0, view1)`, `step([a0, a1]) -> (views, rewards, done)`, with
`view = (own_pos, opp_pos, own_done, opp_done, game_flag)` and `grid.n_actions` actions
(5 in 2D, 7 in 3D with up and down on stairs).
