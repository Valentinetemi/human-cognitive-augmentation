# Neural Workbench v0.2

Open index.html in a modern browser. No dependencies or server required.

## Controls
Select and drag neurons; add on blank canvas; connect two neurons; select a synapse to change its weight; delete nodes or edges; stimulate a node. Run, pause or step the simulation. Export model state and recorded observations as JSON.

## Models
- LIF: leaky voltage dynamics, instantaneous voltage increments on arrival, 8 ms propagation delay, 3 ms refractory period. Bidirectional connections. Moving dots represent queued simulated events.
- Associative memory: bipolar states and symmetric Hebbian weights with fixed divisor 4; seeded random asynchronous updates. Re-encode after topology edits before interpreting recall accuracy. Manual weight edits change the model. Random regular preset preserves initial degrees; arbitrary edits need not preserve them.

Dragging changes visual positions only, not connectivity or propagation delay. The two modes are separate simplified models, not a simulation of biological memory enhancement. Browser interaction testing remains pending. JSON exports are exploratory records, not validated experimental results.
