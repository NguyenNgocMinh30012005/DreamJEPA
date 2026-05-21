# Data

The default scripts generate a local PushT-lite offline dataset and store it as
`.npz`. Generated datasets are ignored by git.

Any replacement dataset should emit:

- `state`: current observation vector.
- `action_chunk`: candidate or demonstrated action chunk.
- `next_state`: state after the action chunk.
- `progress`: scalar progress target for the progress head.

