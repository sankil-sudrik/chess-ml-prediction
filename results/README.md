# Results

- `final_test.txt`: EloSight on the test split, scored once.
- `validation_*.json`: each step compared with the one before it, on the same 20,000 validation positions.
- `training_history/`: per-epoch numbers for every run, in order.

In `training_history/1_first_gru.json`, the `move_top*_accuracy` values are correct moves per batch of 64, not
fractions, because of a bug that was fixed later. The true top-1 accuracy of that model is 10.84%.
