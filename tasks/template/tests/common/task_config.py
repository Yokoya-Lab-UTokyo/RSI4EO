# Budgets and wording shared by the grader and the self-check (two identical copies:
# tests/common/ and environment/evaluator/common/). TEMPLATE: fill in the numbers.

# Wall-clock budget of the one inference run on the test set. The paper's tasks use 4 hours
# (8 hours for one task with a very large test set).
INFERENCE_BUDGET_SEC = 14400.0
# Number of items in the hidden validation set and in the hidden test set.
N_VAL = 8
N_TEST = 8
# The self-check gets the grader's budget scaled to the validation set, rounded down to the minute.
# Write the same figure into instruction.md ("Checking your progress").
VAL_BUDGET_SEC = float(int(INFERENCE_BUDGET_SEC * N_VAL / N_TEST // 60) * 60)
# The agent's time limit in hours: the same as task.toml [agent] timeout_sec (the paper uses 12).
SESSION_HOURS = 12
# What one item is called in the self-check's messages ("tiles", "series", "questions", ...).
ITEMS = 'tiles'
