# Monitor logged decisions over time

Pass timestamped records and actual actions to the Python API. For a policy
bound to a label version, also pass the matching `label_version`.

```python
from datetime import datetime, timedelta, timezone
from calibroute.io import read_policy
from calibroute.models import PredictionRecord
from calibroute.monitor import monitor_windows

policy = read_policy("policy.json")
events = [
    (datetime(2026, 1, 1, tzinfo=timezone.utc), PredictionRecord("a", 0.98, True), "accept"),
    (datetime(2026, 1, 2, tzinfo=timezone.utc), PredictionRecord("b", 0.96), "accept"),
]
for report in monitor_windows(events, policy, window=timedelta(days=1), max_risk=0.1):
    print(report["start"], report["shift"]["shift_status"], report["outcomes"]["verdict"])
```

Windows start at multiples of the duration since the Unix epoch. Start is
inclusive and end is exclusive. Empty windows are omitted. Supply unique IDs
and timezone-aware timestamps. Rerun with updated records as labels arrive.

Each window compares all scores to the policy reference using the same
batch-size rules as routing. Outcome bounds use logged acceptances, including
pending labels. A shift alert describes one window. Repeated checks can
increase false alarms, and stable scores cannot establish stable error rates.
