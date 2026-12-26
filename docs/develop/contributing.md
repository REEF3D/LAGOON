--8<-- "CONTRIBUTING.md"

## Speed

What makes LAGOON slow is mostly something read or made more often than needed. `tests/core/test_speed.py`
and `tests/gui/test_window_speed.py` count that (not the time, which differs from run to run): how often a
bed is read for its extent, how often a panel is made while a case opens. Add to them when you make
something faster.

To measure, before and after a change:

```bash
python tools/benchmark_large.py make /tmp/large --nx 2500 --ny 1600     # 4 million points
python tools/benchmark_window.py /tmp/large/Large.lagoon --tools
python tools/benchmark_window.py CASE --profile reload                  # where a step spends it
```

Three rules that come from what was slow: read frames in the loader, not in the window's thread
(`DataManager.quick_to_read` says which are small enough); let changes that belong together arrive together
(`Scene.together`); and go through a large grid in pieces.
