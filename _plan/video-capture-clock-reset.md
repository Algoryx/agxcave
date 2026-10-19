# Video capture across episode resets

## Goal

Keep recording every episode when the simulation clock rewinds, including when
the next episode is shorter than the previous one.

AGX's simulation-synchronized video capture retains its previous capture
timestamp across an environment reset. Rewinding only the simulation clock makes
capture wait until simulation time passes the previous episode's endpoint. A
shorter episode therefore contributes no frames, while a longer episode records
only its final portion.

## Implementation Steps

1. Add `SimulationContext.reset_sim_and_capture_time()` to rewind the simulation clock and reset
   the existing video capture scheduler when it uses simulation time.
2. Route both existing clock rewinds in `InteractiveScene.post_reset_relaxation()`
   through that method: before settling and in its final cleanup.
3. Exercise actual AGX rendering and FFmpeg recording across unequal episode
   lengths, with and without rendered settling.
4. Check the headless reset path and clock cleanup when settling raises.

## Verification

The native regression uses a static box at 60 physics steps/second and captures
at 30 FPS. Its episodes last 60, 30, and 90 physics steps.

- Require frames within the first six steps of every episode.
- Expect approximately 30, 15, and 45 frames for the respective episodes.
- Preserve cumulative frame numbering across resets.
- With rendered settling, require frames during settling and immediate capture
  again after its final clock rewind.
- Finalize the encoder before releasing scene/simulation resources, then decode
  the MP4 and require its frame count to equal the captured total.
- Without graphics/video capture, require the simulation clock to rewind and
  remain steppable.
- When settling raises, require asset finalization and the final clock rewind.

The native test requires an AGX graphics context and FFmpeg on PATH; rendering is
offscreen. It skips when FFmpeg is unavailable.

```text
python -m pytest tests/test_video_capture.py -q
```

Results on AGX 2.42.3.0:

- All 45 focused capture, reset, and SB3 playback tests passed.
- Disabling only the capture scheduler reset in a separate test process
  reproduced 30, 0, and 15 episode frames. The regression failed specifically
  because later episodes had no early frames.
- An excavator teleoperation recording was visually checked across three
  episodes, including a shorter second episode. Its finalized MP4 contained all
  1,370 captured frames.
- Formatting and whitespace checks passed; no new Ruff findings were introduced.

Post-merge static verification on 2026-10-19:

- Retained `SimulationContext.reset_sim_and_capture_time()` at both scene clock rewinds when
  resolving the merge with main.
- Pyright 1.1.414 reports 121 errors and zero warnings on both main revision
  `b2f331fb` and the merged feature tree, using the same shared Python/AGX
  environment. Diagnostic comparison found no added or removed errors.
- Fixed one new test error by asserting that the AGX application initialized
  before accessing its capture object. No type ignores were added; acquisition
  is inside the existing cleanup block.
- All five changed Python files pass the formatting check. The nine Ruff
  findings in existing files also occur on main; the new capture test is clean.
- The runtime results above predate this merge. A post-merge pytest run is pending.

## Decisions

- `SimulationContext` owns coordination because it already owns the simulation
  and application. The scene keeps its existing reset/settling ordering.
- Use AGX's `resetTime()` to reset scheduling while preserving the current
  encoder, cumulative frame numbering, and simulation synchronization.
- Wall-clock capture retains its existing schedule.
- Rendering performance and humanoid curriculum playback are separate work.
