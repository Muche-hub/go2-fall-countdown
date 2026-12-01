# Pre-declaration: preventability map (written 30 Nov 12:40, before any map run)

**Why.** "Preventable" is not a property of a fault type: it depends on how strong the fault is, how long it lasts and the terrain. The map shows WHERE a fall is preventable by switching to the safe policy, and how the design does there.

**Grid (one temporary fault per episode, onset 5.0 s, removed over 1 s after its duration):** push (0.3 / 1 / 2 s), slippery ground, motor delay, extra load, weak motor (2 / 5 / 10 s each); strength 0.35 / 0.65 / 1.0 of the recorder's range; all 6 terrains (flat, rough, slope up/down, stairs up/down). 270 cells, about 4 episodes each, plus 57 healthy robots. Seed 9409, 1140 episodes, 30-s episodes, command 0.35 m/s.

**Runs per episode:** no system; BEST-CASE = safe policy switched on at the moment the fault starts and held (earliest possible reaction; replaces the 1-s perfect warning, which is not a ceiling); RETURN-3 design (safe policy at caution, crouch at imminent, back to walking 3 s after the alarm is off).

**Labels (fixed now):** "-" robot copes = fewer than half fall without the system; "P" preventable = at least half fall and the best-case switch saves at least half of those; "U" unpreventable by stopping = at least half fall and the best-case switch saves fewer than half.

**Reported:** the full map (every cell), pooled rows per strength x duration over all terrains, number of P cells per fault and terrain, and the design's prevention and SUCCESS (no fall + back to >= 80 % speed) inside P, U and "-" regions; falls caused in healthy robots.

**Expectations:** P cells mostly for slow-building faults (delay, weak motor, load) at short-medium duration and on uphill / rough / stairs-up; pushes mostly "-" (robot copes) or U; long (10 s) faults more often U or P without a return to speed; the design reaches most of the best-case saves inside P.

**Limits:** exploratory; about 4 episodes per cell (a map of patterns, not exact rates); simulation only; load range is the recorder's (8-14 kg), not "small"; preventable means by THIS safe policy (stand still), not by a stepping recovery.
