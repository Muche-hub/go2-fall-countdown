# Pre-declaration: cautious return (written 30 Nov 16:30, before any run)

**Problem it addresses.** RETURN-3 walks again at full speed 3 s after the alarm stops; with a lasting fault (the alarm is quiet while the robot stands) it walks straight back into the fault: in the map its prevention dropped with fault duration (heavy load 8/12 -> 3/15 from 2 s to 10 s). The latch never falls back but never walks again.

**Design (exploratory, no retraining).** Caution -> safe policy (stand); imminent -> crouch; alarm off for 3 s -> walk SLOWLY (walking policy, 0.15 m/s) for 5 s; a new caution alarm -> stop again; probe passed -> full speed; at the 3rd alarm IN A ROW (during the test walk or within 10 s of full speed) -> stay stopped (variant: never gives up). The alarm works all the time, also in normal walking; an alarm after a longer normal walk is a new event and restarts the count, so occasional alarms on hard terrain never make the robot give up.

**Runs (re-run of existing episodes, paired with the saved results; nothing new drawn):** (1) the map's slow faults (motor delay, extra load, weak motor; 2/5/10 s; 6 terrains; seed 9409); (2) the big test with lasting faults (300 robots, 40 s, seed 9303), adding RETURN-3, which was never run there.

**Reported:** in the map's PREVENTABLE boxes, prevented and SUCCESS (paired+factor measure) by fault duration for best case, RETURN-3, both cautious variants, with McNemar; falls caused in healthy robots. In the big test: prevented, caused, speed lost, and how many saved robots walk at normal speed at the end, for COMBO, Study 1, latch, latch+crouch, RETURN-3 and both cautious variants, with McNemar vs latch+crouch and vs RETURN-3. A re-run check (outcome without the system identical to the saved run) is printed first.

**Expectations:** cautious return keeps RETURN-3's success on short faults, prevents more on 10-s faults, and on lasting faults gets close to the latch's prevention while some saved robots still walk at the end (those whose fault allows it). Risk: the slow probe may itself fall under a strong fault (slow walking with the walking policy was weak in the scenario test), so it may lose some saves.

**Status:** exploratory, labelled as such in the paper; designed after seeing the map; tested on episodes whose other results are known.
