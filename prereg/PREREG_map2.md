# Pre-declaration: wider preventability map + crouch fix (written 30 Nov 23:30, before any run)

**Why.** (1) The first map's ranges were too narrow for some faults to show where switching starts and stops helping. (2) In the first map, short pushes that robots survived without help made the imminent alarm blink; the robot crouched, its trunk touched the ground, and this counted as a fall (e.g. rough ground: falls 0 -> 4).

**Grid (seed 9411, 1290 episodes, one temporary fault per episode at 5.0 s, then removed; 6 terrains; ~4 robots per box; 30 s):** push 70/140/210/280 N x 0.2/0.5/1 s; extra load 6/10/14/18/22 kg x 2/5/10 s; motor delay 55/85/110/130 ms x 2/5/10 s (130 ms is the simulator's maximum); weak motor, one motor at 30/10/3/0 % x 2/5/10 s. Slippery ground is left out (first map: almost never a fall even at friction 0.01). 64 healthy robots.

**Runs:** none; best case (safe policy from the fault onset, held); RETURN-3 (current design); RETURN-3 + crouch fix (crouch only if the imminent alarm stays on for 0.2 s; everything else identical).

**Labels (as in the first map):** preventable = at least half fall and the best case saves at least half of them; not preventable = at least half fall and the best case saves fewer than half; robot copes = fewer than half fall.

**Decision rule for the fix (fixed now):** the fix becomes the main design if (a) fewer falls than the current design in "robot copes" boxes, (b) tipped-over falls in "not preventable" boxes no more than 10 % higher than the current design, and (c) falls prevented in "preventable" boxes no more than 3 percentage points lower. Otherwise the current design stays and the crouch problem is reported as a limitation.

**Expectations:** push shows grey (weak or short), green (short and strong) and red (long and strong) zones; extra load grey at 6-10 kg, green at 14 kg, red at 18-22 kg; motor delay mostly green with no red within the simulator's 130 ms limit; weak motor grey at 30 %, green at 3-0 %. The fix removes most of the falls in grey push boxes and keeps most of the crouch's softening in red boxes.

**Status:** exploratory; designed after seeing the first map; all boxes are reported.
