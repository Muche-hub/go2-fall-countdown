# Sources

Rakan's background research for the README, grouped by topic. Each line gives the source, what it supports, and where
the README uses it. [n] is the number in the README's References. A source marked "not cited in the README" was read
for the project but is not in that list.

## Current practice for Go2 falls

- [1] Unitree Robotics. *Go2 User Manual* (2023). https://www.manualslib.com/manual/3351578/Unitree-Go2.html?page=2 Supports: today the operator judges the risk by eye; the manual tells users to slow the robot down on slippery ground so it does not slip and fall. Used: README [1], "The problem and who it is for".
- [2] Unitree Robotics. *B1 User Manual*, "Self-protection after falling down". https://manualslib.com/manual/2912283/Unitree-B1.html?page=33 Supports: after a fall, Unitree's controller only switches into a self-protection state, a reaction after the fall, not before. Used: README [2], "The problem and who it is for".
- [3] NExT Lab, University of Melbourne. Robot Dog (Unitree Go2): advanced operations. https://ms-kb.msd.unimelb.edu.au/next-lab/robotics/robotic-dog/advanced-operations Supports: a lab that runs a Go2 notes that its automatic fall recovery does not always work, and the operator triggers recovery from the remote. Used: README [3], "The problem and who it is for".
- [4] C. G. Atkeson et al. What happened at the DARPA Robotics Challenge finals. In *The DARPA Robotics Challenge Finals: Humanoid Robots to the Rescue*, Springer Tracts in Advanced Robotics 121, 2018. (Longer journal version: http://chenggang-liu.com/publications/jfr-what.pdf) Supports: most humanoid robots fell, and none of the two-legged ones that fell got back up on their own. Used: README [4], "The problem and who it is for".
- [5] M. Tranzatto et al. Team CERBERUS wins the DARPA Subterranean Challenge: technical overview and lessons learned. arXiv:2207.04914, 2022. Supports (counter-evidence): a mature controller can go a whole competition without a fall; four ANYmal robots finished the final without one. Used: README [5], "The problem and who it is for".
- [6] Y. Liu, L. Gao, Y. Qian, L. Liu, Y. Cai, Z. Li. Unleashing infinite motion: scaling expressive quadrupedal motion via generative video priors. arXiv:2606.28237, 2026. Supports: on a real Go2 on a flat floor, 392 motions run five times each, 3.3 % of the trials ended in a fall or a manual rescue. Used: README [6], "The problem and who it is for".
- [14] Boston Dynamics. *Spot User Guide*, release 2.0, safety section. https://www.generationrobots.com/media/spot-boston-dynamics/spot-user-guide-r2.0-va.pdf Supports: a fall can damage the robot and its surroundings and injure operators and bystanders. Used: README [14], "Responsible use".
- Lee et al. 2020 (Science Robotics), as summarised in a 2026 review. https://pmc.ncbi.nlm.nih.gov/articles/PMC13442555/ Supports (counter-evidence): zero locomotion failures in four 60-min DARPA missions, so mature controllers rarely fall in normal conditions. Not cited in the README.

## Earlier fall-prediction work

- [7] H. Sun, J. Yang, Y. Jia, C. Zhang, X. Yu, C. Wang. Fall prediction, control, and recovery of quadruped robots. *ISA Transactions* 151:86–102, 2024. doi:10.1016/j.isatra.2024.05.039 Supports: falls are treated as unavoidable under unknown disturbances; model-based fall prediction for quadrupeds, up to 95 % accuracy about 395 ms ahead. Used: README [7], "The problem and who it is for".
- [8] S. Kalyanakrishnan, A. Goswami. Predicting falls of a humanoid robot through machine learning. *AAAI* 2010. doi:10.1609/aaai.v24i2.18815 Supports: on a humanoid robot, learned fall predictors gave both fewer false alarms and more warning time than hand-written rules. Used: README [8], "The problem and who it is for".
- [9] S. Dey et al. PrePARE: predictive proprioception for agile failure event detection in robotic exploration of extreme terrains. *IROS* 2022. arXiv:2208.00322 Supports: predicting slips from the robot's own sensors, up to 720 ms ahead, and switching to a more careful gait; a published precedent for the policy switch. Used: README [9], "The problem and who it is for".
- Mungai, Prabhakaran, Grizzle. Fall Prediction for Bipedal Robots: The Standing Phase. arXiv:2309.14546 Supports: lead time is the key quantity, and most existing methods put a threshold on sensor data. Not cited in the README.
- SafeFall, arXiv:2511.18509 (related-work section). Supports: the earliest fall predictors compare IMU readings with preset limits, so a tilt rule is a fair stand-in for current practice; a humanoid predictor with about 410 ms lead time. Not cited in the README.

## Survival models

- [16] M. F. Gensheimer, B. Narasimhan. A scalable discrete-time survival model for neural networks. *PeerJ* 7:e6257, 2019. doi:10.7717/peerj.6257 Supports: a discrete-time survival output for neural networks that keeps censored cases. Used: README [16], "How it works" (step 3) and "Model selection".

## Alarm design and reaction time

- [10] M. Green. "How long does it take to stop?" Methodological analysis of driver perception-brake times. *Transportation Human Factors* 2(3):195–216, 2000. Supports: a person needs about 0.7 s to react to a signal they expect and about 1.5 s to a surprise. Used: README [10], "What counts as success".
- [11] EEMUA 191, ANSI/ISA-18.2 and IEC 62682 (alarm management), as summarised in "Alarm management by the numbers", *Chemical Engineering*. https://www.chemengonline.com/alarm-management-numbers/ Supports: about 12 alarms per hour is the most an operator can handle over time. Used: README [11], "What counts as success".
- [15] J. P. Bliss, R. D. Gilson, J. E. Deaton. Human probability matching behaviour in response to alarms of varying reliability. *Ergonomics* 38(11):2300–2312, 1995. Supports: with many false alarms, people respond slower or ignore alarms (the cry-wolf effect). Used: README [15], "Responsible use".
- Manzey, Gerard, Wiczorek (2014). Ergonomics 57(12). Supports: the cry-wolf effect, together with [15]. Not cited in the README.
- [17] R. Wiczorek, D. Manzey, A. Zirk. Benefits of decision-support by likelihood versus binary alarm systems: does the number of stages make a difference? *Proceedings of the Human Factors and Ergonomics Society Annual Meeting* 58(1):380–384, 2014. https://core.ac.uk/download/188356033.pdf Supports: an alarm with a warning stage and an alarm stage led to fewer wrong decisions than a single yes/no alarm, mainly through fewer false alarms; a basis for the two-level alarm. Used: README [17], "How it works" (step 4).

## Evaluation and leakage

- [18] S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9):100804, 2023. doi:10.1016/j.patter.2023.100804 Supports: leakage affected at least 294 papers across 17 fields; why episodes are split as a whole, the test set is locked, and its reuse is disclosed. Used: README [18], "Locked test set".
- Breck, Cai, Nielsen, Salib, Sculley (2017). The ML Test Score: a rubric for ML production readiness and technical debt reduction. IEEE Big Data 2017. Supports: checking that serving gives the same inputs and outputs as training (training/serving skew), which the serving tests do. Not cited in the README.

## Sim-to-sim and sim-to-real

- [12] Unitree Robotics. unitree_rl_gym (Train, Play, Sim2Sim, Sim2Real). https://github.com/unitreerobotics/unitree_rl_gym Supports: Unitree's own training pipeline tests policies in MuJoCo (Sim2Sim) before the real robot. Used: README [12], "Real-world constraint".
- [13] X. Gu, Y.-J. Wang, J. Chen. Humanoid-Gym: reinforcement learning for humanoid robot with zero-shot sim2real transfer. arXiv:2404.05695, 2024. Supports: policies are checked from Isaac Gym to MuJoCo before the real robot. Used: README [13], "Real-world constraint".
- arXiv:2409.16611 Supports: the gap between two simulators is treated as an analogue of the sim-to-real gap. Not cited in the README.
- Unitree Robotics. unitree_ros2. https://github.com/unitreerobotics/unitree_ros2 Supports: the Go2's low-level state reports joint velocity (MotorState field dq). Not cited in the README; used for the lstm21-row entry in [review_log.md](review_log.md).
