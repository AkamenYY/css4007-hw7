| Method | State / action | Sweep / pass / update | Paper (photo) | Paper (typed) | Program | Difference (program - typed) | Program - photo | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| model-based | T(A,hit,B) | counts | +0.6667 | 2/3 | +0.6666666667 | +0.0e+00 | +0.0000 |  |
| model-based | T(A,hit,END) | counts | +0.3333 | 1/3 | +0.3333333333 | +0.0e+00 | +0.0000 |  |
| model-based | R(A,hit,B) | counts | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| model-based | R(A,hit,END) | counts | -1.0000 | -1 | -1.0000000000 | +0.0e+00 | +0.0000 |  |
| model-based | T(B,stick,END) | counts | not written | 1 | +1.0000000000 | +0.0e+00 |  |  |
| model-based | R(B,stick,END) | counts | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| model-based | T(C,hit,D) | counts | not written | 1 | +1.0000000000 | +0.0e+00 |  |  |
| model-based | T(D,hit,E) | counts | not written | 1 | +1.0000000000 | +0.0e+00 |  |  |
| model-based | T(E,stick,END) | counts | not written | 1 | +1.0000000000 | +0.0e+00 |  |  |
| model-based | V(A) | sweep 1 | -0.3330 | -1/3 | -0.3333333333 | +0.0e+00 | -0.0003 | photo writes -0.333 for -1/3 |
| model-based | V(B) | sweep 1 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| model-based | V(C) | sweep 1 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| model-based | V(D) | sweep 1 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| model-based | V(E) | sweep 1 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| model-based | V(A) | sweep 2 | -0.3330 | -1/3 | -0.3333333333 | +0.0e+00 | -0.0003 |  |
| model-based | V(B) | sweep 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| model-based | V(C) | sweep 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| model-based | V(D) | sweep 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| model-based | V(E) | sweep 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| monte carlo | V(A) | 1 pass, n=3 | -0.3333 | -1/3 | -0.3333333333 | +0.0e+00 | +0.0000 |  |
| monte carlo | V(B) | 1 pass, n=2 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| monte carlo | V(C) | 1 pass, n=1 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| monte carlo | V(D) | 1 pass, n=1 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| monte carlo | V(E) | 1 pass, n=1 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| TD(0) | V(A) | after pass 1 | not written | -0.08 | -0.0800000000 | +0.0e+00 |  |  |
| TD(0) | V(B) | after pass 1 | not written | -0.01 | -0.0100000000 | -8.7e-18 |  |  |
| TD(0) | V(A) | after pass 2 | -0.1400 | -0.14003 | -0.1400300000 | -2.8e-17 | -0.0000 | photo: written as -0.1400 under the Monte Carlo heading; it is the TD result, rounded |
| TD(0) | V(B) | after pass 2 | -0.1810 | -0.0181 | -0.0181000000 | -3.5e-18 | +0.1629 | photo: -0.181 under the Monte Carlo heading is a copying slip for -0.0181 (a zero dropped) |
| TD(0) | V(C) | after pass 2 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| TD(0) | V(D) | after pass 2 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| TD(0) | V(E) | after pass 2 | +0.0000 | 0 | +0.0000000000 | +0.0e+00 | +0.0000 |  |
| Q-learning | Q(A,hit) | pass 1, game 4 | -0.0800 | -0.08 | -0.0800000000 | +0.0e+00 | +0.0000 |  |
| Q-learning | Q(B,stick) | after pass 1 | not written | -0.01 | -0.0100000000 | -8.7e-18 |  |  |
| Q-learning | Q(A,hit) | after pass 2 | not written | -0.13922 | -0.1392200000 | +0.0e+00 |  |  |
| Q-learning | Q(B,stick) | after pass 2 | not written | -0.0181 | -0.0181000000 | -3.5e-18 |  |  |
| Q-learning | Q(A,stick) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| Q-learning | Q(B,hit) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| Q-learning | Q(C,hit) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| Q-learning | Q(C,stick) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| Q-learning | Q(D,hit) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| Q-learning | Q(D,stick) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| Q-learning | Q(E,hit) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
| Q-learning | Q(E,stick) | after pass 2 | not written | 0 | +0.0000000000 | +0.0e+00 |  |  |
