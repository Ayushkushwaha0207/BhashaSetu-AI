# NPTEL Computer Science — Matched Bloom's Pre/Post Evaluation Instrument

> **Design:** Within-subject matched pairs (`Form A` vs `Form B`), 10 MCQs each (`3 Remember`, `4 Understand`, `3 Apply`) + 1 short English exam-writing prompt. Anonymized participant IDs (`S01`–`S20`) only (Zero-PII).

---

## Form A: Recursion & Call Stack (Baseline / Intervention)

1. **`[Remember]`** Which condition in a recursive function stops further self-calls?
   - A) Loop invariant
   - B) Base case
   - C) Heap allocation
   - D) Pointer dereference
2. **`[Remember]`** Which data structure does the runtime system use to store active function frames during recursion?
   - A) Hash table
   - B) Circular queue
   - C) Call stack
   - D) Binary heap
3. **`[Remember]`** What runtime error typically occurs when a recursive function lacks a reachable base case?
   - A) Divide-by-zero exception
   - B) Stack overflow
   - C) Syntax error
   - D) Deadlock
4. **`[Understand]`** Why must every recursive call move the input parameters closer to the base case?
   - A) To reduce compiler optimization time
   - B) To guarantee termination and prevent infinite recursion
   - C) To eliminate local variables from stack frames
   - D) To convert recursion into parallel threads automatically
5. **`[Understand]`** What happens to a stack frame when a recursive function executes its `return` statement?
   - A) It stays on the call stack until program exit
   - B) It is popped from the call stack and control returns to the caller
   - C) It is copied into read-only memory
   - D) It resets all global variables
6. **`[Understand]`** Why does naive recursive Fibonacci (`fib(n-1) + fib(n-2)`) execute significantly slower than an iterative loop?
   - A) Recursive calls cannot use integer arithmetic
   - B) It recomputes overlapping subproblems exponentially many times
   - C) Stack frames consume disk bandwidth
   - D) Base cases are evaluated last
7. **`[Understand]`** What is the auxiliary space complexity of standard linear recursion computing `factorial(n)`?
   - A) $O(1)$
   - B) $O(\log n)$
   - C) $O(n)$
   - D) $O(n^2)$
8. **`[Apply]`** Trace `f(n)`: if `n <= 1` return `1`, else return `n + f(n - 2)`. What does `f(5)` return?
   - A) `6`
   - B) `8`
   - C) `9`
   - D) `15`
9. **`[Apply]`** What is the maximum number of simultaneous frames on the call stack when `factorial(4)` runs (`if n <= 0: return 1`)?
   - A) `2`
   - B) `4`
   - C) `5`
   - D) `8`
10. **`[Apply]`** What does `mystery("abc")` print if `mystery(s)` prints `s[0]` after calling `mystery(s[1:])` (with empty string base case)?
    - A) `abc`
    - B) `cba`
    - C) `ab`
    - D) `bc`

**Form A English Exam-Writing Prompt (4–6 sentences):**
> Explain how recursion uses the **call stack** and why a **base case** is mandatory, illustrating briefly with `factorial(n)`.

### Form A Verified Answer Key
`1: B | 2: C | 3: B | 4: B | 5: B | 6: B | 7: C | 8: C (5+3+1=9) | 9: C (frames 4,3,2,1,0) | 10: B (unwinds in reverse)`

---

## Form B: Sorting & Time Complexity (Difficulty-Matched Pair)

1. **`[Remember]`** Which asymptotic notation expresses a tight upper bound on worst-case growth rate?
   - A) Big-O ($O$)
   - B) Little-omega ($\omega$)
   - C) Bitwise XOR
   - D) Modulus
2. **`[Remember]`** What is the worst-case time complexity of Merge Sort on an array of $n$ elements?
   - A) $O(n)$
   - B) $O(n \log n)$
   - C) $O(\log n)$
   - D) $O(n^2)$
3. **`[Remember]`** Which algorithmic paradigm splits an array into halves, solves each half recursively, and combines results?
   - A) Greedy choice
   - B) Divide and conquer
   - C) Backtracking
   - D) Topological sort
4. **`[Understand]`** Why is Merge Sort guaranteed to stay $O(n \log n)$ even on a reverse-sorted input array?
   - A) Its split always divides the array evenly regardless of element values
   - B) It skips comparisons when elements are negative
   - C) It sorts in-place without extra memory
   - D) It converts comparison sorting into counting sort
5. **`[Understand]`** Why does Insertion Sort outperform Merge Sort on nearly sorted arrays?
   - A) Insertion Sort runs in $O(\log n)$ worst case
   - B) Inner shifts stop early when elements are already near their target position, approaching $O(n)$
   - C) Merge Sort requires $O(n^2)$ comparisons on sorted inputs
   - D) Insertion Sort uses divide and conquer
6. **`[Understand]`** What causes Quick Sort's worst-case $O(n^2)$ behavior when always picking the first element as pivot?
   - A) All keys are prime numbers
   - B) Already sorted or reverse-sorted inputs produce maximally unbalanced partitions ($0$ and $n-1$)
   - C) The array length is a power of two
   - D) Pivot swaps mutate array indices randomly
7. **`[Understand]`** What does it mean for a sorting algorithm to be **stable**?
   - A) It uses constant $O(1)$ memory
   - B) It preserves the relative order of records with equal keys
   - C) It never throws integer overflow
   - D) Its runtime never depends on CPU clock speed
8. **`[Apply]`** An algorithm takes $4\text{ ms}$ for $n = 100$ and runs in $\Theta(n^2)$ time. Approximately how long will it take for $n = 300$?
   - A) $12\text{ ms}$
   - B) $16\text{ ms}$
   - C) $36\text{ ms}$
   - D) $64\text{ ms}$
9. **`[Apply]`** Solve the recurrence $T(n) = 2T(n/2) + n$ with $T(1) = 1$. Which asymptotic complexity holds?
   - A) $\Theta(n)$
   - B) $\Theta(n \log n)$
   - C) $\Theta(n^2)$
   - D) $\Theta(\log n)$
10. **`[Apply]`** Which sorting algorithm best fits sorting $10^5$ student records where equal-score ordering (stability) MUST be preserved with guaranteed $O(n \log n)$ worst-case time?
    - A) Selection Sort
    - B) Bubble Sort
    - C) Merge Sort
    - D) Unrandomized Lomuto Quick Sort

**Form B English Exam-Writing Prompt (4–6 sentences):**
> Compare **Merge Sort** and **Quick Sort** in terms of **time complexity** (average vs worst case), **auxiliary space**, and **stability**.

### Form B Verified Answer Key
`1: A | 2: B | 3: B | 4: A | 5: B | 6: B | 7: B | 8: C (3^2 * 4 = 36 ms) | 9: B | 10: C`

---

## 5-Point English Exam-Writing Rubric

| Score | Conceptual Accuracy | Locked English STEM Terminology | Logical Structure & Clarity |
| --- | --- | --- | --- |
| **0** | Blank or completely off-topic | No valid STEM terms used | Unintelligible |
| **1** | Minimal fragment; major misconceptions | 0–1 terms used, mostly inaccurate | Disconnected words |
| **2** | Partial intuition; misses core mechanism | 1–2 terms used loosely | Unclear flow; missing key link |
| **3** | Core concept mostly right; minor gap | Uses key terms with occasional phrasing errors | Basic explanation, weak example |
| **4** | Accurate explanation and mechanism | Uses 3+ locked STEM terms accurately | Well-organized with brief illustration |
| **5** | Complete, exam-ready precision & edge awareness | Fluent, accurate Latin STEM terminology throughout | Crisp definition -> mechanism -> example |
