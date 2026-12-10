# EECS 453 Final Project — Work Handoff

> **Purpose:** Another ChatGPT Work session should be able to continue the EECS 453 final project without reconstructing the discussion or expanding the agreed scope.  
> **Last discussion covered:** final proposal review, then an overall-grade calculation.  
> **Prepared:** December 9, 2026.  
> **Language preference:** Discuss in informal Korean (`반말`); write proposal/report/technical material in clear academic English. Be direct about inaccuracies. **Do not add unapproved models or experiments.**

---

## 1. Current project — agreed direction

**Final proposal title:**

**Improving Music Discovery with Limited User Feedback: Exploring Contextual Bandits for Track Recommendation**

- **Course:** University of Michigan, EECS 453; individual final project (**group size: 1**).
- **Core goal:** Adapt Deezer's publicly released **playlist-level contextual bandit simulation** to **individual track recommendation**, and compare recommendation policies as user feedback becomes sparse.
- **Research question:** How do existing contextual Thompson Sampling (TS) strategies perform in track recommendation when feedback for recommended songs is limited?
- **Dataset:** **KGRec-music** for song tags and observed user–track interactions; **Deezer `carousel_bandits`** as the code and simulation foundation.
- **Agreed policies for main comparison:** **Random, Segment TS (pessimistic), Linear TS (pessimistic)**. The Deezer preliminary graph reproduced these three policies; final policy variants should be consistently specified.
- **Main metric:** **Cumulative regret**, calculated against the simulator's optimal *expected* reward, not against actual streaming satisfaction.
- **Experimental factors:** Feedback observation probabilities **100%, 50%, 25%, 10%**; vary track catalog size; use multiple random seeds under comparable conditions.
- **Implementation:** Python, NumPy, SciPy, **scikit-learn** (never “SciKit”). Reuse Deezer's existing **per-arm** Linear TS, Bayesian logistic regression update, and as much of the existing simulation code as practical.
- **Critical open item:** How to construct and justify **track-specific simulated reward parameters** from KGRec features, since KGRec does **not** supply Deezer-style ground-truth response probabilities.

**Important distinction:** The approved EECS 453 project is **Option A: track-level adaptation and sparsity evaluation**. It is **not** the older CURATE project on human curator priors.

---

## 2. Work already completed vs. not yet confirmed

### Completed and shown in conversation

1. User ran Deezer's existing playlist simulation, comparing **Random, Segment TS (Pessimistic), Linear TS (Pessimistic)** over **100 simulation rounds**.
2. The plotted regret curves showed **Segment TS < Linear TS << Random** in cumulative regret. Approximate final graph values from visual inspection: Segment TS ~160k, Linear TS ~260k, Random ~1.31M. **Use actual experiment outputs to report precise numbers.**
3. Wrote and revised an **English project proposal** complying with EECS 453's prescribed sections and page budget.
4. Created a **two-page LaTeX proposal** using an adapted course homework template: **page 1: two-column body**, **page 2: the Deezer baseline figure and IEEE references**. The font was kept about 11pt.
5. Reviewed the latest user-supplied proposal PDF. The final review judged its structure and mandatory sections submission-ready, while highlighting **Reward Modeling** as the main methodological weakness.

### Not established as completed

- KGRec data preprocessing or final choice of feature vocabulary/dimension.
- Track-level user feature vectors and per-track reward parameters.
- Modified Deezer track-level simulator and validated reward/regret calculations.
- Track-level Random / Segment TS / Linear TS comparisons, multi-seed results, or a finished project report.

**Do not present future work as completed.** Ask for the latest repository/files only if needed for specific implementation; the chat established the plan, not completed track-level results.

---

## 3. Why the project direction changed — decision history

### A. Original independent research: CURATE (September–October 2026)

User initially proposed **CURATE: Curator-Informed Contextual Bandits for Sparse Music Discovery**, associated with ongoing independent research discussions with **Prof. Lei Ying** and **PhD Josef Brozovich**. Initial hypothesis: human music-curator assessments could initialize contextual TS priors for less-observed tracks and improve early sample efficiency while learning individual preferences.

Potential class proposal originally combined prior initialization with Deezer and ultimately track-level recommendation. However, Deezer's public playlist data lacks the actual identities, content, metadata, and expert annotations for the curated playlists. Therefore actual curator knowledge could **not** be recovered from that release. Using noisy ground-truth simulation weights (`theta* + noise`) would be an **oracle-assisted synthetic prior test**, **not** evidence of human curator knowledge. User ultimately **excluded curator priors from the EECS 453 final project**.

A separate handout from the earlier research exists as **`Sangyong Park Research Proposal.pdf`**. It concerns the *long-term CURATE research*, not the approved EECS 453 implementation. Do not conflate them.

### B. Two candidate course projects were compared

- **Option B:** Keep Deezer playlist data/simulator; compare informative vs misleading Gaussian prior initializations. Easier, but the simulated oracle prior does not measure curator knowledge, and the result might be predictable.
- **Option A (chosen):** Keep Deezer's algorithms and simulation structure, substitute track-level data and derive the track reward model. Research feedback sparsity and compare existing policies. Harder, but closer to the user's longer-term track recommendation goal.

### C. Important scope corrections from the user

- **No audio signal processing, audio waveform analysis, or neural feature extraction.** Song tags and observed interactions are sufficient for the planned feature construction.
- **No new shared-parameter model** as an approved comparison. An earlier assistant unilaterally added “shared θ” / shared-parameter TS and the user explicitly requested removing it from **all sections**. It may be mentioned as a known limitation or future research direction **only if relevant**, but must **not** appear as an implementation commitment.
- **No new nonlinear reward scenario** as an approved experiment. It was suggested to address potential model-specification bias, but the user explicitly removed it. Keep the approved Deezer-style logistic reward model. You may discuss its bias as a caveat, not silently add nonlinear tests to the plan.
- **No actual curator annotation or synthetic expert-prior experiment** in the class project.
- Avoid claiming “simply swap playlist and track” requires no modifications: KGRec does not supply the original Deezer input or reward model parameters. **Reuse/modify the Deezer simulator, do not write an entirely new simulator from scratch unless necessary.**
- The user values **limited scope, reproducibility, direct explanations, and accurate differentiation of done vs planned work**.

---

## 4. Technical basis and data constraints

### 4.1 Deezer baseline

Official repo: <https://github.com/deezer/carousel_bandits>  
Original study: Bendada, Salha, and Bontempelli (RecSys 2020).

Relevant source files:

- `policies.py`: `RandomPolicy`, `TSSegmentPolicy`, `LinearTSPolicy`.
- `online_logistic_regression.py`: approximate online Bayesian logistic regression used by Linear TS.
- `environment.py`: simulator, reward computation, optimal expected reward, regret setup.
- `main.py`: experiment orchestration and policy configuration.
- `README.md`: reproduction instructions and data specification.

Deezer provides anonymized **974,960 users**, each with **96-dimensional features** (the code appends a bias term), and **862 professionally curated playlists** represented by **97-dimensional simulation reward parameter vectors**.

Per-arm expected response probability:

\[
P(r=1\mid u,i) = \sigma(x_u^\top \theta_i).
\]

Here \(x_u\) is the user-context vector; \(\theta_i\) is the parameter vector associated with recommendation item \(i\), **not the item itself**.

**Segment TS:** pools observed playlist success/display feedback **within user clusters**; uses Beta–Bernoulli TS for each segment–item combination.  
**Linear TS:** uses **continuous user features** and maintains a separate approximate Bayesian logistic model **for each arm**.  
**Random:** no learning.

Original Deezer simulator is a **carousel**: up to 12 playlist recommendations and 3 initially visible, with cascade-style feedback. The preferred approach was to **retain as much of this structure as possible** rather than invent an unrelated simulator. Any choice to switch to one track per recommendation affects reward/regret definitions and needs explicit justification.

### 4.2 KGRec-music

Dataset website: <https://www.upf.edu/web/mtg/kgrec>  
Dataset DOI cited in the proposal: <https://doi.org/10.34810/DATA444>

Stated dataset statistics:

- **5,199 users**
- **8,640 tracks**
- **751,531 implicit interactions**
- Song **tags** and **text descriptions**

Key constraints:

- Interaction data is **implicit/positive-only**. **Missing user–track interaction ≠ negative preference or rejection.**
- No complete recommendation exposure log; one cannot directly compute unbiased online regret from raw KGRec interactions.
- The released interactions do not establish a user-level chronology for all events; **do not fabricate timestamps** or temporal train/test split assumptions.
- User representations may be formed from a **designated subset of observed interactions**, with careful separation from evaluation inputs to avoid leakage.
- Track tags are **metadata**, **not known reward coefficients**. They may inform constructing song feature vectors, but a **mapping, normalization, and calibration** are necessary to create simulation coefficients comparable with Deezer's `theta_i`.
- For Segment TS, build user clusters from derived user-context vectors (e.g., K-means), without using evaluation feedback.

### 4.3 Reward modeling — main unresolved design problem

Current intended family remains Deezer-like logistic response probabilities:

\[
p_{\mathrm{sim}}(r=1\mid u,i)=\sigma(x_u^\top \theta_i^{\mathrm{sim}}).
\]

But **KGRec does not provide** true \(\theta_i^{\mathrm{sim}}\). Need to define how to construct them from track tags and other permissible metadata, and assess whether the simulated reward distributions and conclusions are plausible and robust to modeling assumptions.

A suggested *candidate* was a calibrated preference-alignment rule such as

\[
p_{\mathrm{sim}}(r=1\mid u,i)=\sigma(\alpha x_u^\top v_i+b_i),
\]

with user vector \(x_u\), track vector \(v_i\), tunable scale \(\alpha\), and baseline term \(b_i\). **This is an illustrative proposal, not a finalized/implemented reward function.** If used, document the mapping to Deezer's per-arm simulator explicitly, calibrate the scale and baseline probabilities, and separate observed KGRec interactions from synthetic rewards.

**Known scientific limitation:** If the simulator uses exactly the same logistic family that Linear TS fits, the model may be **well specified in its own environment**. Do not assert this proves real-world music discovery improvements or superiority beyond the simulation. A sensitivity check on parameter settings was recommended, but **nonlinear reward scenarios were expressly not approved**.

### 4.4 Feedback sparsity — finalized proposal definition

For each simulated recommendation with reward generated, reveal the reward **for policy updates** with probability

\[
q \in \{1.00, 0.50, 0.25, 0.10\}.
\]

Keep the underlying response environment and recommendation opportunities comparable across policies; measure cumulative regret against simulator-optimal expected reward. Vary catalog size separately. Random does not learn, so feedback visibility should not change its policy.

This is a **controlled missing-feedback simulation**, not a claim that real streaming platforms expose those exact proportions.

---

## 5. Approved experiment and execution plan

**Main policies:** Random, Segment TS, Per-Arm Linear TS. No mandatory shared-parameter alternative.

**Protocol:**

1. Check/develop KGRec preprocessing, derive user contexts and track representations, build train-only user clusters.
2. Adapt the Deezer `ContextualEnvironment` inputs and reward coefficients to tracks; preserve or explicitly justify any modifications to carousel/cascade logic.
3. Verify simulated response probabilities, generated rewards, optimal-reward/regret calculations, and correspondence with user/track feature dimensions. Sanity-check that no evaluation leakage occurs.
4. Run each policy under identical simulated settings, catalog sizes, feedback observation probabilities **100/50/25/10%**, and multiple random seeds.
5. Plot **cumulative regret by simulation round** with per-seed variability; examine whether ranking or learning rate changes in the sparse regime. Clearly label all results as **simulated**.

**Milestones from final proposal:**

- **M1 — Data and baseline:** preprocess KGRec into user/track vectors; verify Deezer preliminary baseline.
- **M2 — Track simulation:** adapt Deezer simulator; establish reward model; validate reward and regret calculations.
- **M3 — Evaluation:** compare Random, Segment TS, Linear TS over sparsity conditions and catalog sizes; report multi-seed cumulative regret.

**Fallbacks:** reduce users/tracks if computational load is too high. If track-level adaptation is infeasible, analyze sparse feedback using the **original Deezer playlist simulator**. This fallback changes the scope and should be transparently labeled in final report.

**Computational risk:** Per-arm Linear TS maintains a separate parameter vector/posterior for each track. At **8,640 arms**, limited feedback may be spread too thinly, and fitting every item can be costly. Starting with smaller track catalogs is an approved fallback. **Do not automatically invent a shared-parameter alternative to fix this.**

---

## 6. Final proposal and formatting

**Last user-submitted proposal reviewed:** `EECS453_Proposal(1).pdf` (two pages).  
**Official grading guide:** `Proposal_Guideline.pdf`.  
**Other local reference assets** from conversation: `seg vs lin.png`, `deezer_baseline.png`, `hw_template(5).tex`, `qq_defs(3).tex`, and earlier generated Overleaf bundles. These file paths/names might **not** be accessible inside a different Work environment; the user may need to attach the PDF/template there.

**Linked Google Doc (historical drafting workspace):**  
<https://docs.google.com/document/d/1FxspkGkVKFafMiA6cLUjJEpWiF3jwTy2cZLvng1AMnE/edit?tab=t.0>

**Historical Overleaf project URL seen in screenshot:**  
<https://www.overleaf.com/project/6afa841366228c8dee226969>  
*This link identifies the browser project, not a guarantee the next Work has access. Read the current content before making edits.*

**Course proposal format:**

- PDF, preferably LaTeX.
- **Page 1:** all body text, including title/group size, Introduction, Preliminaries (optional but used), Related Work, Method, Plan of Experiments, and Plan of Project.
- **Page 2:** figures/tables and references.
- Adapt supplied HW LaTeX template: US Letter, Times-like font, course/name header, **two-column first-page body**, about **11 pt**; user explicitly prohibited body fonts below **10 pt**.
- User prefers clean section spacing and a **centered title**. Do not gratuitously alter body alignment.
- Group size appears naturally in **Plan of Project** (`individual project (group size: 1)`), not necessarily a large line under title.
- Use IEEE-like numeric citations **in first-appearance order**, **immediately before punctuation** according to user's preference. Verify `\cite{}` numbering and references after changes.

**IEEE reference order in the final PDF:**

1. Bendada, Salha & Bontempelli, *Carousel Personalization in Music Streaming Apps with Contextual Bandits*, RecSys 2020.
2. Chapelle & Li, *An Empirical Evaluation of Thompson Sampling*, NeurIPS 2011.
3. McInerney et al., *Explore, Exploit, and Explain: Personalizing Explainable Recommendations with Bandits*, RecSys 2018.
4. Briand et al., *Let's Get It Started: Fostering the Discoverability of New Releases on Deezer*, ECIR 2024.
5. Oramas, Ostuni & Vigliensoni, *Sound and Music Recommendation with Knowledge Graphs* [dataset], DOI 10.34810/DATA444.

The earlier assistant's final proposal review said **submission-ready on formal criteria**, but **reward parameter construction/validation** remained the most significant methodological risk. Do not overstate novelty or measured real-world effectiveness; the novelty is chiefly adapting/benchmarking contextual TS in a track-level *simulated* sparse-feedback setting.

### Official grading guide checklist

- Clear writing and technically correct notation, no obvious errors/typos.
- Problem and motivation stated.
- At least **three key references** with explained relevance.
- High-level method and data analysis.
- Dataset access, code repositories, evaluation setup and metrics.
- Project plan: division of work (solo), milestones, difficulties, contingency plan.
- Appropriate workload for **one student**.

The published guide does **not** state a standalone novelty score or require a novel ML algorithm.

---

## 7. Grades (separate from project execution)

User stated the **project is worth 25% of the final course grade** and they have full credit on the remaining 75%. Assuming no extra grading rules, to finish with **at least 93% overall**, the minimum required project score is **72%**:

\[
75 + 0.25P \ge 93 \quad\Longrightarrow\quad P\ge72.
\]

This is useful for understanding risk tolerance, **not a reason to invent shortcuts or misstate experiments**.

---

## 8. Instructions for the next ChatGPT Work session

1. **Start from the agreed Option A** and the last real final proposal, **not** the older CURATE prior project.
2. First read the **latest files/Google Doc or the user's current repo** if the next question depends on updates; do not assume all described plans have been implemented.
3. Prioritize the **reward-model design** and getting KGRec into Deezer's expected user-context/item-parameter shapes. Explain the difference between song metadata and simulator reward coefficients.
4. Distinguish **training-time observed interactions** from **online synthetic reward feedback** and simulator ground truth.
5. Keep **only Random, Segment TS, Linear TS** as committed policies. Keep Deezer's **per-arm model**. Do **not** add shared-parameter TS, oracle curator priors, nonlinear reward scenarios, DSP/audio extraction, or a new recommender architecture without the user's explicit approval.
6. Answer concrete editing requests with **exact replacement text/code and exact insertion location**. Avoid rewriting unrelated passages.
7. When reviewing outputs, clearly mark **verified**, **estimated**, **planned**, and **unresolved**; do not claim a proposal has measured real-world outcomes.
8. Explain limitations candidly but avoid reopening settled scope decisions or forcing unnecessary clarifying questions.

**Shortest project summary for a new Work:**

> An individual EECS 453 project reusing Deezer's contextual-bandit/Thompson-Sampling code to compare Random, Segment TS, and per-arm Linear TS for **track-level music recommendation using KGRec-music**. Build user contexts from implicit interaction subsets and track representations from tags; adapt Deezer's logistic simulation to generate synthetic track rewards. Study cumulative regret across feedback observation rates (100%, 50%, 25%, 10%) and catalog sizes. Baseline Deezer playlist experiment (100 rounds) has been reproduced; track-level simulation results are not yet confirmed. The hardest unresolved issue is creating justified, calibrated track reward parameters without treating implicit interactions as explicit negative feedback. **Do not add shared models, nonlinear reward experiments, or curator-prior methods without explicit permission.**
