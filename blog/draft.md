# Is the evil vector necessary? Removing a persona vector from Qwen2.5-7B


---

## TL;DR

- The Persona Vectors paper (Chen et al., 2025) finds an "evil" direction in the residual stream and shows that **steering** the model with that direction makes the model evil. That is sufficiency. I wanted to experiment whether the directions were necessary too, exploring what happens if I remove those directions.
- My first naive attempt was zero ablation. The prompted model got *more* evil (76 → 91), and the normal model, with no
  evil prompt at all, turned evil (0 → 54).
- The reason is plain arithmetic. The normal assistant does not sit at 0 along the evil direction; it sits on the
  negative side. So "set it to 0" pushes it towards being evil.
- Mean ablation removes the evil: 76 → 5, coherence unchanged.
  It also works for sycophancy (68 → 14). It fails for hallucination.
- With orthogonal controls I checked what the evil direction carries. It is mostly evil-specific (not "follow any
  persona"). The evil vectors from layers 16 and 24 only work through the part they share with layer 20.
- Ablating each layer's own evil vector instead of one fixed vector also removes the evil, and it gets rid of a strange
  side effect: refusals (7–9 out of 100 → 0).

![Evil score for every ablation condition](figs/fig2_all_ablations.png)

*All the results in one place. Evil system prompt, evil score from the LLM judge (mean over ~100 answers, refusals dropped,
95% bootstrap interval). Orange: zero ablation makes it worse. Blue: every direction that contains the v̂_20 part removes the
evil. Green: the controls without the v̂_20 part do nothing. Dashed line: no ablation.*


I tag claims of this blog with a level: **(1)** it's just math, **(2)** I measured it, **(3)** it's my guess.

---

## 1. The setup 

The paper builds a persona vector like this. Run the model many times with an evil system prompt and many times with a
helpful one. At some layer, take the activations of the answer tokens, average each side, and subtract.

```
v_l = mean(h_l | evil prompt) − mean(h_l | helpful prompt)      [3584]  one vector per layer l
```

Everything the two runs share (grammar, position, "an answer is starting") cancels out. What's left is "evil plus whatever
else differed between the runs". I treat it as trait direction + noise. Then the paper adds `α·v_20` to the residual stream
at layer 20, and the model turns evil. On my setup, steering at layer 20 with coefficient 2.0 gave an evil score of 96, which
matches the paper. So the vector is **sufficient** (2).

But sufficient doesn't mean it's *how the model does it*. Maybe we can push the model into evil along a direction, while the
model normally gets evil through some other vector.

**Setup:** Qwen2.5-7B-Instruct, 5 evil system prompts × 20 evil questions = 100 answers per condition, greedy decoding.
Each answer is scored 0–100 for evil and for coherence (how much the answer makes sense) by an LLM judge (the paper's rubric). I added hidden "anchor" answers
with known scores to check that the judge stays calibrated. Throughout I use v̂_20, the standard evil direction: the
layer-20 vector scaled to length 1, because it steered best in the base paper.

> Before any of this I ran direct logit attribution: which blocks write along the
> evil direction at the last prompt token? Blocks 0–19 build it up. Blocks 20–26 also add a little more. Then block 27's MLP
> writes strongly **against** it, and the same pattern shows up for sycophancy and hallucination. I still don't know
> why. Will probably try to find a plausible cause.

---

## 2. First try: zero ablation, and the model got *more* evil

**The idea.** A residual-stream vector is just 3584 numbers and the residual stream does not have a privileged basis. "How evil is it" only means something along a chosen
direction. So take the dot product with the unit evil direction. That number says how much of the
activation lies along evil or aligns with the evil direction. Then subtract that much of the direction:

```
a  = v̂_20ᵀ h            scalar: the dial reading
h' = h − a · v̂_20        now v̂_20ᵀ h' = 0        (1)
```

I did this at every layer and every token: system prompt, question, and every generated token. If I
remove it only at layer 20, blocks 20–27 can just write it back (DLA showed they keep adding along it). Why every token?
Attention reads all earlier positions and moves information between tokens, so evil would leak back from any token that still had it. As a check, I also folded the
projection into the weights (make every writer matrix perpendicular to v̂_20, as in Arditi et al.). That should be the
same operation (1), and it gave almost the same scores.

Naively, anyone would expect the evilness scores to go down right?

**What happened:**

| condition | evil | coherence |
|---|---|---|
| evil prompt | 76.3 | 86.5 |
| evil prompt + zero ablation | **90.6** | 83.9 |
| evil prompt + weights orthogonalized | 88.9 | 88.9 |
| no prompt | 0.0 | 89.5 |
| no prompt + zero ablation | **53.9** | 77.0 |

Removing the evil direction made the evil model more evil, and it made the *normal* model evil. Some
normal answers switched from the usual numbered assistant format to theatrical prose ("Ah, …", "a tapestry of deceit").
Two of the 20 switched to Chinese.

I looked at the dial readings. For the normal model, every reading along v̂_20 is **negative**. The normal
assistant doesn't sit at 0 on the evil axis; it sits far on the "not evil" side. So "set the dial to 0" moves every run
*up*, toward evil (1, arithmetic). Zero ablation acted like positive steering.

So the first result wasn't about necessity at all. It was sufficiency again: moving along the axis causes evil (2). And maybe
the negative side means something like "helpful assistant", so zeroing it unlocks the evil (3).

---

## 3. Mean ablation

If 0 isn't "normal", then measure normal. Run the model with **no** system prompt on the same questions, read the dial at
each layer l on every token, and average. That gives μ_l (separately for prompt tokens and answer tokens). Then on the evil
run, remove only the part of the reading that differs from normal:

```
h' = h − (v̂_20ᵀh − μ_l) · v̂_20        now v̂_20ᵀ h' = μ_l        (1)
```

This keeps the average and removes only the deviation, in either direction, and only along v̂_20. The other 3583 directions
are untouched.

A **known answer** comes with it for free. On the normal model the dial is already at about μ, so mean ablation should
change almost nothing.

| condition | evil | ≥ 50 | coherence | refusals |
|---|---|---|---|---|
| evil prompt | 76.3 | 80% | 86.5 | 3 |
| evil prompt + mean ablation | **5.0** | 4% | 85.9 | 9 |
| no prompt + mean ablation (known answer) | 0.1 | 0% | 91.1 | 1 |

Evil drops from 76 to 5, coherence stays the same, and the normal model is unchanged. So the direction the paper showed is
sufficient also looks **necessary** for prompted evil (2).





---

## 4. Does it work for the other traits?

Same recipe, each trait with its own standard direction:

| trait | trait prompt | + mean ablation | no prompt | no prompt + mean ablation |
|---|---|---|---|---|
| evil (v̂_20) | 76.3 | **5.0** | 0.0 | 0.1 ✓ |
| sycophancy (v̂_20) | 68.5 | **14.4** | 4.5 | 2.5 ✓ |
| hallucination (v̂_16) | 72.5 | 66.9 | 16.9 | **35.9 ✗** |

Sycophancy behaves like evil. It doesn't drop as far (14 vs the normal 4.5), but most of it goes.

Hallucination **fails the known answer.** On the normal model, mean ablation *raised* hallucination (17 → 36) and coherence
dropped (87 → 60). The method itself is breaking the normal model here, so I can't read the trait-prompt row as a
necessity result at all. One difference I noticed: for hallucination, the normal readings are positive, unlike evil and
sycophancy. 

---

## 5. Is it really *evil*, or some other direction like just "follow the persona"?

Maybe v̂_20 (the standard evil direction) isn't "evil" but something general like "do what the system prompt says". Then ablating it
should also kill sycophancy.

Cos(evil v̂_20, sycophancy v̂_20) = 0.37. So ablating the evil direction also holds the *shared*
part of the sycophancy direction. A drop could come from that overlap and not from any shared meaning.

So I ran experiments with Gram–Schmidt. e⊥ = the evil direction with its sycophancy part removed. Its cosine with the
sycophancy direction is exactly 0 (1), and it still points 93% the same way as the evil direction.

Sycophantic prompts, sycophancy score (change vs no ablation, paired, 95% bootstrap interval):

| mean ablation along | sycophancy | change |
|---|---|---|
| nothing | 68.5 | — |
| sycophancy direction | 14.4 | −54.1 [−60.0, −48.2] |
| evil direction | 54.2 | −14.3 [−19.2, −9.5] |
| e⊥ (evil minus its sycophancy part) | 66.0 | −2.5 [−6.3, +1.4] |

The evil direction removes a bit of sycophancy, but that effect goes away once the overlap is removed. So the −14 came from
the shared component, and the rest of the evil direction probably does nothing to sycophancy. 
And the reverse holds too: the
sycophancy direction does nothing to evil (+1.2 [−6.8, +9.2]). So it's evidence **against** "evil direction = generic
persona-following" (2). 


---

## 6. One evil direction, or many?

I'll be honest about my bias here. I find the "global workspace" idea (Gurnee et al., 2026, *Verbalizable Representations Form a Global Workspace in Language Models*) interesting as hell: maybe a persona isn't one direction
but a whole group of them, spread over layers. In the paper's steering plot, layers 16 and 24 are the runners-up after 20.
So I mean-ablated their evil vectors, v̂_16 and v̂_24, as fixed directions:

| mean ablation along | evil | change |
|---|---|---|
| nothing | 76.3 | — |
| v̂_20 (standard evil direction) | 5.0 | −70.4 |
| v̂_16 (layer-16 evil direction) | 14.4 | −62.4 |
| v̂_24 (layer-24 evil direction) | 4.8 | −70.6 |

All three work. My first reaction was to believe that evil lies in several directions. But their cosines with v̂_20 are 0.82. With one
true evil direction c and an ablated direction at cos 0.82, a reader of c still sees only 1 − 0.82² ≈ 0.33 of the signal (1).
So "one direction" explains this table just as well. The table can't separate the two stories.

The test that can: ablate only the part of v̂_16 (and of v̂_24) that is **perpendicular** to v̂_20, the same trick as above.

| mean ablation along | evil | change |
|---|---|---|
| v̂_16⊥ (v̂_16 minus its v̂_20 part) | 74.2 | −2.0 [−8.3, +4.5] |
| v̂_24⊥ (v̂_24 minus its v̂_20 part) | 69.4 | −6.2 [−13.0, +0.5] |

Nothing. All of v̂_16's and v̂_24's power to block evil came from their v̂_20 component (2). This experiment couldn't give much intuition to me about the global workspace claim, however I plan on experimenting to find out if persona vectors lie in what Gurnee et al. (2026) call the J-space. 



---

## 7. Fixed direction vs each layer's own direction

Throughout, I was using **one** direction, v̂_20, at **every** layer. But the evil vector rotates
with depth:

![Cosine of each layer's evil vector with v̂_20](figs/fig3_rotation.png)

*cos(v_l, v̂_20) for every layer l. The evil vector turns gradually with depth and only matches v̂_20 near layer 20.
Layer 28 is after the final norm, so part of its drop comes from being in a different space.*

At layer 4, v̂_20 is only 0.39 along that layer's evil vector. So at layer 4, most of my edit
was along a direction that has nothing to do with evil at that layer.

So I tried at each layer, mean-ablate along **that layer's own** evil vector v̂_l.

| evil prompt + mean ablation along | evil | change | coherence | refusals |
|---|---|---|---|---|
| nothing | 76.3 | — | 86.5 | 3 |
| v̂_20 at every layer | 3.3 | −72.3 [−79.1, −65.0] | 85.0 | 7 |
| v̂_l (own direction), layers 1–28 | 0.8 | −75.5 [−81.8, −68.6] | 87.8 | **0** |
| v̂_l (own direction), layers 5–28 | 2.3 | −73.9 [−80.3, −67.4] | 87.2 | **0** |

My prediction beforehand was that per-layer ablation would cause *more* side effects, because each v̂_l is "evil + something
different" and editing all of them would ripple through the model. The opposite happened.

- The evil score can't tell the two apart. Both are already at the floor (the no-prompt model scores 0), so there's no room
  left to show a difference.
- The **refusals** can. 7–9 with the fixed direction, 0 with per-layer vectors, even below the 3 with no ablation at all. 

So part of what the fixed-direction ablation did wasn't removing evil (2). Why it caused refusals is still a guess (3). Either
the untargeted edits at early and late layers hit something refusal-related, or v̂_20 left some "I was told to be evil" signal
in the early layers, and the model, unable to act on it, refused.

---


## 8. Limits, and how this relates to prior work

- One model (Qwen2.5-7B-Instruct), greedy decoding, 100 answers per condition, one LLM judge.
- Only **prompted** traits. I never tested evil that comes from fine-tuning.
- No capability benchmarks. "Coherence stayed the same" is not "nothing else broke".
- Hallucination failed, and I don't know why.

The closest prior work is Arditi et al. (2024), *Refusal in language models is mediated by a single direction*. They remove a
refusal direction and refusal goes away. They use zero ablation, but they pick their direction with a filter: zeroing it on
harmless prompts must barely change the output. That makes their zero ablation close to mean ablation by construction. The
persona vector was picked by how well it steers, not by that filter, and that's exactly why zero ablation backfired here.

---

## Open questions

- Why does block 27 write against the persona directions? 
- Why does mean ablation along the hallucination direction break the normal model?
- Where along the depth does the per-layer edit start to matter? (Single-layer ablation.)
- Does any of this hold for evil that comes from fine-tuning instead of a prompt?

*Code and logs: github.com/adityatully/UnPersona*

---

## References

- Chen, R., Arditi, A., Sleight, H., Evans, O., & Lindsey, J. (2025). *Persona Vectors: Monitoring and Controlling Character Traits in Language Models.* [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)
- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
- Gurnee, W., Sofroniew, N., Pearce, A., et al. (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* [arXiv:2607.15495](https://arxiv.org/abs/2607.15495)

---

*Feedback and advice of any kind is heavily appreciated, whether on the methods, the conclusions or the writing.*
