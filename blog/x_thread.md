# X thread draft

Each post is 280 characters or fewer. Attach the images where marked.

---

**1/** [attach figs/fig2_all_ablations.png]

I tried removing the "evil" persona vector from Qwen2.5-7B to see if it's actually necessary, not just sufficient.

First attempt: removing it made the model MORE evil (76 → 91), and the normal model with no evil prompt turned evil too (0 → 54).

🧵

---

**2/**

Context: the Persona Vectors paper showed that adding a trait direction to the residual stream causes the trait (sufficiency).

I wanted the other half. If the model is told to be evil and I take that direction away, does the evil go away? (necessity)

---

**3/**

Why zero ablation backfired: the normal assistant doesn't sit at 0 on the evil direction, it sits far on the negative side.

So "set it to 0" isn't removal, it's a push toward evil. Like "removing the heater" by setting the room to 0°C.

---

**4/**

Fix: mean ablation. Hold the reading along the direction at its *normal* value (from no-prompt runs) instead of 0.

Evil: 76 → 5, coherence unchanged, normal model unchanged.

Works for sycophancy too (68 → 14). Fails for hallucination: it breaks the normal model there.

---

**5/**

Is it really "evil" or just "follow the system prompt"?

I removed from each direction the part it shares with the other trait (Gram–Schmidt) and ablated what was left. Evil and sycophancy only interact through their overlap. The rest is trait-specific.

---

**6/**

One evil direction or many? I wanted the "many directions" story to be true ngl.

Evil vectors from layers 16 and 24 also block evil, but only through the part they share with layer 20. Their perpendicular parts do nothing.

---

**7/** [attach figs/fig3_rotation.png]

The evil vector rotates with depth, so one fixed direction at every layer is a bit off.

Ablating each layer's own evil vector removes evil just as well, and kills a weird side effect: refusals went 7–9/100 → 0.

---

**8/**

Caveats: one model, greedy decoding, 100 answers per condition, one LLM judge, prompted traits only, no capability evals.

Full write-up with all the tables + code: [LINK]

First interp project, so feedback and advice of any kind is heavily appreciated 🙏

---

**9/** (reply to your own thread, or quote the paper's announcement post)

Built on Persona Vectors by @RunjinChen @andyarditi @sleight_henry @OwainEvans_UK @Jack_W_Lindsey (@AnthropicAI Fellows), and the zero vs mean ablation story connects to "Refusal is mediated by a single direction" by @andyarditi @NeelNanda5 et al.
