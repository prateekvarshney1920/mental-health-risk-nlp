# Architecture

Last updated: 2 October 2026 · Phase 0

This file describes two different things, kept strictly apart: the architecture the project is aiming at, and the prototype that exists today. They are not the same system and must not be read as one.

---

# TARGET ARCHITECTURE — NOT YET IMPLEMENTED

Nothing in this section exists in code. It is the design the project is building toward.

## Flow

```
User text
    ↓
Preprocessing              cleaning, normalisation, tokenisation
    ↓                      pronouns and negation retained
ML / BERT model            fine-tuned transformer, shared with training
    ↓
Risk score                 model output mapped to [0,1]
    ↓
Risk band                  Low / Moderate / High, with borderline flag
    ↓                      confidence computed alongside
Explainability             SHAP and LIME attribution over the input
    ↓
Temporal history           score stored against a hashed session id
    ↓                      smoothed series, change detection
Backend API                single service exposing the above
    ↓
Dashboard                  entry, result, explanation, trend, review
```

## Component responsibilities

| Component | Responsibility | Phase |
|---|---|---|
| Preprocessing | Produce exactly the text form the model was trained on | 1 |
| Model | Text in, logits out. No business logic | 3 |
| Risk layer | Logits to score, band, confidence, borderline, abstention | 4 |
| Crisis rule layer | Independent expression matching, OR-gated with the band | 4 |
| Explainability | Token attributions plus the name of the method that produced them | 5 |
| Temporal | Smoothing and change detection over a session's stored scores | 6 |
| API | Request handling, storage, response assembly | 7 |
| Dashboard | Display only. No scoring logic | 8 |

## Design decisions worth recording

**Preprocessing is one shared module.** The training scripts and the API import the same code. If the API cleans text differently from how the training data was cleaned, the model degrades silently and the reported metrics stop describing the deployed system. This is the most common way a project of this shape goes wrong.

**The dashboard performs no scoring.** All inference happens server-side. When the model is unavailable the interface shows an error; it never falls back to local scoring, because a silent fallback is how an untrained demonstration gets mistaken for a trained system.

**The crisis rule layer is independent of the model.** It is OR-gated with the band, so resources appear if either the rule or the model indicates elevated risk. A model false negative cannot suppress a crisis signal. This is a safeguard, not a research contribution.

**Every explanation carries its method name.** The API returns the method that produced the attributions, and the interface renders that string. The interface therefore cannot claim SHAP when something else ran.

**Abstention is a first-class state.** Below a confidence floor, no band is shown at all. If this is retained, the abstention rate and the accuracy on non-abstained cases must both be reported, since abstention trivially improves metrics by declining hard cases.

---

# CURRENT PROTOTYPE — RULE-BASED DEMONSTRATION

This is what exists today. It is an interface demonstration, not an implementation of the architecture above.

## What it is

A single HTML file. Everything runs in the browser: the interface, a hand-written lexicon scorer, a smoothing routine, and browser-local storage. There is no server, no trained model, no database.

```
Browser (single HTML file)
├── Views            entry, trend, reviewer queue, API contract
├── Scoring          hand-written lexicon of roughly 80 terms
├── Smoothing        exponentially weighted moving average, parameter chosen by hand
└── Storage          browser localStorage, unhashed, device-local
```

## What it demonstrates

Interface design and interaction states: risk band display, borderline marking, the low-confidence abstention state, token highlighting, ranked drivers, a trend view with change marking, crisis resource display, and a reviewer feedback control.

These are genuine design contributions and are worth showing.

## What it does not demonstrate

Any model behaviour at all. Specifically, the prototype does **not** contain:

- a trained model of any kind
- SHAP or LIME — the token shading is lexicon-derived and is demonstration highlighting only
- a justified smoothing parameter
- validated risk thresholds
- any server, API or database
- any privacy mechanism beyond not sending data anywhere

## Rules for using it

1. Every screenshot states that scoring is rule-based and no trained model is loaded.
2. The token highlighting is never captioned as SHAP or LIME output.
3. No number produced by the prototype is reported as a result.
4. When the real model lands in Phase 8, the stub scorer is deleted from the frontend entirely, not commented out.

## Gap between the two

| Component | Target | Prototype |
|---|---|---|
| Scoring | Fine-tuned transformer | Hand-written lexicon |
| Explanation | SHAP and LIME | Lexicon weights |
| Smoothing parameter | Justified by sensitivity analysis or citation | Chosen by hand |
| Thresholds | Reported with band distribution on test data | Design values, unvalidated |
| Storage | Server-side, hashed session, text not retained | Browser localStorage |
| Inference | Server-side | In-browser |

Closing this gap is Phases 1 through 9.
