# Codebook for the thematic coding (RQ2, usefulness)

**Status: draft of 27 December 2026, not frozen.** All three coders must read it, try it on the pilot and agree on changes. After that it is frozen, with the date written here, and nobody changes it during the coding.

## What we are measuring

Whether a transcript still gets the same themes after it has been anonymised. The material is 30 DialogPII transcripts, 15 therapy sessions and 15 medical interviews.

| Who | Codes what | Used for |
|---|---|---|
| Three AI coders (open models) | all 30 transcripts, as original and at L1, L2 and L3 | the agreement at each level, and the ceiling: two models on the same originals |
| The three of us | 6 of those transcripts: each is coded as original by two of us and at L2 by the third | the check that the AI coders code like people, and whether L2 costs people agreement too |

The proposal said that the three of us code everything; our supervisor agreed to this change (`docs/DECISIONS.md`, 27 December 2026). The paper and the report call the AI coders AI coders.

The rules 1 to 5 and the codes below are given to the AI coders word for word.

## How to code

1. **The unit is one participant turn**, the yellow rows (`Person2`). Read the grey interviewer rows for context, but do not code them.
2. **Mark every code that the turn clearly expresses** with an `x`. A turn can have several codes.
3. **If no code applies, mark `NONE`.** Every yellow row needs at least one mark, so that a skipped row can be told apart from an empty one. Greetings, thanks, plain yes or no, and personal details given for the file (name, date of birth, address, phone, insurance or NHS number) are `NONE`.
4. **Code what is said, not what you suspect.** You may use the turns before it to understand what a turn refers to.
5. **Do not guess what is behind a placeholder.** `[PERSON_2]`, `[LOC]` or "a city in the north" is all you know. Mark a code only if the text that is left supports it. If `[DEM]` could be a job or an age, it is not `WORK` unless the rest of the turn shows that it is.
6. **Follow the order in your sheet.** The three forms are mixed on purpose. Transcripts are only called `T01`, `T02` and so on; `manifest.json` says which is which, so do not open it.
7. **Work alone.** Do not discuss transcripts, look at another person's sheet, look up the original of an anonymised transcript, or use an AI tool to code. Write doubts in the `note` column.

## Codes

### `SYMPTOMS`: bodily symptoms

What the participant feels or notices in the body, including sleep, appetite and tiredness. Also when they say a symptom is absent.

- Yes: "Like a knot in my stomach. And my chest feels tight."
- Not: a named illness or a treatment (`MEDICAL`); a feeling with no bodily sign (`FEELINGS`).

### `MEDICAL`: illness, treatment and care

Diagnoses, medication, allergies, tests, operations, hospital stays, doctors who treated them, and illness in the family.

- Yes: "Now I'm on tablets for it"
- Not: the symptom itself (`SYMPTOMS`); only saying that there is no illness, allergy or medication. Something absent counts for `SYMPTOMS` only.

### `COURSE`: how the problem developed

When the problem started, how long it has lasted, how often it comes, what set it off, or whether it is getting better or worse.

- Yes: "It's been getting worse again for about a week now."
- Yes: "It really kicked in after that big project last year"
- Not: a date or age that says nothing about the problem, such as a date of birth.

### `FEELINGS`: emotions

Emotions and mood the participant expresses about themselves: sadness, worry, fear, guilt, loneliness, relief, pride.

- Yes: "It makes me feel isolated."
- Not: politeness ("I'm glad to meet you"); a bodily sign alone (`SYMPTOMS`).

### `SELF`: self-image and purpose

How the participant sees or judges themselves: doubt, failure, not being good enough, losing a role, who they used to be.

- Yes: "like I'm not capable"
- Not: an emotion with no judgement about themselves (`FEELINGS`).

### `WORK`: work, study and money

Job, employer, studies, workload, career or finances, including the effect of the problem on them.

- Yes: "now every deadline feels like a cliff edge"
- Not: someone else's job mentioned only in passing (`RELATIONS` if the person matters in the turn).

### `RELATIONS`: other people

Partner, family, friends, colleagues or pets as part of the participant's life: contact, support, conflict, loss, or not wanting to burden them.

- Yes: "I just can't bring myself to burden her with all this."
- Not: a relative mentioned only for a medical history (`MEDICAL`).

### `LIVING`: home, place and life changes

Where and how the participant lives, moving, belonging to a place or culture, and changes in daily life such as retirement or children leaving home.

- Yes: "We moved here last autumn because my wife got a new job."
- Not: an address given for the file (`NONE`); a place that is only where something happened.

### `COPING`: what they do about it

What the participant does to deal with the problem or avoid it, whether it helps or not, including habits such as alcohol, smoking, diet, exercise and hobbies given up.

- Yes: "have a few drinks to try and quiet things down"
- Not: prescribed treatment (`MEDICAL`).

### `HOPES`: wishes and expectations

What the participant wants to change, hopes for, or expects or asks from the conversation or the care.

- Yes: "To feel… more like I belong."
- Not: "Thanks, that's all" (`NONE`).

## Steps

1. **Read** this document and the [worked example](coding_example.md).
2. **Pilot.** Everyone codes the four pilot transcripts alone, in `data/coding/pilot/`. The codebook quotes none of them. Code in Excel, or in the browser with `uv run python app/coding_page.py <name> --pilot`; both fill in the same file.
3. **Compare** with `uv run python scripts/coding_agreement.py --pilot`, discuss the codes with low agreement, and change the definitions. Save the output in the decision log first.
4. **Freeze.** Write the date at the top and log it in `docs/DECISIONS.md`. Then one person makes the sheets for the human sample with `scripts/make_coding_sheets.py --sample` and commits them, and the AI coders run on the 30 transcripts (`docs/HPC.md`).
5. **Code the sample.** Everyone codes their sheet in `data/coding/sample/` alone, carefully, without help from an AI tool and before looking at any AI coding: `uv run python app/coding_page.py <name> --sample`. Use the page and not Excel, because it shows the conversation only up to the turn you code, as the AI coders see it. Share it only when all three are finished.
6. **Analyse** with `scripts/ai_coding_agreement.py`: first `--practice`, which decides which AI coders take part, then the agreement per level, and with `--human` the check against people.

## Where this comes from

The codes were drafted from ten DialogPII transcripts that are kept out of the coding (`data/splits/dialogpii_coding.json`), without looking at the 30 that are coded or at their anonymised versions. `COURSE`, `WORK`, `RELATIONS` and `LIVING` depend on the kind of detail that anonymisation removes; the other codes depend on it less. The report gives the agreement per code, so this mix is visible.

The transcripts are synthetic and come from DialogPII (Zenodo 20863452, CC BY 4.0). The sheets contain them in original and anonymised form.
