# Worked example for the coding

Two conversations coded with [the codebook](codebook.md), to show how it works in practice. Read it before the pilot. They come from the transcripts set aside for drafting, so they are in neither the pilot nor the real coding.

**This is an example, not an answer key.** It was drafted with an AI tool from the draft codebook, and nobody has checked it yet. The rows marked "close call" could reasonably be coded another way. If you would code one differently, write that down for the discussion after the pilot.

Three things to notice:

- An answer can have several codes. Go through all ten before you move on, and do not stop at the first one that fits.
- Code the words, not what is probably behind them.
- `LIVING` and `HOPES` do not come up here. The codebook has a quote for each.

## A therapy session

DialogPII `EN_therapy_1`. The interviewer's turns are left out here.

| Row | What they say | Codes | Why |
|---|---|---|---|
| 2 | Yeah, well… I guess it's mostly about uni. My dissertation, specifically. And… just everything feeling a bit much right now. | `FEELINGS`, `WORK` | The dissertation is study, so `WORK`. "Everything feeling a bit much" is how they feel. |
| 4 | It's the pressure, I suppose. My dissertation feels like this huge mountain, and I just… can't seem to start. Or when I do, I second-guess everything. And it's not just that. I’m finding it hard to sleep, and I haven't really been hanging out with Ruby and Tom, my flatmates, much. | `SYMPTOMS`, `FEELINGS`, `SELF`, `WORK`, `RELATIONS` | Hard to sleep is `SYMPTOMS`. Pressure is a feeling. Second-guessing everything is doubt about themselves. Seeing less of the flatmates is `RELATIONS`. |
| 6 | Yeah, I guess so. Always have, really. Especially with school. My parents, Keira and Vijay, they're both teachers, so academics were always a big thing at home in Rotherham. They really pushed me. And now, I’m the first in the family to go to university, so there’s… a lot riding on it, I feel. | `COURSE`, `SELF`, `WORK`, `RELATIONS` | The question was about self-doubt, and "always have" says how long: `SELF` and `COURSE`. The parents pushed them: `RELATIONS`. **Close call:** "a lot riding on it" describes the situation more than an emotion, so no `FEELINGS`. |
| 8 | Both, I think. I mean, they've always been supportive, but it’s always been about doing well. And now, with my dissertation, I look at it and just think, "What if it's not good enough?" I spend hours just scrolling through job boards for companies like ARM Holdings or Sky Betting & Gaming, and then I just feel even worse, like I'm not capable. | `FEELINGS`, `SELF`, `WORK`, `RELATIONS` | "Not capable" is `SELF`, "feel even worse" is `FEELINGS`. **Close call:** the job boards could be a way of avoiding the dissertation, but they do not say so. Code what is said, so no `COPING`. |
| 10 | Probably. I used to love playing five-a-side down at Goodwin Sports Centre, but even that feels like too much effort now. I just get stuck in my head. And my best friend, Ben, he just landed a grad job, which… doesn't help. Makes me feel even more behind. | `SELF`, `RELATIONS`, `COPING` | Giving up football is a hobby given up, which the codebook puts under `COPING`. Feeling "behind" is a judgement about themselves. **Close call:** the new job makes them feel behind, but it is the friend's and not their own, so no `WORK`. |
| 12 | Just… what if I fail? What if I disappoint everyone? Especially my nan, Margaret, in Wickersley. I go visit her most Sundays, and she's always so proud. I don't want to let her down either. It just feels like I should be doing more, but I can't. | `FEELINGS`, `SELF`, `RELATIONS` | Fear of failing and of disappointing people, and visits to a grandmother. |
| 14 | Like a knot in my stomach. And my chest feels tight. It's just… a constant buzz of anxiety. I try to work, but then I just get distracted or overwhelmed and end up doing nothing. | `SYMPTOMS`, `FEELINGS`, `WORK` | A knot and a tight chest are in the body, anxiety is the feeling, and it stops them working. |
| 16 | Yeah… that sounds… okay. I guess there’s a lot to unpack. | `NONE` | Only agrees with the therapist. Nothing about a theme. |

## A medical interview

DialogPII `EN_anamnesis_1`. The interviewer's turns are left out here.

| Row | What they say | Codes | Why |
|---|---|---|---|
| 2 | Morning, Doctor. Yeah, thanks, I'm alright, all things considered. Still a bit confused about what happened yesterday. | `NONE` | Mostly a greeting. **Close call:** "a bit confused about what happened" means they do not understand it, so it is read here as neither an emotion nor a symptom. |
| 4 | I work as an electrician for City Electrical Solutions, and I was on a building site over in Hackney. It was around 7 pm when I suddenly started sweating really heavily. I felt really weird, my heart was racing, and then I had to throw up. My mates said I seemed confused as well. They quickly gave me some sugar 'cause I've only recently been diagnosed with diabetes. After that, I felt better, and my blood sugar, which we measured, was 9.9. | `SYMPTOMS`, `MEDICAL`, `COURSE`, `WORK`, `RELATIONS` | Sweating and vomiting, the diabetes diagnosis, when it started, and their job. **Close call:** the colleagues are part of the medical story, but they notice and help, and the codebook counts support from colleagues as `RELATIONS`. |
| 6 | Oh, about a month ago. My GP, Dr. Chudburry on Green Lane, he picked it up. I'd been noticing for a while that I was really thirsty, like, drinking four litres a day easily, and constantly needing the loo. It was particularly bad early in the year. Now I'm on tablets for it, and I'm trying to eat healthier too, less sugar and that. | `SYMPTOMS`, `MEDICAL`, `COURSE`, `COPING` | Thirst, tablets and the GP, how long it has been going on, and eating healthier as something they do themselves. |
| 8 | No, just the diabetes tablets, that's Metformin 1000 mg twice a day. No known allergies, but I can't take Aspirin, it gives me stomach problems. Oh, and I sometimes get migraines, like, two or three times a month, but they've been less frequent recently. | `SYMPTOMS`, `MEDICAL`, `COURSE` | Stomach problems are `SYMPTOMS`. Tablets, allergies and migraine, a named illness, are `MEDICAL`. How often the migraines come is `COURSE`. |
| 10 | My mum, she's 78, she's got Type 2 diabetes and high blood pressure as well. My dad passed away, unfortunately, he had a heart attack when he was 65. My two older sisters are healthy, thankfully, as far as I know. I'm married, my wife's Fatemeh, and we've got two kids – a son, Miles, he's 15 and goes to the Greenwood School, and a daughter, Sara, who's 12. | `MEDICAL`, `RELATIONS` | Illness in the family is `MEDICAL`. The wife and children are not mentioned because of an illness, so `RELATIONS` too. |
| 12 | No, no fever, no night sweats, and my weight's been pretty stable. Haven't had any nausea or vomiting since last night either. Bowels and waterworks are normal. I'm drinking about two litres a day now. What I have noticed, though, for the past two or three weeks, is a bit of a dry cough, no phlegm or anything. But no breathing problems, and no reduction in my energy levels or dizziness. | `SYMPTOMS`, `COURSE` | A symptom counts even when they say they do not have it. The cough has lasted two or three weeks. |
| 14 | No, not really. I get stress at work sometimes, but nothing out of the ordinary recently. And I hadn't had any infection either. I felt completely normal that day, maybe just ate a bit less than usual. I've certainly never had anything like what happened yesterday before. | `SYMPTOMS`, `COURSE`, `WORK` | Felt normal and ate less, never happened before, and stress at work. Only `SYMPTOMS` is also marked when something is absent, so "no infection" is not `MEDICAL`. **Close call:** they say the stress is nothing unusual, so no `FEELINGS`. |
| 16 | Hang on, here's my card. I'm registered with The City Road Medical Centre. And my number is: 123 456 7890. | `NONE` | The practice and the number are given for the file. |

The conversations are synthetic and come from DialogPII (Zenodo 20863452, CC BY 4.0).
