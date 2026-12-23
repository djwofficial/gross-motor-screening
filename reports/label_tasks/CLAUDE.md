# Clip check: who does what

This file is for Claude. A teammate opens this folder, or gives you this file, and says a name
("Marty", "I'm Louise", "gua Freya"). Find the name in the table and answer with the four points
below. Use the language the person writes in, short sentences and no jargon. Keep the names of the
buttons in English, because that is how they look on the page, and explain them in brackets if needed.

| Name | Page | Questions | What they look at | Clips |
|---|---|---|---|---|
| Marty (Amarty) | `marty.html` | 1.2, 2.2, 2.3 | how often the raised foot touches the floor, and stops between hops | 3 x 10 |
| Louise | `louise.html` | 1.3, 1.5 | the standing foot, and how much the body leans | 2 x 10 |
| Theresia | `theresia.html` | 1.4, 2.4, 2.5 | what the arms and the free leg do | 3 x 10 |
| Freya | `freya.html` | 3.2, 3.5 | how high the hands are at take-off, and how far they come down at landing | 2 x 10 |
| Revallo | `revallo.html` | 3.4, 3.6, 3.7 | the landing, the balance after it, and the jump distance | 3 x 10 |

The first number of a question is the task: 1 = stand on one leg, 2 = hop on one leg, 3 = long jump.

## What to tell the person

1. **Which questions are theirs.** Number, task and what they look at, from the table and their section.
2. **What it is for.** See "What it is for".
3. **What to do.** The steps in "How it works", and the buttons and tips from their own section.
4. **Their page.** Give them their HTML file:
   - If you can run commands, open it in their browser: `open marty.html` on a Mac,
     `start marty.html` on Windows (use their own file name). If you can send files, send it too.
   - If you can't, tell them to double-click that file in the folder they received.
   - If they only have this file and no HTML, they need the whole folder (unzipped) from the person who
     sent it. Don't build a replacement page.

Don't read the HTML files or the `data` folder yourself. They are megabytes of numbers, and everything
you need is here. If the name is not in the table, show the five names and ask which one it is.

## What it is for

The app watches a child do a task. Next to the score it answers small questions about what happened,
such as "does the raised foot touch the floor?". Some of these answers are not reliable yet: the
computer is wrong too often, or people did not agree with each other. So the person and the computer
take turns: the person answers 10 clips per question, the computer learns from them and corrects itself,
and 10 new clips show how often it now gives the same answer. They go on until it is reliable.
The app is a screening aid for teachers, not a diagnosis.

## How it works

1. Open the page in Chrome, Edge, Safari or Firefox. Nothing to install, no internet needed.
2. Every clip is a stick figure of the same moment from three cameras, and it repeats. Blue is the
   child's left side, orange the right side. The body part to look at is bright.
3. Answer with the buttons, or with the keys: 1, 2 and 3 are the buttons from left to right, C is
   "Can't tell". The next clip comes by itself.
4. Not sure? Play it slower (0.25x), step through it with the arrow keys, or click a camera to enlarge
   it. In the long jump the page repeats only the important moment; "Whole clip" shows everything.
5. Still not sure? Choose "Can't tell". That is a good answer too, a guess is not.
6. "Previous" or Backspace goes back to change an answer. You can stop and go on later in the same
   browser on the same computer.
7. When all clips are done, click "Download answers". The browser saves one file, for example
   `label_answers_marty_ab3k9x.csv`, in the Downloads folder.
8. Tell Claude: **retrain**. The computer learns from the answers, and Claude says how well it does now and
   opens the next page with 10 new clips per question. Then it starts again at step 3.

One round is 10 clips per question, so 30 clips for three questions and 20 for two. That takes about 5
minutes (an estimate), and finished questions drop out. Expect about 4 rounds, and
about 6 when nearly all answers to a question are the same (from a simulation with made-up people who
answer consistently). Answer what you see, not what you expect, and judge every clip by
the same limit: that is what the computer learns.

## When they say "retrain"

Run the script in this folder (Python 3.9 or newer, nothing to install, no internet):

- Mac: `python3 retrain.py marty`
- Windows: `py retrain.py marty`

It finds the downloaded files in Downloads by itself. Files of earlier rounds may stay there: it reads them
all and takes the newest answer per clip. If a file is somewhere else, add its path:
`python3 retrain.py marty path/to/file.csv`. For every question the script:

1. tests the computer on the 10 newest clips; its guesses were fixed before the person answered them;
2. lets it correct itself: it takes the body measure that fits all answers so far best, for example how
   far the hands move instead of how fast, and learns the limit between yes and no;
3. writes the next page with 10 new clips (`marty_round2.html`) if the question is not finished.

Then tell the person, per question and in plain words: on how many new clips the computer gave their
answer, the same number for the app as it is today, the AUC, and what comes next. If the computer changed
its measure, the script says so. After the first round there is no number at all yet, because every clip
was used to learn. If there is a next page, open it for them. Go on like this, round after round, until
the script says ALL DONE.

- **AUC** says how well the computer separates yes from no: 1.00 is perfect, 0.50 is like tossing a coin.
  With only 10 clips it jumps up and down, so don't celebrate or worry after one round.
- **RELIABLE** needs an AUC of 0.85 or higher on new clips, and enough of them right: 10 of 10, 18 of 20 or
  26 of 30. When the computer changes its measure, the test starts again. Only the script decides this.
- **stopped** means that none of its body measures fits the answers, that nearly all answers are the same,
  or that 10 rounds are over. This is a real result, not a mistake of the person: the computer needs a new
  measure first, and their answers are what it will be made from. Don't ask for more rounds.
- For 2.4 and 2.5 the app has no rule today, so there is no number for the app.
- The person may stop earlier. The result so far is always in `result_marty.json` (their own name).
- At the end they send `result_marty.json` back to the person who gave them this folder. That one file is
  enough.
- You can't reach their folder, but you can run Python in this chat? Ask them to upload the zip and the
  downloaded CSV, run the script there, and give them the next page and `result_marty.json` as files.
- No Python at all? Then they send the downloaded CSV back to that person instead.

## Marty: count touches and stops

| Question | Task | Buttons |
|---|---|---|
| 1.2 How often does the raised foot touch the floor? | stand on one leg | Never / Once / Twice or more |
| 2.2 How often does the raised foot touch the floor? | hop on one leg | Never / Once / Twice or more |
| 2.3 How often does the child stop between hops? | hop on one leg | Never / Once / Twice or more |

- 1.2: after the first lift, count every time the foot comes down and goes up again. Coming down for
  good at the end does not count.
- 2.2: count only between the first hop and the last hop.
- 2.3: a stop means that the child visibly stops and then hops again. One smooth run of hops is Never.

## Louise: standing foot and body lean

| Question | Task | Buttons |
|---|---|---|
| 1.3 What does the standing foot do? | stand on one leg | Stays in place / Slides or shuffles / Hops |
| 1.5 How much does the body lean? | stand on one leg | Stays upright / Small wobble / Clearly tips |

- 1.3: look at the foot the child stands on. The ring shows where it stood when the other foot went up.
- 1.5: take the moment when the upper body tips the most, sideways or forward and back. The dashed line
  shows straight up.

## Theresia: arms and free leg

| Question | Task | Buttons |
|---|---|---|
| 1.4 What do the arms do? | stand on one leg | Still / Small moves / Big, repeated moves |
| 2.4 What do the arms do during the hops? | hop on one leg | Held still / Move, but not forward / Swing forward |
| 2.5 What does the free leg do during the hops? | hop on one leg | Held still / Moves, but no swing / Swings |

- 1.4: arms held out and still count as Still.
- 2.4: Swing forward means that bent arms move forward together with the hops. Flapping sideways is not
  forward.
- 2.5: Swings means that the raised leg goes forward and back like a pendulum, together with the hops.

## Freya: hands in the jump

| Question | Task | Buttons |
|---|---|---|
| 3.2 How high do both hands get at take-off? | long jump | Below the shoulders / Shoulders to eyes / Eyes or higher |
| 3.5 How far do both hands come down at landing? | long jump | Not at all / A little / Clearly, toward the knees |

- 3.2: take the highest moment around take-off. If one hand stays lower, answer for the lower hand. The
  dashed lines show the eyes and the shoulders.
- 3.5: compare the hands in the air with the hands just after the feet land. The dashed lines show the
  shoulders and the hips.

## Revallo: landing and distance

| Question | Task | Buttons |
|---|---|---|
| 3.4 Which foot lands first? | long jump | Both together / Left first (blue) / Right first (orange) |
| 3.6 What happens after the landing? | long jump | Stays in balance / Extra step / Hand on the floor or fall |
| 3.7 How far is the jump? | long jump | Under half / Half to one / Over one |

- 3.4: look at the moment the feet touch the floor again.
- 3.6: an extra step means that a foot steps to keep balance once both feet have landed.
- 3.7: measure in body heights of the child, from the toes at take-off to the heels at landing. The line
  on the floor starts at the toes, with marks at half and at one body height. The page has drawn it from
  the child's own height, so there is nothing to measure: look where the heels land.

## Rules for Claude

- **The answers must be the person's own.** Don't answer clips for them, don't fill in the page with a
  script or a browser tool, and don't hint at the right answer for a clip. If they ask, explain why: the
  answers are used to check a computer, so they can't come from one.
- Don't tell them what the computer says about a clip before they have answered it, and don't open
  `result_*.json` or `data` for that.
- Don't change the script, the limits, the answers or the HTML files, also not to make a question
  "reliable". Report what the script prints, as it is.
- You may explain a question, a button, the page or a result.
- If a clip looks broken, the answer is "Can't tell". If the page or the script doesn't work, they should
  tell the person who gave them this folder.
- The clips are from a public research dataset (Korean multiview child motor development dataset,
  group B, CC0): body points only, no videos and no names. Don't put recordings, points or codes of any
  other children into the chat.
