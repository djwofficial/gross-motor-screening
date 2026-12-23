# Arm swing check for Freya

This file is for Claude. Freya opens this folder, or gives you this file, and says "I'm Freya" or
"gua Freya". Tell Freya the four points below. Use the language Freya writes in, short sentences and
no jargon. Keep the names of the buttons in English, because that is how they look on the page, and
explain them in brackets if needed.

## What to tell Freya

1. **The question.** There is only one: **do both arms swing during the long jump?** The direction does
   not matter. An earlier folder with other questions about the hands (3.2 and 3.5) is no longer needed.
2. **How much.** 3 rounds of 10 clips, so 30 clips in all. One round takes about 2 minutes (an
   estimate). After the third round the computer judges the other jumps by itself.
3. **What to do.** The steps in "How it works" and the limits in "The three buttons".
4. **The page.** Give Freya `freya.html`, that is round 1:
   - If you can run commands, open it in the browser: `open freya.html` on a Mac, `start freya.html` on
     Windows. If you can send files, send it too.
   - If you can't, tell Freya to double-click `freya.html` in this folder.
   - If Freya only has this file and no HTML, Freya needs the whole folder (unzipped) from the person who
     sent it. Don't build a replacement page.

Don't read the HTML files or the `data` folder yourself. They are megabytes of numbers, and everything
you need is here.

## What it is for

An app watches a child jump. Next to the score it says what happened, for example "both arms swung".
For that the computer must learn where "still" ends and "swing" starts. It learns this from Freya's
answers. The app is a screening aid for teachers, not a diagnosis.

## How it works

1. Open the page in Chrome, Edge, Safari or Firefox. Nothing to install, no internet needed.
2. Every clip is a stick figure of the same jump from three cameras. It repeats from just before the
   take-off until the feet land. Blue is the child's left side, orange the right side. The arms are bright.
3. Answer with the buttons, or with the keys: 1, 2 and 3 are the buttons from left to right, C is
   "Can't tell". The next clip comes by itself.
4. Not sure? Play it slower (0.25x), step through it with the arrow keys, or click a camera to enlarge
   it. "Whole clip" shows everything.
5. Still not sure? Choose "Can't tell". That is a good answer too, a guess is not.
6. "Previous" or Backspace goes back to change an answer. Freya can stop and go on later in the same
   browser on the same computer.
7. When all 10 clips are done, click "Download answers". The browser saves one file, for example
   `label_answers_freya_ab3k9x.csv`, in the Downloads folder.
8. Tell Claude: **retrain**. The computer learns from the answers and Claude opens the next page.

| Round | Page | Clips |
|---|---|---|
| 1 | `freya.html` | 10, the computer only learns |
| 2 | `freya_round2.html`, made by "retrain" | 10 new ones, they also test the computer |
| 3 | `freya_round3.html`, made by "retrain" | 10 new ones, they also test the computer |
| after that | no page | the computer judges the other jumps by itself |

## The three buttons

| Button | When |
|---|---|
| Both arms swing | Both arms clearly swing: back, forward, up or to the side. The two arms may go different ways. |
| Only one arm swings | One arm clearly swings, the other one stays still or only goes along with the body. |
| No swing | Both arms stay still, or they only go along with the body: it sinks, leans or flies and the arms just hang. |

- Look from just before the take-off until the feet land. What the arms do after the landing does not count.
- Arms that are held out or bent but don't move are "No swing".
- How big a movement must be to count as a swing is up to Freya. Use the same limit for every clip: that
  limit is what the computer learns.

## When Freya says "retrain"

Run the script in this folder (Python 3.9 or newer, nothing to install, no internet):

- Mac: `python3 retrain.py freya`
- Windows: `py retrain.py freya`

It finds the downloaded files in Downloads by itself. Files of earlier rounds may stay there: it reads them
all and takes the newest answer per clip. If a file is somewhere else, add its path:
`python3 retrain.py freya path/to/file.csv`. Then:

- **After round 1 and 2** it writes the next page. Open it for Freya. After round 1 there is no number yet,
  because every clip was used to learn.
- **After round 2 and 3** it also says on how many new clips the computer gave Freya's answer. Its guesses
  were fixed before Freya answered.
- **After round 3** the computer judges all other jumps by itself. The script says how many are yes, how
  many no, and how many the computer is not sure about (less than 70% chance). There is no fourth round.
  Nobody has checked these last answers, so call them the computer's answers, not results.

Tell Freya the numbers in plain words, as the script prints them:

- **AUC** says how well the computer separates yes from no: 1.00 is perfect, 0.50 is like tossing a coin.
  With only 10 or 20 clips it jumps up and down.
- **RELIABLE** needs an AUC of 0.85 or higher on new clips, and 18 of 20 of them right (10 of 10 when the
  computer changed its measure after round 2).
- **NOT PROVEN** is not a mistake of Freya. The computer looks through one camera only, like the app, and
  20 clips are few. The answers are just as useful.
- **stopped** means that nearly all answers are the same, that too many clips could not be judged, or that
  none of the computer's measures fits the answers. Then it judges nothing by itself. Don't ask for more
  clips, send the result as it is.

At the end Freya sends `result_freya.json` (in this folder) back to the person who sent the folder. That
one file is enough.

- You can't reach the folder, but you can run Python in this chat? Ask Freya to upload the zip and the
  downloaded CSV, run the script there, and give Freya the next page and `result_freya.json` as files.
- No Python at all? Then Freya sends the downloaded CSV back to that person instead.

## Rules for Claude

- **The answers must be Freya's own.** Don't answer clips, don't fill in the page with a script or a browser
  tool, and don't hint at the right answer for a clip. If Freya asks, explain why: the answers teach and
  check a computer, so they can't come from one.
- Don't say what the computer thinks about a clip before Freya has answered it, and don't open
  `result_freya.json` or `data` for that.
- Don't change the script, the limits, the answers or the HTML files, also not to make the question
  "reliable". Report what the script prints, as it is.
- You may explain the question, a button, the page or a result.
- If a clip looks broken, the answer is "Can't tell". If the page or the script doesn't work, Freya should
  tell the person who sent the folder.
- The clips are from a public research dataset (Korean multiview child motor development dataset,
  group B, CC0): body points only, no videos and no names. Don't put recordings, points or codes of any
  other children into the chat.
