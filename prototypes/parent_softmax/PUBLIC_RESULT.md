# Public trial: the softmax shows no clear gain over the closest name

Run once on January 2, 2027 (UTC), at `a53b0595c`. The plan, the code and the table were fixed by hash before the fit, and nothing was
tuned after it. The numbers are in `public_trial_result.json`.

**The question** is which English parents Simple English Wikipedia keeps. It isn't how John files, so nothing here says what the
model would do on his folders.

## Right picks

The model learned from 302 categories in 106 groups and was tested on 139 others in 50 groups. A pick is right if Simple English
keeps that parent. In 92 of the 139 it keeps just one, and 88 have only two to pick from. So a blind pick is already right 55.3% of
the time.

| How the parent is picked | Right | Lead of the softmax, points | 95% interval |
|---|---|---|---|
| **Softmax on all three** | 61.2% | | |
| Closest name | 60.4% | 0.7 | −7.5 to 8.8 |
| Fewest children | 56.5% | 4.7 | −6.1 to 13.2 |
| Blind pick | 55.3% | 5.9 | −4.5 to 15.5 |
| Fewest descendants | 53.0% | 8.2 | −1.9 to 17.6 |
| Fewest descendants, 2 to 32 children | 48.2% | 12.9 | 0.0 to 22.8 |

By the rule set beforehand, every line is "no clear difference on these examples". It asks for a lead of 10 points or more and an
interval above zero. The last line has the lead, but the low end of its interval, which rounds to 0.0, isn't above zero before
rounding. That rule is in the style of `closest_span/3` and isn't exactly it.

## What each feature adds

| Softmax on | Right | Log loss, lower is better |
|---|---|---|
| Distance alone | 60.4% | 0.8431 |
| Children and distance | 61.2% | 0.8434 |
| All three | 61.2% | 0.8554 |
| Descendants and distance | 64.7% | 0.8556 |
| Children alone | 56.5% | 0.8691 |
| Blind pick | 55.3% | 0.8709 |
| Descendants alone | 53.0% | 0.8882 |
| Descendants and children | 48.2% | 0.8892 |

These have no intervals, so small gaps mean little. All four models with distance have a lower log loss than the blind pick, and
adding the two counts to distance didn't lower it here. Two features got more picks right than three here. That was seen after the run,
so it's no reason to drop one.

With all three, the weights per standard deviation are −0.67 for distance, −0.45 for descendants and 0.10 for children. So the
model prefers a close name and, with the other two held equal, fewer descendants. The weight of children points the other way. The
two counts rise together, so their weights shouldn't be read one by one.

## What it doesn't show

- It doesn't show that the softmax is no better than the closest name. The interval runs from 7.5 points behind to
  8.8 points ahead.
- Editors of a smaller wiki choose which parents to keep. That isn't the same as the best single home.
- The test categories share parents, so the 139 count for about 24 groups of even size.

## What follows

The model and its code work on real names and counts. The design for John's folders stays as it is, and its main comparison is still
with the closest name.

## Files

| File | SHA-256 |
|---|---|
| `public_table.jsonl`, made on John's PC at `f00625fa8` | `6419d24cd1795d4b4e908ecc3a271a024717b4f0d5ad66d74c04cc80ab7fe358` |
| `public_table_receipt.json` | `20e162c8ba2aecd09805fecdf0b956e1567916576140acf21e2be76f4e52ef46` |
| `public_trial_started.json`, written before the fit | `e14b8d4087e2f2e651d4f1d6f72a109cffb517e84a4d59aa796ccf0283f2a1f5` |
| `public_trial_result.json` | `6dcdd5a4039b203251dcdc8ddf67e9b72a6edca50c8cc390300e7067523d2dbc` |
