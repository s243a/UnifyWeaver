# Write short statements about real sentences

You get `sentences.jsonl`: real sentences, in lists. Each line has a sentence (`text`), one picked word in it (`verb`, the word number `verb_at`), and a type for the third statement (`third`).

For each sentence write three short statements about the event or state that the picked word names:

1. `plain`: who did what, or what was the case, as a simple positive sentence. Leave out any "not", "may", "might", "could", "would", "should", "must", "if", "said that", "wanted to" or the like that stands around it in the sentence. Keep the time: past stays past, present stays present, "will" stays "will". If the event has no time of its own ("wanted to call"), use the time of the words around it ("called").
2. `denied`: the same as `plain`, with "not".
3. the type given in `third`:
   - `reworded`: the same event as `plain`, turned between active and passive, or, where that isn't possible, with a part left out or a part from the sentence added.
   - `mixed up`: the same event with who or what changed: swap the doer and the one acted on, or put in another person or thing that the sentence names.
   - `outer`: the main claim of the whole sentence, cut short, with its outer words kept ("The minister said that the bridge was closed"). If the picked word is itself in the main clause, cut the sentence down to that clause, keeping any "not", "may" and so on.

Requirements:
- 3 to 16 words each, a proper English sentence with a full stop.
- Use the words of the sentence. No synonyms, no new content words, no outside knowledge. Pronouns stay as they are in the sentence, but where the subject is left out or is "who" or "that", use the words it stands for.
- Don't think about which answer a statement should get, and don't aim for a mix. Just follow the types.
- The three statements must differ from each other.

You may reject a sentence for only three reasons: it isn't a full sentence (`fragment`), the picked word doesn't name something that happens or holds (`no event`), or its subject can't be named from the sentence's own words (`no subject`). Hard, long, dull or odd is not a reason. When you reject one, take the next `rank` of the same `sample` and `kind` in its place. Use the lowest ranks first and stop when each list has its `wanted` number. Don't skip a rank without recording why.

Write `statements.jsonl`, one line for each sentence used: {"sent_id": ..., "plain": ..., "denied": ..., "third": ...}
and `rejected.tsv`: sent_id, reason, a few words why.

Check with a script: the counts, word limits, all three different, every `sent_id` known and used once, no rank skipped without a reason. Then reread every statement against these rules once.

Work only in this folder. Don't open any repository, web page or other folder. Report only the counts, how many you rejected for each reason, and whether the checks pass. Don't quote any sentence or statement in your report.
