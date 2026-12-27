# Write a test set of sentence pairs

Read RULES.md in this folder first. The set tests a program that must tell what a sentence claims happened, claims did not happen, or only mentions (reported, wanted, supposed, and so on).

Write 44 families. A family is one anchor sentence and 4 partner sentences, so 176 pairs. The anchor is sentence 1 in half of the pairs and sentence 2 in the other half (mix within a family).

Anchors, spread over these kinds (4 families each, 11 kinds):
1. reported: someone said, told, wrote, announced ... that something happened
2. thought: someone thought, hoped, feared, suspected, doubted ...
3. fact-taking: words that take what follows as fact, in positive form (knew, noticed ...)
4. fact-taking words when negated ("did not notice that ...")
5. verbs that settle whether the action happened: managed to, failed to, forgot to, refused to ... positive and negated
6. wishes, attempts, plans and orders that do not settle it
7. if, unless, might, must, probably, supposedly and the like
8. because, although, when, after, before, without: joined clauses that are claimed or denied
9. what "not" reaches, including truly ambiguous sentences and ones that look ambiguous but are not
10. nobody, never, neither, no ..., and "it is true / not true / false that ..."
11. plain controls with no such word: active and passive, swapped roles, negated, agent left out, extra details such as a place or a day

Partners should mostly be about the embedded or joined event: it happened, it did not happen, the same thing in the passive, with roles swapped, with a part left out, or the anchor sentence itself with "not". Include some partners that keep the outer frame (Alice said X / Alice said X in the passive / Alice did not say X).

Requirements:
- Everyday short sentences in the past tense, 4 to 16 words, plain spelling. Every family uses its own main verb and its own people, animals or things. Don't use: dog, cat, chase, follow, giant, sheep, nurse, baker, help, phone, visit, singer, painter, guard, Alice, Sam.
- Vary the outer words widely. Don't use the same one (such as "said") in more than 2 families.
- A partner must reuse the content words of the anchor, so that word matching alone looks tempting. No synonyms or paraphrases with new content words, and nothing that needs world knowledge.
- Aim for a mix of answers: about 30% yes, 25% no, 40% open, 5% depends over all directions.
- Be careful with the answers. Leave out any pair where you are not sure. Replace it.
- Don't look at anything outside this folder. In particular, don't open any repository or web page.

Write `pairs.jsonl` in this folder, one object a line:
{"id": "f01_1", "family": "f01", "kind": 1, "a": "...", "b": "...", "forward": "yes", "backward": "open"}

Then check with a script: 176 lines, 44 families with 4 pairs each, unique ids, no pair repeated, allowed answers only, word limits, forbidden words absent, and "no" always in both directions of a pair or in neither. Then reread every pair once against RULES.md and fix mistakes.

Report only: the counts of each answer, how many pairs you replaced, and whether the checks pass. Don't quote any sentence, outer word or verb from the set in your report, because the person reading it must not know the sentences.
