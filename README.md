# Retrieval-Based Chatbot for HR Questions in Polish

[![CI](https://github.com/piotr-druzdzel/Retrieval-Based-Chat-Bot/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Retrieval-Based-Chat-Bot/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**It finds the approved answer to an employee's question, asks back when several answers are close, and says "I don't know" instead of inventing one.**

![A chat page in Polish with three questions. The first gets an answer with links to two articles of the Labour Code. The second gets three topics to choose from. The third gets "I don't know" and the contact of the HR department.](images/conversation.png)

*Three questions typed without Polish letters: "Will I lose last year's leave?", "My child has a fever, can I stay at home?" and "Will I get a 13th salary?" The labels say Answer, Asking back and I don't know.*

The knowledge base has 119 entries: 90 answers on Polish labour law and 29 rules of two companies. The law is real, and every answer on it links to the official text. The companies are invented, and so are all questions: they were written for this project, not collected from employees. The answers are general information, not legal advice.

## In short

- **Two kinds of search find more together.** A Polish embedding model combined with character n-grams puts the right entry first for 78% of the test questions and among the first three for 91%. The model alone reaches 74%, the n-grams alone 68%. No graphics card is needed: a question takes 12 ms on a laptop.
- **It is rarely wrong because it does not have to answer.** It answers 29% of the questions directly, and 9 of these 221 answers are wrong (4%). If it had to answer every question, 44% of the answers would be wrong.
- **Asking back makes it useful.** 87% of the questions that have an answer get it directly or among three topics to choose from. Without asking back it would be 43%. The price: 76% of the HR questions that the base does not cover get three topics as well, and none of them helps.
- **A simple method goes a long way.** Logistic regression on character n-grams needs no model, takes less than 1 ms and puts the right entry first for 71%. With eight example questions per entry it beats the best model with four (65%).
- **A new entry works at once, without training.** 50 ms after it is added, 87% of its questions get it directly or among three topics.

## Which method when

| Your situation | Choice | What to expect |
|---|---|---|
| A laptop or a small server, and room for a model of 255 MB | The default, MMLW RoBERTa + n-grams | Right entry first for 78%, among three for 91% |
| No model may be installed | The classifier on n-grams | 71% and 85%, and half a second of training for every new entry |
| Another multilingual model is already in use | Keep it and add the n-grams | 5 to 18 points more in first place, for every model in the test |
| A list of three results is enough | Any method with n-grams | 83% to 91% among three, and no thresholds to tune |

Whatever the method, start with the example questions and not with the model (finding 5).

## Findings

### 1. A model and character n-grams find more together

![Dot chart of eleven methods with 95% intervals. The default, MMLW RoBERTa with n-grams, leads with 78% in first place and 91% among three.](images/methods.png)

BM25 compares words. Character n-grams compare pieces of three and four letters, and the classifier is a logistic regression on the same pieces. The four models compare meanings. The n-grams help every model, and the weakest one most: MiniLM gains 18 points.

The default is ahead of every other method by more than chance, with one exception. MMLW E5 small + n-grams is 2 points behind, its interval (-4.4 to +0.2 points) includes zero, and it needs 5 ms instead of 12.

| Method | Right entry first | Among three | Answered directly | Wrong among these | Cost per question | Time |
|---|---|---|---|---|---|---|
| **MMLW RoBERTa + n-grams** | **78%** | **91%** | **29%** | **4%** | **0.94** | 12.1 ms |
| MMLW E5 small + n-grams | 76% | 89% | 22% | 3% | 1.01 | 4.7 ms |
| E5 small + n-grams | 75% | 86% | 25% | 4% | 1.04 | 4.8 ms |
| MMLW RoBERTa | 74% | 89% | 21% | 4% | 1.04 | 11.0 ms |
| MiniLM + n-grams | 71% | 86% | 16% | 9% | 1.23 | 5.0 ms |
| MMLW E5 small | 71% | 85% | 22% | 5% | 1.16 | 4.3 ms |
| Classifier on n-grams | 71% | 85% | 20% | 7% | 1.11 | 0.6 ms |
| Character n-grams | 68% | 83% | 12% | 3% | 1.18 | 0.6 ms |
| BM25 | 68% | 81% | 10% | 9% | 1.35 | 0.4 ms |
| E5 small | 67% | 81% | 14% | 7% | 1.26 | 4.5 ms |
| MiniLM | 53% | 72% | 11% | 13% | 1.53 | 4.5 ms |

The cost sums up what a decision means for the employee: 1 for a look at three topics, 3 for a needless message to the HR department, 10 for a wrong answer. These prices are assumptions. Every method has thresholds of its own, chosen for the lowest cost on the development questions.

### 2. A wrong answer is avoided by not giving it

![Line chart. The more questions get a direct answer, the more of the answers are wrong, up to 44% for the default. The chosen thresholds answer 29% directly with 4% wrong.](images/risk.png)

The base has no answer to 28% of the test questions, so an assistant that always answers is wrong at least that often. In fact it is 44%. A direct answer therefore needs a high score and a clear lead over the second entry. The lead is worth having: if 221 answers were chosen by the score alone, 18 would be wrong instead of 9. With so few cases the 4% is only a rough figure; its 95% interval runs from 2% to 6%.

Questions from outside HR are easy to recognise. A question with an answer scores higher than one of them in 98% of all pairs. For HR questions that are just not covered it is 81%, because they look like the covered ones.

Of the nine wrong answers, four mix up neighbouring entries, two concern subjects that the base does not have, and three show the right subject without the detail that was asked for. Three examples:

| Question | In English | Answer given | Meant |
|---|---|---|---|
| tacierzynski ile dni | dad's leave, how many days | Maternity leave | Paternity leave |
| karmię małą, czy mogę wyjść godzinę wcześniej | I am breastfeeding, can I leave an hour earlier | Private errands during working hours | Breaks for breastfeeding |
| ile wynosi odprawa jak sie odchodzi na emeryture? | how much is the severance pay when one retires? | Severance pay after a dismissal | Not covered |

The first one calls for another example question. I did not add it, because a test set that has been used for repairs is no longer a test set.

### 3. Asking back doubles the questions that reach their answer

![Stacked bars for four kinds of questions, with and without asking back. With it, 39% of the covered questions get the right answer and 48% get three topics with the right one.](images/asking-back.png)

Without the right to ask back, the assistant would say "I don't know" to 56% of the questions it has an answer for. With it, 39% get the answer directly and 48% after one click, while 8% see three topics without the right one. Wrong answers do not become more frequent: 1.2% of all questions, against 1.6% without asking back.

The price is paid by HR questions that the base does not cover: 76% of them get three useless topics before the "I don't know". The trade pays on the whole. The cost per question falls from 1.36 to 0.94, a difference of 0.42 with a 95% interval of 0.34 to 0.50.

### 4. Typing mistakes hurt the model, and cheap measures help

![Line chart. With slips in two of five words the model alone falls from 78% to 59%, the default from 80% to 77%.](images/typing.png)

Of the 756 test questions, 625 are not typed correctly: 478 lack their Polish letters and 228 have wrong, missing or extra ones. Two measures keep the default steady: the n-grams, and a spelling repair that knows the words of the knowledge base. The other two lines show the model and the n-grams without the repair.

The repair is not free. It costs the default 1 point when everything is spelt correctly (81% to 80%), changes nothing for the questions as they were typed (78% both ways), and gains 6 points when two of five words contain a slip (71% to 77%). It is an insurance against the worst typing, not a gain on average.

### 5. Example questions matter as much as the model

![Line chart of accuracy against the number of example questions per entry. All four lines still rise at eight.](images/examples.png)

An entry is found through its example questions: eight for a shared entry, two to six for a company's own. With one per entry the default puts the right entry first for 36% of the questions, with four for 65%, with all eight for 78%, and the curve is still rising. Going from four to eight examples gains 13 points. Going from the classifier to the default gains 8. Whoever wants a better assistant should first write more examples in the words of employees and only then look for another model.

### 6. A new entry works at once, and the log shows what is missing

Each of 107 entries, a shared one together with its replacements, was taken out of the base. Its questions were asked, the entry was added again, and the same questions were asked once more:

| What the 511 questions get | Entry missing | Entry just added |
|---|---|---|
| The right answer | 0% | 40% |
| Three topics, the right one among them | 0% | 47% |
| Three topics, none of them right | 75% | 7% |
| "I don't know" | 21% | 5% |
| A wrong answer | 4% | 1% |

Adding an entry takes 50 ms with the default, because only the new example questions pass through the model. The classifier has to be trained again, which takes 0.5 s.

Questions without an answer go to a log with the day and the company, but not the person or the hour. `kadry gaps` groups them by subject, so that an editor sees what to write next. Here are ten questions from both companies about a 13th salary, a certificate of earnings for a loan, a dog in the office and an advance on the salary. The word `near` names the closest entry, in case the answer is there and only lacks an example question.

```text
10 questions without an answer, 4 subjects

3 x kiedy wyplacaja trzynastke?  [latarnia, zawias; near latarnia-wyplata]
    czy dostane trzynastke?
    trzynasta pensja, komu przysluguje?

3 x potrzebuje zaswiadczenia o zarobkach do kredytu  [latarnia, zawias; near pit-11]
    kto wystawi mi zaswiadczenie o zarobkach dla banku?
    zaswiadczenie do kredytu hipotecznego, jak dostac?

2 x czy moge przyjsc do biura z psem?  [latarnia; near praca-zdalna-rezygnacja]
    pies w biurze, mozna?

2 x zaliczka na poczet pensji, da sie?  [zawias; near wyplata-opozniona]
    chce wziac zaliczke z wyplaty
```

The groups are not always this clean. On the 212 test questions without an answer, 84% of a question's group is about the same subject on average, and the group holds 70% of the questions on that subject.

### 7. One index serves both companies, and neither sees the other

![The same question, "Can I work remotely?", in two companies. The furniture factory allows two days a week for office staff only, the software studio the whole week.](images/two-companies.png)

"Can I work remotely?" gets the rule of the company the person works for, with the general law one click away. Of the 29 company entries, 12 replace a shared entry and the others stand next to it. The entries of the other company are cut away before anything is ranked, and the service answers 404 to their ids. A test asks all 756 test questions in both companies and checks that nothing crosses over.

### 8. The law moves: 14 of 121 articles in 21 months

`knowledge/law.lock.json` keeps a fingerprint of every article that an answer cites. `kadry law check` compares it with the official text of today and names the answers to read again.

I tried it on real amendments. Seven acts changed the Labour Code between 7 February 2025 and 18 November 2026. The check found 14 changed articles among the 121 that are cited, and named 18 of the 90 shared answers. Each of the 14 articles is indeed mentioned in at least one of the seven acts.

## Method

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    Q["Question<br/>spelling repaired<br/>with the words<br/>of the base"] --> M["Embedding model<br/>weight 0.8"]
    Q --> N["Character n-grams<br/>weight 0.2"]
    M --> E["Score of every entry<br/>the company may see:<br/>mean of its two best<br/>example questions"]
    N --> E
    E --> D{{"High score<br/>and clear<br/>lead?"}}
    D -- "both" --> A["Approved answer<br/>with its legal basis"]
    D -- "in between" --> B["Three topics<br/>to choose from"]
    D -- "score too low" --> C["I don't know:<br/>a person to ask,<br/>a note for the editor"]
    A & B & C ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

| Decision | Reason |
|---|---|
| Answers are written in advance, never generated | The worst mistake is a wrong choice, never an invented rule |
| A question is compared with example questions, not with the answers | Employees do not speak like the law. An editor corrects the search by adding a sentence |
| An entry scores the mean of its two best examples | One lucky match counts less than two. For the model alone it lowers the cost per question by 0.12 (95% interval 0.03 to 0.21) |
| The thresholds come from prices: 1, 3 and 10 | The trade between silence and mistakes is visible and can be changed. The default stays the cheapest method if a wrong answer costs 5 or 20 |
| Everything is tuned on 435 development questions | The 756 test questions were frozen before, and all methods were scored on them after the last choice |
| 95% intervals come from drawing whole subjects 2,000 times | Questions about the same entry resemble each other, so they do not count as independent |
| Models are pinned to a commit | The results can be repeated |

| Name here | Model | Licence | Download |
|---|---|---|---|
| MMLW RoBERTa | [sdadas/mmlw-retrieval-roberta-base](https://huggingface.co/sdadas/mmlw-retrieval-roberta-base) | Apache-2.0 | 255 MB |
| MMLW E5 small | [sdadas/mmlw-retrieval-e5-small](https://huggingface.co/sdadas/mmlw-retrieval-e5-small) | Apache-2.0 | 258 MB |
| E5 small | [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | MIT | 493 MB |
| MiniLM | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | Apache-2.0 | 500 MB |

## Editing the knowledge base

An entry is a few lines of YAML in `knowledge/shared` or in the file of a company:

```yaml
- id: urlop-zalegly
  title: Zaległy urlop z poprzedniego roku
  scope: termin 30 września i czy niewykorzystany urlop przepada
  answer: >-
    Urlop niewykorzystany w danym roku pracodawca powinien Ci dać najpóźniej do 30 września
    następnego roku. Po tym terminie urlop nie przepada od razu, bo roszczenia pracownicze
    przedawniają się dopiero po 3 latach.
  basis: [KP art. 168, KP art. 291 § 1]
  questions:
    - Do kiedy muszę wykorzystać zaległy urlop?
    - Czy urlop z zeszłego roku przepada?
```

*Overdue leave: the employer should grant it by 30 September of the next year; after that it does not lapse at once, because employees' claims expire after three years. Legal basis: articles 168 and 291 of the Labour Code.*

`uv run kadry check` refuses a base with a misspelt key, an unreadable or unknown legal basis, or an example question that leads to two entries, and says which entry to correct. `uv run kadry law update` notes the text of newly cited articles. A company is one more file in `knowledge/companies`; an entry with `overrides: <id>` replaces a shared one for its employees.

## Limits

- **The questions are invented.** Language models wrote them from the title and scope of an entry, and other sessions of such models labelled them again. Real questions will be messier. Trust the differences between the methods more than the percentages.
- **The thresholds depend on the voice of the questions.** On the development questions the default answers 46% directly, on the test questions, written in other voices, 29%. The share of wrong answers stays small in both (2% and 4%). Tune again on real questions before use.
- **It asks back a lot.** 56% of all test questions end with three topics to choose from. The numbers assume that people recognise the right one; nobody has tested that.
- **No lawyer has read the answers.** They were checked twice against the official texts as of December 2026.
- **90 answers are not all of labour law.** Civil-law contracts, the civil service and collective agreements, among others, are missing.
- **Every question stands alone.** "And after ten years?" is not understood as a follow-up.
- **The page lets you pick the company.** In real use it has to come from the login.
- **The log keeps what people type.** E-mail addresses and long numbers are removed, names are not.
- **The times come from one laptop,** an Apple M5 Pro with four threads.

## Data

**Knowledge.** The answers are written for this project in plain words. They were checked against the consolidated texts from the [ELI service](https://api.sejm.gov.pl/eli/openapi/ui/) of the Polish parliament: 21 acts, 198 cited articles. Statutes are not subject to copyright in Poland (article 4 of the Copyright Act). The repository contains no texts of acts, only links, page numbers, dates and fingerprints.

**Questions.** `evaluation/dev.jsonl` has 435 questions, `evaluation/test.jsonl` 756 in two other voices: short and careless, or long with a story around them. The authors of the test questions did not see the example questions of the index. Of the test questions, 544 have an answer, 120 are HR questions that the base does not cover, 43 can be answered only in the other company, and 49 are about something else.

**Labels.** A second reader, also a language model, chose the entry for each of the 1,191 questions without knowing the writer's choice. Both named the same entry in 97% of the cases, and 144 doubtful questions went to a third reader. All three labels are in `evaluation/labels.jsonl`.

**Results.** `results/` holds the rankings of all methods and every number of this page. The tests compute the scores again and compare them with the text.

## Run it

You need [uv](https://docs.astral.sh/uv/). The package is called `kadry`, which is Polish for the HR department. The first commands work without a model:

```bash
git clone https://github.com/piotr-druzdzel/Retrieval-Based-Chat-Bot.git
cd Retrieval-Based-Chat-Bot
make setup
uv run kadry ask --method classifier "przepadnie mi zalegly urlop?"
```

```text
Zaległy urlop z poprzedniego roku
Urlop niewykorzystany w danym roku pracodawca powinien Ci dać najpóźniej do 30 września następnego roku. Po tym terminie urlop nie przepada od razu, bo roszczenia pracownicze przedawniają się dopiero po 3 latach.

Kodeks pracy, art. 168: https://api.sejm.gov.pl/eli/acts/DU/1974/141/text/U/D19740141Lj.pdf#page=106
Kodeks pracy, art. 291 § 1: https://api.sejm.gov.pl/eli/acts/DU/1974/141/text/U/D19740141Lj.pdf#page=170

To ogólna informacja, a nie porada prawna.
```

The default needs PyTorch and downloads its model with the first question:

```bash
make models
uv run kadry chat --company latarnia     # a conversation in the terminal
uv run kadry serve                       # the web page on http://127.0.0.1:8000
uv run kadry gaps                        # the questions that got no answer, by subject
uv run kadry law check                   # has a cited article changed since the last look?
```

The service has a small API, described at `/api/docs`. `make help` lists the other commands: `make benchmark` tunes and scores all methods in two to three minutes, `make experiments` takes about four, `make ci` runs the checks.

## Project structure

```text
knowledge/          answers on labour law, rules of the companies, cited acts, law.lock.json
evaluation/         development and test questions, labels
src/kadry/
  knowledge.py      reads and checks the knowledge base, cuts out what a company may see
  text.py           plain forms of words
  spelling.py       repairs a question with the words of the base
  methods.py        BM25, n-grams, classifier, embeddings, hybrid
  encoder.py        the embedding models, pinned to a commit
  index.py          scores entries through their example questions
  policy.py         answer, ask back or decline
  assistant.py      turns a decision into a reply with its legal basis
  gaps.py           log of unanswered questions and their groups
  law.py            links to the official texts, fingerprints of cited articles
  evaluation.py     outcomes, costs, tuning, bootstrap
  noise.py          artificial typing mistakes
  settings.py       tuned parameters and thresholds
  cli.py  api.py  page.html
scripts/            benchmark, experiments, law check on real amendments, charts, screenshots
results/            rankings and numbers behind this page
tests/              run without a model and without the network
```

## License

MIT, see [LICENSE](LICENSE). It covers the code, the answers and the questions. The embedding models are downloaded from their authors and keep their own licences. The linked acts are official texts.
