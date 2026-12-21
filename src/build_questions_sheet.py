"""Draft and verify 40 HW1-style questions grounded verbatim in local/data/corpus.csv.

Outputs ONLY the review CSV (`local/data/questions_review.csv`) for user inspection.
Does NOT create `questions_dev.jsonl` or `questions_test.jsonl`.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

csv.field_size_limit(10 * 1024 * 1024)


def load_corpus_by_title(path: Path = Path("local/data/corpus.csv")) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["title"]: row["text"] for row in csv.DictReader(f)}


def extract_paragraph(doc_text: str, needle: str, max_chars: int = 900, whole_doc_if_under: bool = False) -> str:
    """Return the verbatim paragraph (or bounded window around `needle`) from `doc_text`."""
    if whole_doc_if_under and len(doc_text) <= max_chars and needle in doc_text:
        return doc_text
    for para in doc_text.split("\n\n"):
        if needle in para:
            if len(para) <= max_chars:
                return para
            # Window around needle on sentence boundaries if possible
            idx = para.find(needle)
            start = max(0, idx - max_chars // 2)
            # Snap start forward to sentence boundary if mid-text
            if start > 0:
                dot = para.find(". ", start)
                if dot != -1 and dot < idx:
                    start = dot + 2
            end = min(len(para), start + max_chars)
            if end < len(para):
                rdot = para.rfind(".", idx + len(needle), end)
                if rdot != -1:
                    end = rdot + 1
            chunk = para[start:end].strip()
            if needle in chunk:
                return chunk
    raise ValueError(f"Needle {needle!r} not found in document")


def main() -> int:
    corpus = load_corpus_by_title()

    # Each spec: (id, type, question, [(title, context_needle, max_chars), ...], [verbatim_answer, ...])
    # For unanswerable, answers list is empty [].
    specs: list[tuple[int, str, str, list[tuple[str, str, int]], list[str]]] = [
        # ==================== FACTOID (1-10) ====================
        (
            1,
            "factoid",
            "When was the precept issued granting Hector Boece an annual pension of £50 Scots?",
            [("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "precept for a lettre to Mr Hector Boys", 900)],
            ["26th of July 1529"],
        ),
        (
            2,
            "factoid",
            "Who was presented to the rectory of Tyrie on 22 November 1536 following Hector Boece's death?",
            [("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "the king presented John Garden", 900)],
            ["John Garden"],
        ),
        (
            3,
            "factoid",
            "Who printed Hector Boece's Lives of the Bishops of Mortlach and Aberdeen in Paris in 1522?",
            [("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "Episcoporum Murthlacensium et Aberdonensium", 900)],
            ["Jodocus Badius"],
        ),
        (
            4,
            "factoid",
            "What Latin designation derived from Dundee did Hector Boece adopt?",
            [("Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector", "designation of Deidonanus", 900)],
            ["Deidonanus"],
        ),
        (
            5,
            "factoid",
            "Which church's prebend was assigned to the King's College master who taught grammar?",
            [("Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector", "prebend of the church of St. Mary ad Nives", 900)],
            ["church of St. Mary ad Nives"],
        ),
        (
            6,
            "factoid",
            "Who became sub-principal of King's College and succeeded Hector Boece as principal after his death?",
            [("Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector", "summoned to his aid William Hay", 900)],
            ["William Hay"],
        ),
        (
            7,
            "factoid",
            "How many copies of Boece's Lives of the Bishops were printed in the 1825 Bannatyne Club edition?",
            [("Boece's Lives of the Bishops of Mortlach and Aberdeen (ed. Moir, 1894): Historical Introduction", "Bannatyne Club published an edition", 900)],
            ["sixty copies"],
        ),
        (
            8,
            "factoid",
            "Who succeeded John Vaus in the professorship of humanity at King's College?",
            [("Wikisource: Dictionary of National Biography, 1885-1900/Vaus, John", "under the editorship of Theophilus Stewart", 900)],
            ["Theophilus Stewart"],
        ),
        (
            9,
            "factoid",
            "To what total membership did Bishop Gavin Dunbar increase King's College in 1531?",
            [("History of the University of Aberdeen (Bulloch, 1895): V. The Erection of King's College", "increased the membership of the College", 900)],
            ["forty-two"],
        ),
        (
            10,
            "factoid",
            "Who printed the first edition of John Bellenden's Croniklis of Scotland in 1536?",
            [("John Bellenden", "It was published in 1536 in Edinburgh by Thomas Davidson", 900)],
            ["Thomas Davidson"],
        ),

        # ==================== COMPLEX (11-20) ====================
        (
            11,
            "complex",
            "Why was John Bellenden's translation of Hector Boece's History of Scotland made for King James V?",
            [("Wikisource: A biographical dictionary of eminent Scotsmen/Boece, Hector", "translation of John Bellenden archdeacon of Murray", 900)],
            ["for the benefit of King James V., who, from a defective education, was unable to read the original"],
        ),
        (
            12,
            "complex",
            "Why did Hector Boece decide to write an account of Bishop William Elphinstone's life after 1514?",
            [("Wikisource: A biographical dictionary of eminent Scotsmen/Boece, Hector", "On the death of his patron Bishop Elphinstone", 900)],
            ["out of gratitude for his friendship, and respect for his great learning and exemplary virtue"],
        ),
        (
            13,
            "complex",
            "How does James Moir explain the local tradition claiming Hector Boece was Rector of Fyvie rather than Tyrie?",
            [("Boece's Lives of the Bishops of Mortlach and Aberdeen (ed. Moir, 1894): Historical Introduction", "local tradition that Boece was Rector of Fyvie", 520)],
            ["the names, Fyvie and Tyrie, have been confused, as they would look very like each other in ancient script."],
        ),
        (
            14,
            "complex",
            "Why is Hector Boece supposed to have obtained the rectorship of Tyrie soon after Whitsuntide 1534?",
            [("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "no payment subsequent to that of Whitsuntide 1534", 900)],
            ["no payment subsequent to that of Whitsuntide 1534 has been traced in the treasurer’s accounts, he is supposed to have obtained the benefice soon after that period."],
        ),
        (
            15,
            "complex",
            "How has later scholarship challenged John Hill Burton's claim that Hector Boece invented the Battle of Luncarty?",
            [("Hector Boece", "suspected by the Scottish historian John Hill Burton", 900)],
            ["Walter Bower writing in his Scotichronicon around 1440, some 87 years before Boece first published his Scotorum Historia, refers to the battle briefly."],
        ),
        (
            16,
            "complex",
            "Why did King James IV commission Walter Chepman and Androw Myllar to bring a printing press to Scotland in 1507?",
            [("Aberdeen Breviary", "Walter Chepman and Androw Myllar of Edinburgh", 900)],
            ["In 1507, King James IV, realizing that the existing Sarum Breviary, or Rite, was English in origin, desired the printing of a Scottish version."],
        ),
        (
            17,
            "complex",
            "How did Jan Standonck's regime at the Collège de Montaigu regulate students' movements, clothing, and daily food?",
            [("Jan Standonck", "He imposed a very severe regime on the students.", 900)],
            ["They could leave only with his permission and had to return before nightfall—he took the key from the porter every night. They wore only a single cloth gown and were given only a piece of bread each day to eat."],
        ),
        (
            18,
            "complex",
            "How was the annual Visitation of King's College conducted if the Rector happened to be a member of the College?",
            [("History of the University of Aberdeen (Bulloch, 1895): V. The Erection of King's College", "two Visitors were appointed, namely", 900)],
            ["If he were, two Visitors were appointed, namely, the Dean of the Faculty of Arts and the Official of Aberdeen, who was judge in the Bishop's Court."],
        ),
        (
            19,
            "complex",
            "How did Scottish writers defend Hector Boece's forty-mark salary against Samuel Johnson's criticism?",
            [("Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector", "Scotch writers anxious to defend their country", 900)],
            ["Scotch writers anxious to defend their country from the imputation of poverty have rejoined that forty merks was, having regard to the comparative cost of living then, equivalent to 26l. 13s, 4d. sterling"],
        ),
        (
            20,
            "complex",
            "How did the Boyce family originally come to hold the barony of Panbride?",
            [("Panbride", "Barony of Panbride", 900)],
            ["Fraser died at the Battle of Dupplin Moor in 1332 and it is thought that David II conferred the barony (at least in part) to the Boyce family in 1341."],
        ),

        # ==================== MULTI-HOP (21-30) ====================
        (
            21,
            "multi_hop",
            "Which bishopric was the Abbot of Kinloss who engaged Giovanni Ferrerio to continue Hector Boece's history nominated to in 1541?",
            [
                ("Hector Boece", "scholar Giovanni Ferrerio, engaged by Robert Reid of Kinloss Abbey", 900),
                ("Robert Reid (bishop)", "James V nominated Reid to the vacant bishopric", 900),
            ],
            ["bishopric of Orkney"],
        ),
        (
            22,
            "multi_hop",
            "Why was the second son of the Parisian printer who printed Hector Boece's Lives of the Bishops forced to flee to Geneva in 1549?",
            [
                ("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "printed at the press of Jodocus Badius", 900),
                ("Jodocus Badius", "continued by his second son, Conrad", 1850),
            ],
            ["Conrad confessed to being a Huguenot"],
        ),
        (
            23,
            "multi_hop",
            "Where was the printer born who published the 1536 first edition of the translator who substituted Dunstaffnage for Evonium?",
            [
                ("Evonium", "Boece's translator John Bellenden", 900),
                ("Thomas Davidson (printer)", "first edition of Bellenden's The History and Chronicles of Scotland, 1536", 1250),
            ],
            ["Birse, Aberdeenshire"],
        ),
        (
            24,
            "multi_hop",
            "On what exact date was the battle fought that A Biographical Dictionary of Eminent Scotsmen links to Hugh Boece’s services to David II and his acquisition of Panbride?",
            [
                ("Wikisource: A biographical dictionary of eminent Scotsmen/Boece, Hector", "services to David II., at the battle of Dupplin", 900),
                ("Battle of Dupplin Moor", "Battle of Dupplin Moor was fought", 900),
            ],
            ["11 August 1332"],
        ),
        (
            25,
            "multi_hop",
            "What royal office did Hector Boece's Parisian fellow student, to whom James IV entrusted the education of Alexander Stewart, receive in 1510?",
            [
                ("Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector", "Boece mentions Patrick Panter", 900),
                ("Patrick Panter", "Panter was made Customar General of Scotland", 900),
            ],
            ["Customar General of Scotland"],
        ),
        (
            26,
            "multi_hop",
            "On what exact date did the reforming Master of the Collège de Montaigu, to whom Hector Boece became Secretary, take charge of that college?",
            [
                ("Hector Boece", "reforming Master, Jan Standonck", 900),
                ("Jan Standonck", "he became Master of the Collège de Montaigu", 1400),
            ],
            ["30 May 1483"],
        ),
        (
            27,
            "multi_hop",
            "How many editions were produced by the Parisian printing house that published King's College humanist John Vaus's 1522 Latin grammar?",
            [
                ("Wikisource: Dictionary of National Biography, 1885-1900/Vaus, John", "printer, Jodocus Badius", 1250),
                ("Jodocus Badius", "With 775 editions, it served as one of the most active publishers", 1850),
            ],
            ["775 editions"],
        ),
        (
            28,
            "multi_hop",
            "On whose orders was the Bishop of Aberdeen captured after a shipwreck, the same bishop with whom Hector Boece's friend Alexander Galloway built the western towers of St Machar's Cathedral?",
            [
                ("Canon Alexander Galloway", "Along with Gavin Dunbar, Galloway designed and had built", 900),
                ("Gavin Dunbar (bishop of Aberdeen)", "captured on the orders of Henry VII of England", 900),
            ],
            ["Henry VII of England"],
        ),
        (
            29,
            "multi_hop",
            "Where was the poet born whose work is thought to have been printed in a now-lost edition around 1540 by the printer of John Bellenden’s 1536 translation of Boece?",
            [
                ("Thomas Davidson (printer)", "The Palice of Honour by the makar and churchman Gavin Douglas", 1250),
                ("Gavin Douglas", "Tantallon Castle, East Lothian", 900),
            ],
            ["Tantallon Castle, East Lothian"],
        ),
        (
            30,
            "multi_hop",
            "What annual pension was granted by precept in July 1529 to the historian whose verse translator held a pension of 20l. in 1527?",
            [
                ("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "precept for a lettre to Mr Hector Boys", 900),
                ("Wikisource: Dictionary of National Biography, 1885-1900/Stewart, William (1481?-1550?)", "in 1527 he held a pension of 20l.", 4000),
            ],
            ["£50 Scots"],
        ),

        # ==================== UNANSWERABLE (31-40) ====================
        (
            31,
            "unanswerable",
            "On what exact day and month was Hector Boece born?",
            [("Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector", "Assuming his birth to have been in 1465", 900)],
            [],
        ),
        (
            32,
            "unanswerable",
            "How many letters in total did Desiderius Erasmus and Hector Boece exchange over their lifetimes?",
            [("Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector", "Erasmus in a complimentary letter congratulates Boece", 900)],
            [],
        ),
        (
            33,
            "unanswerable",
            "Did Hector Boece choose the tun of wine or the £20 for bonnets offered by the Aberdeen magistrates in 1528?",
            [("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "voted him a present of a tun of wine", 900)],
            [],
        ),
        (
            34,
            "unanswerable",
            "Who painted the anonymous ecclesiastic portrait hung in King's College hall that was later thought to depict Hector Boece?",
            [("Boece's Lives of the Bishops of Mortlach and Aberdeen (ed. Moir, 1894): Historical Introduction", "portrait in King s CoUege", 760)],
            [],
        ),
        (
            35,
            "unanswerable",
            "How many King's College documents were destroyed by Principal Alexander Anderson between 1553 and 1569?",
            [("History of the University of Aberdeen (Bulloch, 1895): VII. The First Teachers and Curriculum (Hector Boece)", "destroyed many of the College documents", 900)],
            [],
        ),
        (
            36,
            "unanswerable",
            "What medical condition caused Hector Boece's death in Aberdeen in 1536?",
            [("Hector Boece", "He died in Aberdeen two years later at the age of 71", 900)],
            [],
        ),
        (
            37,
            "unanswerable",
            "How many students attended Hector Boece's first philosophy lectures at the Collège de Montaigu in Paris?",
            [("Aberdeen Quatercentenary Studies (1906): Hector Boece and the Principals", "reading lectures in Philosophy", 900)],
            [],
        ),
        (
            38,
            "unanswerable",
            "What did Hector Boece eat on his first evening as a student at the Collège de Montaigu?",
            [("Jan Standonck", "given only a piece of bread each day to eat", 900)],
            [],
        ),
        (
            39,
            "unanswerable",
            "In what exact year did Veremundus, described by Hector Boece as a Spanish archdeacon, die?",
            [("Wikisource: 1911 Encyclopædia Britannica/Boece, Hector", "among the rest Veremundus", 900)],
            [],
        ),
        (
            40,
            "unanswerable",
            "Who served as Hector Boece's personal physician during his final months in Aberdeen in 1536?",
            [("History of the University of Aberdeen (Bulloch, 1895): VII. The First Teachers and Curriculum (Hector Boece)", "Boece passed away in 1536", 900)],
            [],
        ),
    ]

    rows_out: list[dict[str, object]] = []
    for qid, qtype, question, ctx_specs, answers in specs:
        titles = [t for t, _, _ in ctx_specs]
        contexts = [extract_paragraph(corpus[t], needle, max_c, whole_doc_if_under=(max_c > 1000)) for t, needle, max_c in ctx_specs]

        if qid == 30:
            # Include the pension and translator bridge, stopping at its evidence.
            end_marker = "Stewart into Scots verse."
            contexts[1] = contexts[1][: contexts[1].index(end_marker) + len(end_marker)]

        # Verify each context is verbatim in corpus[title]
        for t, c in zip(titles, contexts):
            assert c in corpus[t], f"Context not verbatim in {t} for q_{qid:03d}"

        if qtype == "unanswerable":
            ans_str = ""
            starts_str = "-1"
            cidx_str = "-1"
        else:
            starts: list[str] = []
            cidxs: list[str] = []
            for a in answers:
                found = False
                for ci, c in enumerate(contexts):
                    pos = c.find(a)
                    if pos != -1:
                        starts.append(str(pos))
                        cidxs.append(str(ci))
                        assert c[pos : pos + len(a)] == a
                        found = True
                        break
                if not found:
                    raise ValueError(f"Answer {a!r} not found verbatim in any context for q_{qid:03d}")
            ans_str = " ||| ".join(answers)
            starts_str = " ||| ".join(starts)
            cidx_str = " ||| ".join(cidxs)

        rows_out.append(
            {
                "id": qid,
                "type": qtype,
                "question": question,
                "titles": " | ".join(titles),
                "context": " ||| ".join(contexts),
                "answer": ans_str,
                "answer_start": starts_str,
                "context_index": cidx_str,
            }
        )

    out_path = Path("local/data/questions_review.csv")
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "type", "question", "titles", "context", "answer", "answer_start", "context_index"],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    counts = {t: sum(1 for r in rows_out if r["type"] == t) for t in ("factoid", "complex", "multi_hop", "unanswerable")}
    print(f"Wrote {len(rows_out)} verified questions to {out_path}")
    print(f"Breakdown: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
