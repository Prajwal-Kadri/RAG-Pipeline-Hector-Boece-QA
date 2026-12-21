# Corpus Curation Methodology: Hector Boece

## 1. Compliance & Robots Verification

All text in `local/data/corpus.csv` is real prose collected from public, scraping-allowed sources—no LLM-generated text was used. Prior to scraping, `robots.txt` was verified for every candidate domain:

- `https://en.wikipedia.org/robots.txt` (HTTP 200): Accessed exclusively via the official MediaWiki Action API (`https://en.wikipedia.org/w/api.php`) with a descriptive `User-Agent` header and serial rate-limited requests (`min_delay_sec=0.05`, plus `Retry` backoff).
- `https://en.wikisource.org/robots.txt` (HTTP 200): Accessed via the official MediaWiki Action API (`https://en.wikisource.org/w/api.php`) with serial rate-limited requests (`min_delay_sec=0.25`).
- `https://archive.org/robots.txt` (HTTP 200): Disallows only `/control/` and `/report/`; public-domain `_djvu.txt` files and `advancedsearch.php` / `metadata` endpoints are permitted and accessed politely.
- `https://www.gutenberg.org/robots.txt`: Returned HTTP 503 ("Temporarily Down for Maintenance") during collection, so Project Gutenberg was not scraped.

## 2. Source Coverage & Discovery Strategy

To support all four HW4 question types (`factoid`, `complex`, `multi_hop`, and `unanswerable` with near-miss documents), the corpus covers Hector Boece alongside linked people, places, institutions, historical events, works, and near-miss entities:

1. **English Wikipedia (`247` documents, native Wikipedia `pageid`)**
   - Seeded with `Hector Boece`, his family/birthplace (`Panbride`, `Dundee`, `High School of Dundee`, `Battle of Dupplin Moor`), institutions (`University of St Andrews`, `University of Paris`, `Collège de Montaigu`, `University of Aberdeen`, `King's College, Aberdeen`, `King's College Chapel, Aberdeen`, `Old Aberdeen`, `St Machar's Cathedral`, `Mortlach`, `Tyrie, Aberdeenshire`, `Fyvie`, `Kinloss Abbey`), contemporaries/patrons/translators/rivals (`William Elphinstone`, `Desiderius Erasmus`, `Jan Standonck`, `James IV`, `James V`, `Gavin Dunbar (bishop of Aberdeen)`, `John Bellenden`, `William Stewart (makar)`, `Giovanni Ferrerio`, `Jodocus Badius`, `John Major (philosopher)`, `George Buchanan`, `Polydore Vergil`, `Raphael Holinshed`, `John of Fordun`, `Walter Bower`, `Andrew of Wyntoun`, `John Lesley`, `Thomas Dempster`, `Canon Alexander Galloway`), and subjects/legends prominent in *Scotorum Historia* (`Fergus I`, `Scota`, `Goídel Glas`, `Evonium`, `Macbeth`, `Banquo`, `Fleance`, `Macduff`, `Three Witches`, `Clan Hay`, `Luncarty`, `Culdees`, `Barnacle goose myth`).
   - Expanded with direct out-links from `Hector Boece`, five relevant Wikipedia categories (`Category:Principals of the University of Aberdeen`, `Category:16th-century Scottish historians`, `Category:16th-century Scottish philosophers`, `Category:Latin-language Scottish writers`, `Category:Bishops of Aberdeen`), and targeted search hits for `"Hector Boece"` and `"Scotorum Historia"`.

2. **English Wikisource (`82` documents, `pageid = 1,000,000,000 + ws_pageid`)**
   - Parsed full public-domain biographical and historical entries from *Dictionary of National Biography (1885–1900)*, *1911 Encyclopædia Britannica*, *Encyclopædia Britannica (9th ed.)*, *Catholic Encyclopedia (1913)*, *A Biographical Dictionary of Eminent Scotsmen* (Chambers), and *A Short Biographical Dictionary of English Literature*.
   - Includes multiple independent biographies of Hector Boece, William Elphinstone, John Bellenden, William Stewart, John Major, George Buchanan, Polydore Vergil, Raphael Holinshed, John Vaus, Patrick Panter, Walter Chepman, Androw Myllar, Thomas Innes, Cosmo Innes, and related historical figures/institutions.

3. **Internet Archive Public-Domain Volumes (`21` chapters, deterministic `int64` `pageid >= 2,000,000,000`)**
   - *Studies in the History and Development of the University of Aberdeen* (ed. P. J. Anderson, 1906; `studiesinhistory00andeuoft`): 11 scholarly chapters including *Bishop William Elphinstone* (Henry Cowan), *Hector Boece and the Principals* (John Marshall Lang), *The Historians of Aberdeen* (Charles Sanford Terry), *The University's Contribution to Philosophy*, *The Faculty of Law*, *The Buildings*, etc.
   - *A History of the University of Aberdeen: 1495–1895* (John Malcolm Bulloch, 1895; `historyofunivers00bulluoft`): Chapters I–VIII covering the founding bull of 1494–95, King's College erection, Hector Boece's early curriculum, and pre-Reformation Aberdeen.
   - *The Buik of the Croniclis of Scotland; or, A Metrical Version of the History of Hector Boece* (ed. William B. Turnbull, 1858; `buikofcronicliso01boec`): Editor's historical Preface detailing Boece's *Historia*, Bellenden's prose translation, and Stewart's metrical chronicle.
   - *Hectoris Boetii Murthlacensium et Aberdonensium Episcoporum Vitae* (ed. James Moir, New Spalding Club, 1894; `hectorisboetiim00boecgoog`): Editor's Historical Introduction documenting primary archival records of Boece's royal pensions, St Nicholas chaplaincy, Tyrie rectorship, and death in 1536.

## 3. Cleaning, Filtering, and Schema Normalization

- **Wikipedia cleaning:** Converted `== Heading ==` markers to plain heading lines, stripped footnote bracket markers (`[1]`, `[citation needed]`), stripped trailing bibliographic/citation sections (`References`, `External links`, `Further reading`, `See also`, `Notes`) when purely reference lists, and removed MediaWiki CS1 template warning artifacts.
- **Wikisource cleaning:** Extracted prose from `action=parse` HTML while skipping navigation chrome (`ws-noexport`, `headertemplate`, `footertemplate`, `pagenum`, `mw-editsection`, `catlinks`, `reference`), rejoined mid-paragraph line wraps, and normalized whitespace.
- **Internet Archive cleaning:** Removed running page headers/numbers and front/back-matter boilerplate, rejoined hyphenated line-wraps, and excluded volumes/sections with poor OCR quality.
- **Deduplication & Blocklisting:** Excluded disambiguation pages, meta-reference articles, stubs (`< 300` chars or `< 45` words), and 31 off-topic search false positives (e.g., unrelated namesakes like *Mountstuart Elphinstone*, *John Bellenden Ker*, *Étienne de la Boéce*, and modern non-relevant biographies). Deduplicated by `pageid`, case-folded `title`, and SHA-256 text digest.

## 4. Verification Results (`verify_corpus.py`)

- Exact CSV header: `["title", "pageid", "text"]`
- Row count: `350` (`>= 100` required)
- All `pageid` values parse as unique `int64` integers; all `title` values are unique and non-empty.
- Zero HTML tag leaks (`<div>`, `<span>`, `<p>`, etc.) and zero MediaWiki template-brace warnings.
- Simulated `by_title = {row["title"]: row for row in corpus}` succeeds across all 350 rows.
