---
configs:
- config_name: default
  data_files:
  - split: train
    path: corpus.csv
---

# Hector Boece Corpus

Assigned person: Hector Boece
Team: Karthik Prakash, Prajwal Kadri

350 plain-text documents (`title`, `pageid`, `text`) collected for 11-697 HW4 from public sources whose `robots.txt` allows access: English Wikipedia (247 articles via the MediaWiki API), English Wikisource (82 historical dictionary and encyclopedia entries via `action=parse`), and public-domain volumes on the Internet Archive (21 chapters covering the University of Aberdeen, Bishop Elphinstone, and Boece's works). Texts were normalized to plain text, filtered for stubs and off-topic namesakes, and deduplicated by `pageid`, title, and content hash.
